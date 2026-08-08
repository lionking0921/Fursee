import argparse
import json
import os
import shutil
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from itertools import islice

DEFAULT_INPUT_FOLDER = os.path.join("input", "images")
DEFAULT_BUFFER_FOLDER = "buffer"
DEFAULT_TARGET_FOLDER = os.path.join("input", "sim_targets")
DEFAULT_TARGET_BUFFER = os.path.join("buffer", "similar")
DEFAULT_OUTPUT_FOLDER = os.path.join("output", "similar")
DEFAULT_DB_NAME = "features.fvdb"
DEFAULT_SOCKET_PATH = os.environ.get("FURSEE_SIMILAR_SOCKET", "/run/fursee/similar.sock")
DEFAULT_QUERY_BATCH_SIZE = 8
DEFAULT_PREPROCESS_WORKERS = min(32, os.cpu_count() or 1)


def stage1_topk(
    ref_folder=DEFAULT_TARGET_FOLDER,
    output_folder=DEFAULT_TARGET_BUFFER,
    model_path=None,
    conf=0.5,
    iou=0.45,
    imgsz=1280,
    detector=None,
    batch_size=DEFAULT_QUERY_BATCH_SIZE,
    num_workers=DEFAULT_PREPROCESS_WORKERS,
):
    from utils.detection import crop_largest_furry_targets

    return crop_largest_furry_targets(
        input_folder=ref_folder,
        output_folder=output_folder,
        model_path=model_path,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        clear_output=True,
        detector=detector,
        batch_size=batch_size,
        num_workers=num_workers,
    )


def stage2_extract_feature(img_path, model, processor, device):
    import numpy as np
    import torch
    from PIL import Image

    print(f"Extracting reference image feature: {img_path}")

    image = Image.open(img_path).convert("RGB")
    torch_device = torch.device(device)
    inputs = processor(images=image, return_tensors="pt").to(torch_device)
    precision_context = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if torch_device.type == "cuda"
        else nullcontext()
    )

    with torch.inference_mode(), precision_context:
        embeddings = model(inputs.pixel_values)
        vec = embeddings[0].float().cpu().numpy()
        norm = np.linalg.norm(vec)
        if norm != 0:
            vec = vec / norm

    return vec


def _preprocess_reference_image(img_path, processor):
    from PIL import Image

    with Image.open(img_path) as image:
        image = image.convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
    return img_path, inputs.pixel_values[0]


def _batched(iterator, batch_size):
    while True:
        batch = list(islice(iterator, batch_size))
        if not batch:
            return
        yield batch


def _embed_reference_batch(batch, model, torch_device):
    import numpy as np
    import torch

    pixel_values = torch.stack([item[1] for item in batch])
    if torch_device.type == "cuda":
        pixel_values = pixel_values.pin_memory()
    pixel_values = pixel_values.to(
        device=torch_device,
        non_blocking=torch_device.type == "cuda",
    )
    precision_context = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if torch_device.type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode(), precision_context:
        embeddings = model(pixel_values)

    vectors = embeddings.detach().float().cpu().numpy()
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / (norms + 1e-8)
    return [
        {"crop_path": path, "vector": vector}
        for (path, _), vector in zip(batch, vectors)
    ]


def _embed_reference_batch_with_retry(batch, model, torch_device):
    import torch

    try:
        return _embed_reference_batch(batch, model, torch_device)
    except torch.cuda.OutOfMemoryError:
        if torch_device.type == "cuda":
            torch.cuda.empty_cache()
        if len(batch) == 1:
            raise RuntimeError("CUDA ran out of memory during DINO inference with batch_size=1.")
        midpoint = len(batch) // 2
        print(f"DINO CUDA memory exhausted. Splitting batch of {len(batch)} and retrying.")
        return (
            _embed_reference_batch_with_retry(batch[:midpoint], model, torch_device)
            + _embed_reference_batch_with_retry(batch[midpoint:], model, torch_device)
        )


def extract_reference_items(
    crop_paths,
    model=None,
    processor=None,
    torch_device=None,
    batch_size=DEFAULT_QUERY_BATCH_SIZE,
    num_workers=DEFAULT_PREPROCESS_WORKERS,
):
    if model is None or processor is None:
        import torch

        from utils.common import get_device, get_model_assets_path
        from utils.embedding import load_stage2_model

        print("Loading the custom embedding model for reference feature extraction.")
        local_model_path = get_model_assets_path()
        device, _ = get_device()
        torch_device = torch.device(device)
        model, processor = load_stage2_model(local_model_path, torch_device)
    elif torch_device is None:
        torch_device = next(model.parameters()).device

    batch_size = max(1, int(batch_size))
    num_workers = max(1, int(num_workers))
    active_workers = min(num_workers, len(crop_paths))
    print(f"Reference embedding pipeline: batch_size={batch_size}, workers={active_workers}.")
    for path in crop_paths:
        print(f"Preparing reference image: {path}")

    preprocess = partial(_preprocess_reference_image, processor=processor)
    reference_items = []
    if active_workers > 1:
        with ThreadPoolExecutor(max_workers=active_workers, thread_name_prefix="fursee-preprocess") as executor:
            processed = executor.map(preprocess, crop_paths)
            for batch in _batched(processed, batch_size):
                reference_items.extend(_embed_reference_batch_with_retry(batch, model, torch_device))
    else:
        processed = map(preprocess, crop_paths)
        for batch in _batched(processed, batch_size):
            reference_items.extend(_embed_reference_batch_with_retry(batch, model, torch_device))
    return reference_items


def similarity_percentage(similarity_score):
    return max(0.0, min(100.0, (float(similarity_score) + 1.0) * 50.0))


def query_stem_from_crop_path(crop_path):
    base_name = os.path.splitext(os.path.basename(crop_path))[0]
    return base_name.rsplit("_target", 1)[0]


def unique_folder_name(used_names, folder_name):
    unique_name = folder_name
    suffix = 2
    while unique_name in used_names:
        unique_name = f"{folder_name}_{suffix}"
        suffix += 1
    used_names.add(unique_name)
    return unique_name


def copy_topk_for_reference(db, ref_item, query_folder, input_root, k):
    import numpy as np

    from utils.common import find_original_image

    if k <= 0:
        return 0

    include_mask = ~db.is_augmented_mask()
    candidate_count = int(np.count_nonzero(include_mask))
    top_k_indices, similarities = db.top_k(ref_item["vector"], candidate_count, include_mask=include_mask)
    copied_sources = set()
    copied_count = 0

    for idx, similarity_score in zip(top_k_indices, similarities):
        idx = int(idx)
        metadata = db.metadata[idx]
        key = metadata.get("source_key", db.keys[idx])
        src_path = find_original_image(key, input_root)
        if not src_path:
            print(f"Original image not found for feature key: {key} (score={similarity_score:.4f})")
            continue

        abs_src = os.path.abspath(src_path)
        if abs_src in copied_sources:
            continue

        _, ext = os.path.splitext(src_path)
        percent = similarity_percentage(similarity_score)
        rank = copied_count + 1
        dst_name = f"{rank:03d}_{percent:.2f}{ext.lower()}"
        dst_path = os.path.join(query_folder, dst_name)
        shutil.copy2(src_path, dst_path)
        copied_sources.add(abs_src)
        copied_count += 1
        if copied_count >= k:
            break

    if copied_count < k:
        print(f"Only copied {copied_count} unique matched images; requested {k}.")

    return copied_count


def stage3_topk(
    reference_items,
    buffer_folder=DEFAULT_BUFFER_FOLDER,
    db_name=DEFAULT_DB_NAME,
    input_root=DEFAULT_INPUT_FOLDER,
    output_folder=DEFAULT_OUTPUT_FOLDER,
    k=60,
    db=None,
):
    from utils.common import reset_directory

    print(f"Starting stage 3: running per-query Top-{k} search.")

    if db is None:
        from utils.vector_db import VectorDatabase

        db = VectorDatabase.load_auto(buffer_folder, preferred_name=db_name)
    reset_directory(output_folder)
    print(f"Organizing Top-{k} results into {output_folder}.")

    used_names = set()
    total_copied = 0
    for ref_item in reference_items:
        folder_name = unique_folder_name(used_names, query_stem_from_crop_path(ref_item["crop_path"]))
        query_folder = os.path.join(output_folder, folder_name)
        os.makedirs(query_folder, exist_ok=True)
        copied_count = copy_topk_for_reference(
            db,
            ref_item,
            query_folder,
            input_root,
            k,
        )
        total_copied += copied_count
        print(f"   {folder_name}: copied {copied_count} matched images")

    print("Top-K search complete.")
    print(f"   Queries processed: {len(reference_items)}")
    print(f"   Matched images copied: {total_copied}")
    print(f"   Results saved to: {output_folder}")
    return {
        "queries_processed": len(reference_items),
        "matched_images": total_copied,
        "output_folder": os.path.abspath(output_folder),
    }


def build_parser():
    parser = argparse.ArgumentParser(description="Find top-k images similar to one or more target images using an existing DB.")
    parser.add_argument("--input-folder", default=DEFAULT_INPUT_FOLDER)
    parser.add_argument("--buffer-folder", default=DEFAULT_BUFFER_FOLDER)
    parser.add_argument("--db-name", default=DEFAULT_DB_NAME)
    parser.add_argument("--sim-target-folder", default=DEFAULT_TARGET_FOLDER)
    parser.add_argument("--target-buffer-folder", default=DEFAULT_TARGET_BUFFER)
    parser.add_argument("--output-folder", default=DEFAULT_OUTPUT_FOLDER)
    parser.add_argument("--k", type=int, default=1)

    parser.add_argument("--model-path", default=None)
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--query-batch-size", type=int, default=DEFAULT_QUERY_BATCH_SIZE)
    parser.add_argument("--preprocess-workers", type=int, default=DEFAULT_PREPROCESS_WORKERS)
    parser.add_argument("--direct", action="store_true", help="Bypass the resident similarity service.")
    parser.add_argument("--socket-path", default=DEFAULT_SOCKET_PATH, help=argparse.SUPPRESS)
    return parser


def run_search(
    args,
    detector=None,
    embedding_model=None,
    processor=None,
    torch_device=None,
    db=None,
):
    from utils.vector_db import require_feature_db

    total_started = time.perf_counter()
    db_path = require_feature_db(args.buffer_folder, args.db_name)
    print(f"Using existing feature database: {db_path}")

    detection_started = time.perf_counter()
    crop_paths = stage1_topk(
        ref_folder=args.sim_target_folder,
        output_folder=args.target_buffer_folder,
        model_path=args.model_path,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        detector=detector,
        batch_size=getattr(args, "query_batch_size", DEFAULT_QUERY_BATCH_SIZE),
        num_workers=getattr(args, "preprocess_workers", DEFAULT_PREPROCESS_WORKERS),
    )
    detection_seconds = time.perf_counter() - detection_started

    embedding_started = time.perf_counter()
    reference_items = extract_reference_items(
        crop_paths,
        model=embedding_model,
        processor=processor,
        torch_device=torch_device,
        batch_size=getattr(args, "query_batch_size", DEFAULT_QUERY_BATCH_SIZE),
        num_workers=getattr(args, "preprocess_workers", DEFAULT_PREPROCESS_WORKERS),
    )
    embedding_seconds = time.perf_counter() - embedding_started

    search_started = time.perf_counter()
    result = stage3_topk(
        reference_items=reference_items,
        buffer_folder=args.buffer_folder,
        db_name=args.db_name,
        input_root=args.input_folder,
        output_folder=args.output_folder,
        k=args.k,
        db=db,
    )
    search_seconds = time.perf_counter() - search_started
    total_seconds = time.perf_counter() - total_started
    images_processed = len(reference_items)
    timings = {
        "detection_seconds": detection_seconds,
        "embedding_seconds": embedding_seconds,
        "search_seconds": search_seconds,
        "total_seconds": total_seconds,
        "images_processed": images_processed,
        "average_seconds_per_image": total_seconds / images_processed if images_processed else 0.0,
    }
    result["timings"] = timings
    print_timing_summary(timings)
    return result


def print_timing_summary(timings, end_to_end_seconds=None):
    print("Timing:")
    print(f"   YOLO detection: {timings['detection_seconds']:.3f} s")
    print(f"   DINO preprocessing + embedding: {timings['embedding_seconds']:.3f} s")
    print(f"   Similarity search + copy: {timings['search_seconds']:.3f} s")
    print(f"   Pipeline total: {timings['total_seconds']:.3f} s")
    print(
        f"   Average per image: {timings['average_seconds_per_image']:.3f} s "
        f"({timings['images_processed']} images)"
    )
    if end_to_end_seconds is not None:
        print(f"   End-to-end: {end_to_end_seconds:.3f} s")


def _absolute_path(path):
    return os.path.abspath(os.path.expanduser(path))


def build_service_request(args):
    return {
        "input_folder": _absolute_path(args.input_folder),
        "buffer_folder": _absolute_path(args.buffer_folder),
        "db_name": args.db_name,
        "sim_target_folder": _absolute_path(args.sim_target_folder),
        "target_buffer_folder": _absolute_path(args.target_buffer_folder),
        "output_folder": _absolute_path(args.output_folder),
        "k": args.k,
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "query_batch_size": args.query_batch_size,
        "preprocess_workers": args.preprocess_workers,
    }


def try_resident_service(args):
    if args.direct or args.model_path is not None or not os.path.exists(args.socket_path):
        return False

    request_started = time.perf_counter()
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client.connect(args.socket_path)
        request = json.dumps(build_service_request(args), separators=(",", ":")).encode("utf-8") + b"\n"
        client.sendall(request)
        response_file = client.makefile("rb")
        response_line = response_file.readline()
    except (ConnectionError, OSError):
        return False
    finally:
        client.close()

    if not response_line:
        raise RuntimeError("The resident similarity service closed the connection without a response.")

    response = json.loads(response_line.decode("utf-8"))
    if not response.get("ok"):
        raise RuntimeError(response.get("error", "Resident similarity search failed."))

    result = response["result"]
    print("Resident similarity search complete.")
    print(f"   Queries processed: {result['queries_processed']}")
    print(f"   Matched images copied: {result['matched_images']}")
    print(f"   Results saved to: {result['output_folder']}")
    timings = result.get("timings")
    if timings:
        print_timing_summary(timings, end_to_end_seconds=time.perf_counter() - request_started)
    return True


def main():
    args = build_parser().parse_args()
    if try_resident_service(args):
        return
    run_search(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Program failed: {e}")
        raise
