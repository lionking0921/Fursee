import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import torch
from tqdm import tqdm
from ultralytics import YOLO

from utils.common import get_cut_model_path, get_device, list_image_files, reset_directory


def crop_furry_detections(
    input_folder="test_sets/input",
    output_folder="buffer",
    model_path=None,
    conf=0.5,
    iou=0.45,
    imgsz=1280,
    clear_output=True,
):
    """Detect furry targets with YOLO and save cropped regions."""
    if model_path is None:
        model_path = get_cut_model_path()

    model = YOLO(model_path)
    device, half = get_device()
    if clear_output:
        reset_directory(output_folder)
    else:
        os.makedirs(output_folder, exist_ok=True)

    image_paths = [
        os.path.join(input_folder, f)
        for f in list_image_files(input_folder)
    ]

    for img_path in tqdm(image_paths, desc="Processing images", unit="image"):
        results = model.predict(
            source=img_path,
            device=device,
            half=half,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            verbose=False,
        )

        result = results[0]
        boxes = result.boxes
        if len(boxes) == 0:
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"Skipping unreadable image: {img_path}")
            continue
        img_name = os.path.splitext(os.path.basename(img_path))[0]

        for i, box in enumerate(boxes):
            cls_id = int(box.cls[0])
            cls_name = result.names[cls_id]
            if cls_name != "furry":
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            h, w, _ = img.shape
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            face_crop = img[y1:y2, x1:x2]
            if face_crop.size == 0:
                print(f"Skipping empty crop from image: {img_path}")
                continue

            conf_score = float(box.conf[0])
            save_name = f"{img_name}_{i}_{conf_score:.2f}.jpg"
            save_path = os.path.join(output_folder, save_name)
            if not clear_output and os.path.exists(save_path):
                print(f"Skipping existing crop in append mode: {save_path}")
                continue
            cv2.imwrite(save_path, face_crop)

    print("Stage 1 complete.")
    return output_folder


def _largest_furry_box_from_result(result, image_shape, image_path):
    h, w = image_shape[:2]
    boxes = result.boxes
    if len(boxes) == 0:
        raise ValueError(f"No target was detected in image: {image_path}")

    max_area = 0
    best_box = None
    best_conf = 0.0
    for box in boxes:
        cls_id = int(box.cls[0])
        cls_name = result.names[cls_id]
        if cls_name != "furry":
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        area = (x2 - x1) * (y2 - y1)
        if area > max_area:
            max_area = area
            best_box = (x1, y1, x2, y2)
            best_conf = float(box.conf[0])

    if best_box is None:
        raise ValueError(f"No furry target was detected in image: {image_path}")

    return best_box, best_conf


def _find_largest_furry_box(model, image_path, device, half, conf, iou, imgsz):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Unable to read image: {image_path}")

    results = model.predict(
        source=img,
        device=device,
        half=half,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        verbose=False,
    )
    best_box, best_conf = _largest_furry_box_from_result(results[0], img.shape, image_path)
    return img, best_box, best_conf


def _save_largest_furry_crop(model, image_path, output_path, device, half, conf, iou, imgsz):
    img, best_box, _ = _find_largest_furry_box(model, image_path, device, half, conf, iou, imgsz)
    x1, y1, x2, y2 = best_box
    face_crop = img[y1:y2, x1:x2]
    if face_crop.size == 0:
        raise ValueError(f"Largest target crop is empty: {image_path}")
    cv2.imwrite(output_path, face_crop)
    return output_path


def crop_largest_furry_target(
    ref_image_path="topk_test/ref.png",
    output_folder="topk_test",
    output_name="temp.png",
    model_path=None,
    conf=0.5,
    iou=0.45,
    imgsz=1280,
):
    """Detect and crop the largest furry target in a reference image."""
    print("Starting stage 1: detecting and cropping the largest target.")
    if model_path is None:
        model_path = get_cut_model_path()

    model = YOLO(model_path)
    device, half = get_device()
    os.makedirs(output_folder, exist_ok=True)

    if not os.path.exists(ref_image_path):
        raise FileNotFoundError(f"Reference image not found: {ref_image_path}")

    temp_path = os.path.join(output_folder, output_name)
    _save_largest_furry_crop(model, ref_image_path, temp_path, device, half, conf, iou, imgsz)

    print(f"Largest target crop saved to {temp_path}.")
    return temp_path


def crop_largest_furry_targets(
    input_folder,
    output_folder,
    model_path=None,
    conf=0.5,
    iou=0.45,
    imgsz=1280,
    clear_output=True,
    detector=None,
    batch_size=8,
    num_workers=None,
):
    """Crop the largest furry target from each image in a folder."""
    print(f"Starting stage 1: detecting largest targets in {input_folder}.")
    if model_path is None:
        model_path = get_cut_model_path()

    if clear_output:
        reset_directory(output_folder)
    else:
        os.makedirs(output_folder, exist_ok=True)

    image_files = list_image_files(input_folder)
    if not image_files:
        raise ValueError(f"No supported image files found in {input_folder}.")

    model = detector if detector is not None else YOLO(model_path)
    device, half = get_device()
    batch_size = max(1, int(batch_size))
    if num_workers is None:
        num_workers = min(32, os.cpu_count() or 1)
    num_workers = max(1, int(num_workers))
    active_workers = min(num_workers, len(image_files))
    print(f"Query detection pipeline: batch_size={batch_size}, workers={active_workers}.")

    image_paths = [os.path.join(input_folder, img_name) for img_name in image_files]
    cv2.setNumThreads(1)
    if active_workers > 1:
        with ThreadPoolExecutor(max_workers=active_workers, thread_name_prefix="fursee-image") as executor:
            images = list(executor.map(cv2.imread, image_paths))
    else:
        images = [cv2.imread(path) for path in image_paths]

    loaded_items = []
    for index, (img_name, img_path, img) in enumerate(zip(image_files, image_paths, images)):
        if img is None:
            print(f"Skipping target image {img_path}: unable to read image")
            continue
        loaded_items.append((index, img_name, img_path, img))

    crop_paths = []

    offset = 0
    current_batch_size = batch_size
    progress = tqdm(total=len(loaded_items), desc="Processing target images", unit="image")
    while offset < len(loaded_items):
        batch = loaded_items[offset:offset + current_batch_size]
        try:
            results = model.predict(
                source=[item[3] for item in batch],
                device=device,
                half=half,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                batch=len(batch),
                verbose=False,
            )
        except torch.cuda.OutOfMemoryError:
            if current_batch_size == 1:
                progress.close()
                raise RuntimeError("CUDA ran out of memory during YOLO inference with batch_size=1.")
            torch.cuda.empty_cache()
            current_batch_size = max(1, current_batch_size // 2)
            print(f"YOLO CUDA memory exhausted. Retrying with batch_size={current_batch_size}.")
            continue

        if len(results) != len(batch):
            progress.close()
            raise RuntimeError("YOLO returned a different number of results than input images.")

        for (index, img_name, img_path, img), result in zip(batch, results):
            stem = os.path.splitext(img_name)[0]
            output_name = f"{stem}_target{index}_1.00.jpg"
            output_path = os.path.join(output_folder, output_name)
            try:
                best_box, _ = _largest_furry_box_from_result(result, img.shape, img_path)
                x1, y1, x2, y2 = best_box
                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    raise ValueError(f"Largest target crop is empty: {img_path}")
                if not cv2.imwrite(output_path, crop):
                    raise ValueError(f"Unable to save target crop: {output_path}")
                crop_paths.append(output_path)
            except ValueError as e:
                print(f"Skipping target image {img_path}: {e}")

        offset += len(batch)
        progress.update(len(batch))

    progress.close()

    if not crop_paths:
        raise ValueError(f"No furry target crops were produced from {input_folder}.")

    print(f"Largest target crops saved to {output_folder}.")
    return crop_paths
