import argparse
import json
import os
import socket
import socketserver
import traceback
from types import SimpleNamespace

import torch
from ultralytics import YOLO

from similar import DEFAULT_BUFFER_FOLDER, DEFAULT_DB_NAME, DEFAULT_SOCKET_PATH, run_search
from utils.common import get_cut_model_path, get_device, get_model_assets_path
from utils.embedding import load_stage2_model
from utils.vector_db import VectorDatabase, require_feature_db


class SimilarRuntime:
    def __init__(self):
        device, _ = get_device()
        self.torch_device = torch.device(device)
        self.search_device = self._select_search_device()

        print("Loading the resident YOLO detector.", flush=True)
        self.detector = YOLO(get_cut_model_path())
        self.detector.to(device)

        print("Loading the resident DINOv3 embedding model.", flush=True)
        self.embedding_model, self.processor = load_stage2_model(
            get_model_assets_path(),
            self.torch_device,
        )

        self.db = None
        self.db_signature = None
        print(f"Resident models ready on {self.torch_device}.", flush=True)
        precision = "FP16 autocast" if self.torch_device.type == "cuda" else "FP32"
        print(f"Inference precision: {precision}.", flush=True)
        print(f"Vector search device: {self.search_device}.", flush=True)
        try:
            self._load_db(os.path.abspath(DEFAULT_BUFFER_FOLDER), DEFAULT_DB_NAME)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Default vector database preload skipped: {exc}", flush=True)

    def _select_search_device(self):
        if self.torch_device.type != "cuda":
            return torch.device("cpu")
        if torch.cuda.device_count() > 1:
            return torch.device("cuda:1")
        return self.torch_device

    def _load_db(self, buffer_folder, db_name):
        db_path = require_feature_db(buffer_folder, db_name)
        stat_result = os.stat(db_path)
        signature = (db_path, stat_result.st_mtime_ns, stat_result.st_size)
        if signature != self.db_signature:
            print(f"Loading vector database: {db_path}", flush=True)
            self.db = VectorDatabase.load_auto(buffer_folder, preferred_name=db_name)
            try:
                self.db.enable_torch_search(self.search_device)
            except (RuntimeError, ValueError) as exc:
                self.db.disable_torch_search()
                print(f"GPU vector index unavailable; using CPU search: {exc}", flush=True)
            print(
                f"Vector database ready: {len(self.db.keys)} vectors, "
                f"dimension {self.db.dimension}, search on {self.db.search_device}.",
                flush=True,
            )
            self.db_signature = signature
        return self.db

    def search(self, request):
        args = SimpleNamespace(**request, model_path=None)
        db = self._load_db(args.buffer_folder, args.db_name)
        return run_search(
            args,
            detector=self.detector,
            embedding_model=self.embedding_model,
            processor=self.processor,
            torch_device=self.torch_device,
            db=db,
        )


class SimilarRequestHandler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            request_line = self.rfile.readline(1024 * 1024)
            if not request_line:
                return
            request = json.loads(request_line.decode("utf-8"))
            result = self.server.runtime.search(request)
            response = {"ok": True, "result": result}
        except Exception as exc:
            traceback.print_exc()
            response = {"ok": False, "error": str(exc)}

        payload = json.dumps(response, separators=(",", ":")).encode("utf-8") + b"\n"
        self.wfile.write(payload)


class SimilarServer(socketserver.UnixStreamServer):
    def __init__(self, socket_path, runtime):
        self.runtime = runtime
        super().__init__(socket_path, SimilarRequestHandler)


def socket_is_active(socket_path):
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client.connect(socket_path)
        return True
    except OSError:
        return False
    finally:
        client.close()


def prepare_socket_path(socket_path):
    parent = os.path.dirname(socket_path)
    if parent:
        os.makedirs(parent, mode=0o700, exist_ok=True)
    if os.path.lexists(socket_path):
        if socket_is_active(socket_path):
            raise RuntimeError(f"A similarity service is already listening on {socket_path}.")
        os.unlink(socket_path)


def build_parser():
    parser = argparse.ArgumentParser(description="Run the resident Fursee similarity service.")
    parser.add_argument("--socket-path", default=DEFAULT_SOCKET_PATH)
    return parser


def main():
    args = build_parser().parse_args()
    runtime = SimilarRuntime()
    prepare_socket_path(args.socket_path)

    server = SimilarServer(args.socket_path, runtime)
    os.chmod(args.socket_path, 0o600)
    print(f"Listening on {args.socket_path}.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if os.path.lexists(args.socket_path):
            os.unlink(args.socket_path)


if __name__ == "__main__":
    main()
