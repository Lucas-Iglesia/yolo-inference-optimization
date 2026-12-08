"""Capture the environment outside timed regions."""
import hashlib
from importlib.metadata import PackageNotFoundError, version
import os
import platform
import subprocess

import torch


def file_identity(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest()}


def collect_hardware(device, repo_root):
    device = torch.device(device)
    packages = {}
    for name in ("torch", "ultralytics", "numpy", "onnxruntime", "onnxruntime-gpu", "onnx", "PyYAML", "tensorrt"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    def command(args):
        try:
            return subprocess.check_output(args, cwd=repo_root, text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
        except (OSError, subprocess.SubprocessError):
            return None
    result = {"platform": platform.platform(), "python": platform.python_version(),
              "cpu": platform.processor(), "cpu_count": os.cpu_count(), "packages": packages,
              "device": str(device), "torch_threads": torch.get_num_threads(),
              "torch_interop_threads": torch.get_num_interop_threads(),
              "cuda_runtime": torch.version.cuda,
              "cudnn_version": torch.backends.cudnn.version(),
              "cudnn_benchmark": torch.backends.cudnn.benchmark,
              "cudnn_deterministic": torch.backends.cudnn.deterministic,
              "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
              "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
              "git_commit": command(["git", "rev-parse", "HEAD"]),
              "git_status": command(["git", "status", "--porcelain"])}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        result["gpu"] = {"name": properties.name, "total_memory_bytes": properties.total_memory,
                         "compute_capability": [properties.major, properties.minor]}
        result["nvidia_smi"] = command(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version", "--format=csv,noheader"])
    return result
