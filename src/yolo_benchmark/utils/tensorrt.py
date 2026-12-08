"""Optional TensorRT dependency and engine container helpers."""
import json
from pathlib import Path


def preflight(device="cuda:0"):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("TensorRT requires CUDA; select a Colab GPU runtime")
    try:
        import tensorrt as trt
    except (ImportError, OSError) as exc:
        raise RuntimeError("TensorRT is unavailable. Install a TensorRT package compatible with the Colab CUDA runtime, then restart if required") from exc
    if int(trt.__version__.split('.')[0]) < 10:
        raise RuntimeError("This backend requires TensorRT >= 10 (named tensor API)")
    with torch.cuda.device(device):
        torch.empty(1, device=device)
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        if runtime is None:
            raise RuntimeError("TensorRT runtime initialization failed")
    return {"tensorrt": trt.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "compute_capability": list(torch.cuda.get_device_capability(device))}


def read_engine(path):
    """Accept raw plans or Ultralytics' uint32-length + JSON + plan container."""
    data = Path(path).read_bytes()
    if not data:
        raise ValueError("Empty TensorRT engine")
    if len(data) > 4:
        size = int.from_bytes(data[:4], "little")
        if 0 < size < len(data) - 4 and data[4:5] == b'{':
            try:
                metadata = json.loads(data[4:4 + size].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Malformed Ultralytics TensorRT metadata") from exc
            if not isinstance(metadata, dict):
                raise ValueError("TensorRT metadata must be an object")
            return data[4 + size:], metadata
    return data, {}
