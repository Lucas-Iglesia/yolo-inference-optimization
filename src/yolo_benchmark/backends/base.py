"""Common model-only inference contract (no resizing, normalization or NMS)."""
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch


class InferenceBackend(ABC):
    """Accept NCHW RGB floats already normalized to [0, 1].

    Return a torch.Tensor on the selected device, containing decoded predictions
    before NMS, in the exported [batch, channels, candidates] layout.
    Instances are not thread-safe. Call load() before prepare()/infer().
    """

    def __init__(self, model_path, device="cpu", precision="fp32"):
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Only cpu and cuda devices are supported")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda:0")
        if precision not in {"fp32", "fp16"}:
            raise ValueError("precision must be fp32 or fp16")
        if precision == "fp16" and self.device.type == "cpu":
            raise ValueError("FP16 requires CUDA in these backends")
        self.precision = precision
        self.dtype = torch.float32 if precision == "fp32" else torch.float16
        self.loaded = False

    def _check_load(self):
        self.loaded = False
        if not self.model_path.is_file():
            raise FileNotFoundError(self.model_path)
        if self.device.type == "cuda":
            if not torch.cuda.is_available() or self.device.index >= torch.cuda.device_count():
                raise RuntimeError(f"CUDA device unavailable: {self.device}")

    def prepare(self, input_tensor):
        """Convert/copy input; call once outside timing for model-only benchmarks."""
        if not self.loaded:
            raise RuntimeError("Call load() before inference")
        if isinstance(input_tensor, np.ndarray):
            input_tensor = torch.from_numpy(np.ascontiguousarray(input_tensor))
        if not isinstance(input_tensor, torch.Tensor):
            raise TypeError("Input must be a NumPy array or torch.Tensor")
        if input_tensor.ndim != 4 or input_tensor.shape[1] != 3 or any(d <= 0 for d in input_tensor.shape):
            raise ValueError("Expected non-empty NCHW input with 3 RGB channels")
        if not input_tensor.is_floating_point():
            raise TypeError("Input must be floating point and already normalized")
        return input_tensor.detach().to(device=self.device, dtype=self.dtype).contiguous()

    @abstractmethod
    def load(self):
        """Load and validate the model. Return self."""

    @abstractmethod
    def infer(self, input_tensor):
        """Return raw decoded predictions as a torch.Tensor."""

    def synchronize(self):
        """Wait for all work on the selected CUDA device; no-op on CPU."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
