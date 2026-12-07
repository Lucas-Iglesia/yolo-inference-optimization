"""Ultralytics detection checkpoint backend."""
import torch

from .base import InferenceBackend


class PyTorchBackend(InferenceBackend):
    def load(self):
        self._check_load()
        from ultralytics import YOLO

        wrapper = YOLO(str(self.model_path))
        if wrapper.task != "detect":
            raise ValueError("Only detection checkpoints are supported")
        self.model = wrapper.model.to(device=self.device, dtype=self.dtype).eval()
        self.loaded = True
        return self

    def infer(self, input_tensor):
        inputs = self.prepare(input_tensor)
        stride = int(self.model.stride.max())
        if any(size % stride for size in inputs.shape[2:]):
            raise ValueError(f"Input height and width must be multiples of {stride}")
        with torch.inference_mode():
            result = self.model(inputs)
        # YOLO11: decoded predictions plus auxiliary feature maps.
        result = result[0] if isinstance(result, (tuple, list)) else result
        if not isinstance(result, torch.Tensor) or result.ndim != 3:
            raise ValueError("Expected YOLO decoded predictions [N, C, candidates]")
        return result
