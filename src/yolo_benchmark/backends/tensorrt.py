"""Static batch-1 TensorRT execution with persistent CUDA buffers.

The returned output is BORROWED: it is overwritten by the next infer().
Synchronize and clone it if it must be retained. Instances are not thread-safe.
"""
import json

import torch

from .base import InferenceBackend
from yolo_benchmark.utils.hardware import file_identity
from yolo_benchmark.utils.tensorrt import preflight, read_engine


class TensorRTBackend(InferenceBackend):
    def __init__(self, model_path, device="cuda:0", precision="fp16"):
        super().__init__(model_path, device, precision)
        if self.device.type != "cuda":
            raise ValueError("TensorRT requires a CUDA device")

    def load(self):
        self._check_load()
        self.runtime_info = preflight(str(self.device))
        import tensorrt as trt

        # Precision is a build policy, not necessarily the engine's I/O dtype.
        sidecar = self.model_path.with_suffix(".engine.json")
        if not sidecar.is_file():
            raise ValueError("Missing engine provenance (.engine.json); re-export with scripts/export_models.py")
        self.provenance = json.loads(sidecar.read_text())
        if self.provenance["sha256"] != file_identity(self.model_path)["sha256"]:
            raise ValueError("Engine provenance hash mismatch; re-export")
        if self.provenance["precision"] != self.precision:
            raise ValueError("Requested precision differs from engine build policy")
        for key in ("tensorrt", "gpu", "compute_capability"):
            if self.provenance["runtime"][key] != self.runtime_info[key]:
                raise ValueError(f"Engine environment differs ({key}); rebuild on this GPU/runtime")
        plan, self.export_metadata = read_engine(self.model_path)
        with torch.cuda.device(self.device):
            self.logger = trt.Logger(trt.Logger.WARNING)
            trt.init_libnvinfer_plugins(self.logger, "")
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(plan)
            if self.engine is None:
                raise RuntimeError("Cannot deserialize TensorRT engine; check CUDA/TensorRT compatibility and rebuild")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("TensorRT execution context creation failed")
            names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
            inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
            outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
            if len(inputs) != 1 or len(outputs) != 1:
                raise ValueError("Expected one input and one pre-NMS output")
            self.input_name, self.output_name = inputs[0], outputs[0]
            self.buffers = {}
            for name in names:
                shape = tuple(self.engine.get_tensor_shape(name))
                if any(d <= 0 for d in shape):
                    raise ValueError("Dynamic engines are not supported in phase 6")
                if self.engine.get_tensor_location(name) != trt.TensorLocation.DEVICE or self.engine.get_tensor_format(name) != trt.TensorFormat.LINEAR:
                    raise ValueError("Only device-resident LINEAR tensors are supported")
                dtype = {trt.float32: torch.float32, trt.float16: torch.float16}.get(self.engine.get_tensor_dtype(name))
                if dtype is None:
                    raise ValueError("Only FP32/FP16 engine I/O is supported")
                self.buffers[name] = torch.empty(shape, dtype=dtype, device=self.device)
                if not self.context.set_tensor_address(name, self.buffers[name].data_ptr()):
                    raise RuntimeError(f"Cannot bind TensorRT buffer: {name}")
            self.input_buffer = self.buffers[self.input_name]
            self.output_buffer = self.buffers[self.output_name]
            if self.input_buffer.ndim != 4 or self.input_buffer.shape[:2] != (1, 3):
                raise ValueError("Expected static NCHW RGB input with batch 1")
            if self.output_buffer.ndim != 3 or self.output_buffer.shape[0] != 1:
                raise ValueError("Expected decoded output [1, channels, candidates]")
            self.dtype = self.input_buffer.dtype
            self.stream = torch.cuda.current_stream(self.device)
        self.loaded = True
        return self

    def prepare(self, input_tensor):
        inputs = super().prepare(input_tensor)
        if inputs.shape != self.input_buffer.shape:
            raise ValueError(f"Input shape {tuple(inputs.shape)} does not match {tuple(self.input_buffer.shape)}")
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Use the same CUDA stream for load, prepare and infer")
        if inputs.data_ptr() != self.input_buffer.data_ptr():
            self.input_buffer.copy_(inputs)
        return self.input_buffer

    def infer(self, input_tensor):
        self.prepare(input_tensor)
        with torch.cuda.device(self.device):
            if not self.context.execute_async_v3(stream_handle=self.stream.cuda_stream):
                raise RuntimeError("TensorRT execute_async_v3 failed")
        return self.output_buffer
