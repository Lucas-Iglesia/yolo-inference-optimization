"""ONNX Runtime backend; optional static-shape CUDA I/O Binding."""
import numpy as np
import torch

from .base import InferenceBackend


class ONNXBackend(InferenceBackend):
    def __init__(self, model_path, device="cpu", precision="fp32", *, io_binding=False):
        super().__init__(model_path, device, precision)
        if io_binding and self.device.type != "cuda":
            raise ValueError("I/O Binding mode requires CUDA")
        self.io_binding = io_binding

    def load(self):
        self._check_load()
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if self.device.type == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDAExecutionProvider unavailable; install a compatible onnxruntime-gpu")
            self.stream = torch.cuda.current_stream(self.device)
            providers.insert(0, ("CUDAExecutionProvider", {
                "device_id": self.device.index,
                "use_tf32": "0",  # Match the FP32 reference without reduced-mantissa TF32.
                "user_compute_stream": str(self.stream.cuda_stream),
            }))
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.session.disable_fallback()
        if self.device.type == "cuda" and "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("ONNX Runtime failed to initialize CUDA; refusing CPU fallback")
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected one input and one decoded detection output (no NMS)")
        self.input, self.output = inputs[0], outputs[0]
        expected_type = "tensor(float)" if self.precision == "fp32" else "tensor(float16)"
        if self.input.type != expected_type or self.output.type != expected_type:
            raise ValueError(f"Model input/output must match requested precision {self.precision}; re-export the model")
        if len(self.input.shape) != 4 or len(self.output.shape) != 3:
            raise ValueError("Expected NCHW input and [N, C, candidates] output, without NMS")
        if self.io_binding and not all(isinstance(d, int) and d > 0 for d in self.output.shape):
            raise ValueError("I/O Binding currently requires a static output shape")
        self.loaded = True
        return self

    def infer(self, input_tensor):
        inputs = self.prepare(input_tensor)
        for actual, expected in zip(inputs.shape, self.input.shape):
            if isinstance(expected, int) and expected != actual:
                raise ValueError(f"Input shape {tuple(inputs.shape)} does not match {self.input.shape}")
        if not self.io_binding:
            # Prototype path includes device/host transfers on CUDA.
            output = self.session.run([self.output.name], {self.input.name: inputs.cpu().numpy()})[0]
            return torch.from_numpy(output).to(self.device)
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Use the same CUDA stream for load() and infer()")
        # Own each returned tensor so a later infer() cannot overwrite it.
        output = torch.empty(tuple(self.output.shape), device=self.device, dtype=self.dtype)
        binding = self.session.io_binding()
        element_type = np.float32 if self.precision == "fp32" else np.float16
        binding.bind_input(self.input.name, "cuda", self.device.index, element_type, tuple(inputs.shape), inputs.data_ptr())
        binding.bind_output(self.output.name, "cuda", self.device.index, element_type, tuple(output.shape), output.data_ptr())
        self.session.run_with_iobinding(binding)
        return output
