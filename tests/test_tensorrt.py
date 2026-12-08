"""CPU contract tests with a simulated TensorRT API; CUDA execution is separate."""
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from yolo_benchmark.backends import TensorRTBackend
from yolo_benchmark.benchmark.runner import validate_config
from yolo_benchmark.utils.hardware import file_identity
from yolo_benchmark.utils.tensorrt import read_engine


class TensorRTTests(unittest.TestCase):
    def test_raw_and_ultralytics_container(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.engine"
            path.write_bytes(b"raw-plan")
            self.assertEqual(read_engine(path), (b"raw-plan", {}))
            header = json.dumps({"task": "detect"}).encode()
            path.write_bytes(len(header).to_bytes(4, "little") + header + b"plan")
            self.assertEqual(read_engine(path), (b"plan", {"task": "detect"}))
            path.write_bytes(b"")
            with self.assertRaises(ValueError):
                read_engine(path)

    def test_fp16_config_requires_explicit_thresholds_and_gpu(self):
        import yaml
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/benchmark_phase6.yaml").read_text())
        self.assertIn("tensorrt_fp16", validate_config(config)["backends"])
        config["benchmark"].pop("fp16_atol")
        with self.assertRaises(ValueError):
            validate_config(config)
        with self.assertRaises(ValueError):
            TensorRTBackend("unused", device="cpu", precision="fp32")

    def test_buffers_reused_failures_and_provenance(self):
        addresses, calls = {}, []
        context = SimpleNamespace(
            set_tensor_address=lambda n, p: addresses.setdefault(n, p) is not None,
            execute_async_v3=lambda **kw: calls.append(kw) is None)
        engine = SimpleNamespace(num_io_tensors=2,
            get_tensor_name=lambda i: ["images", "output"][i],
            get_tensor_mode=lambda n: "in" if n == "images" else "out",
            get_tensor_shape=lambda n: (1, 3, 32, 32) if n == "images" else (1, 84, 21),
            get_tensor_location=lambda n: "device", get_tensor_format=lambda n: "linear",
            get_tensor_dtype=lambda n: "float32", create_execution_context=lambda: context)
        class Logger:
            WARNING = 1
            def __init__(self, _): pass
        trt = SimpleNamespace(Logger=Logger, init_libnvinfer_plugins=lambda *a: True,
            Runtime=lambda _: SimpleNamespace(deserialize_cuda_engine=lambda _: engine),
            TensorIOMode=SimpleNamespace(INPUT="in", OUTPUT="out"),
            TensorLocation=SimpleNamespace(DEVICE="device"), TensorFormat=SimpleNamespace(LINEAR="linear"),
            float32="float32", float16="float16")
        runtime = {"tensorrt": "10.test", "gpu": "test", "compute_capability": [7, 5]}
        empty = torch.empty
        stream = SimpleNamespace(cuda_stream=7)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.engine"
            path.write_bytes(b"plan")
            sidecar = path.with_suffix(".engine.json")
            provenance = {"sha256": file_identity(path)["sha256"], "precision": "fp16", "runtime": runtime}
            sidecar.write_text(json.dumps(provenance))
            with patch.dict("sys.modules", {"tensorrt": trt}), patch("yolo_benchmark.backends.tensorrt.preflight", return_value=runtime), patch.object(TensorRTBackend, "_check_load"), patch("torch.cuda.device", return_value=nullcontext()), patch("torch.cuda.current_stream", return_value=stream), patch("torch.empty", side_effect=lambda shape, **kw: empty(shape, dtype=kw["dtype"])):
                backend = TensorRTBackend(path).load()
                self.assertEqual(backend.dtype, torch.float32)  # FP16 policy may have FP32 I/O.
                first_address = backend.output_buffer.data_ptr()
                # Simulate already-prepared input; allocation/load behavior uses real CPU tensors.
                with patch.object(backend, "prepare", return_value=backend.input_buffer):
                    first = backend.infer(backend.input_buffer)
                    second = backend.infer(backend.input_buffer)
                    self.assertIs(first, second)
                    self.assertEqual(second.data_ptr(), first_address)
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(addresses["output"], first_address)
                    context.execute_async_v3 = lambda **kw: False
                    with self.assertRaises(RuntimeError):
                        backend.infer(backend.input_buffer)
                provenance["precision"] = "fp32"
                sidecar.write_text(json.dumps(provenance))
                with self.assertRaisesRegex(ValueError, "precision"):
                    TensorRTBackend(path).load()
                provenance["precision"] = "fp16"
                provenance["sha256"] = "wrong"
                sidecar.write_text(json.dumps(provenance))
                with self.assertRaisesRegex(ValueError, "hash"):
                    TensorRTBackend(path).load()


@unittest.skipUnless(torch.cuda.is_available(), "TensorRT integration requires a CUDA GPU")
class TensorRTIntegrationTests(unittest.TestCase):
    def test_exported_engine_on_gpu(self):
        from yolo_benchmark.backends import PyTorchBackend
        from yolo_benchmark.evaluation.consistency import check_consistency
        root = Path(__file__).resolve().parents[1]
        engine_path = root / "models/yolo11n.engine"
        if not engine_path.exists():
            self.skipTest("Export models_phase6.yaml before running the TensorRT integration test")
        backend = TensorRTBackend(engine_path).load()
        reference = PyTorchBackend(root / "models/yolo11n.pt", device="cuda").load()
        torch.manual_seed(0)
        inputs = torch.rand(tuple(backend.input_buffer.shape), device="cuda")
        addresses = [backend.input_buffer.data_ptr(), backend.output_buffer.data_ptr()]
        for sample in (torch.zeros_like(inputs), torch.ones_like(inputs), inputs):
            result = check_consistency(reference, backend, sample, rtol=0.01, atol=0.01)
            self.assertTrue(result["passed"], result)
            prepared = backend.prepare(sample)
            output = backend.infer(prepared)
            backend.synchronize()
            self.assertEqual(prepared.data_ptr(), addresses[0])
            self.assertEqual(output.data_ptr(), addresses[1])
