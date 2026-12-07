"""Real CPU inference tests; no pretrained weights or network access required."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper
import torch

from yolo_benchmark.backends import ONNXBackend, PyTorchBackend
from yolo_benchmark.evaluation.consistency import compare_outputs, check_consistency


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.onnx = cls.root / "reshape.onnx"
        # Real ORT inference of a simple shape-preserving-in-content graph.
        graph = helper.make_graph([
            helper.make_node("Constant", [], ["shape"], value=helper.make_tensor("shape", TensorProto.INT64, [3], [1, 3, 1024])),
            helper.make_node("Reshape", ["images", "shape"], ["output"]),
        ], "test", [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])],
           [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 1024])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        onnx.save(model, cls.onnx)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_real_onnx_inference_and_output_ownership(self):
        backend = ONNXBackend(self.onnx).load()
        x = np.random.default_rng(0).random((1, 3, 32, 32), dtype=np.float32)
        first = backend.infer(x)
        backend.infer(np.zeros_like(x))
        np.testing.assert_array_equal(first.numpy(), x.reshape(1, 3, 1024))
        self.assertEqual(first.device.type, "cpu")
        backend.synchronize()

    def test_input_validation(self):
        backend = ONNXBackend(self.onnx)
        with self.assertRaises(RuntimeError):
            backend.infer(np.zeros((1, 3, 32, 32), np.float32))
        backend.load()
        for shape in ((1, 3, 64, 64), (1, 32, 32, 3), (0, 3, 32, 32)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                backend.infer(np.zeros(shape, np.float32))
        with self.assertRaises(TypeError):
            backend.infer(np.zeros((1, 3, 32, 32), np.uint8))
        x = torch.zeros(1, 3, 32, 32, requires_grad=True).transpose(2, 3)
        self.assertFalse(backend.infer(x).requires_grad)

    def test_precision_and_device_guards(self):
        for cls in (PyTorchBackend, ONNXBackend):
            with self.assertRaises(ValueError):
                cls(self.onnx, precision="fp16")
            with self.assertRaises(FileNotFoundError):
                cls(self.root / "missing").load()
            with patch("torch.cuda.is_available", return_value=False), self.assertRaises(RuntimeError):
                cls(self.onnx, device="cuda").load()
        with self.assertRaises(ValueError):
            ONNXBackend(self.onnx, io_binding=True)

    def test_comparison_rejects_broadcast_nan_and_large_errors(self):
        a = torch.ones(1, 3, 4)
        self.assertTrue(compare_outputs(a, a)["passed"])
        result = compare_outputs(a, a + 1)
        self.assertFalse(result["passed"])
        self.assertEqual(result["mae"], 1)
        for b in (np.ones((3, 4)), np.full((1, 3, 4), np.nan)):
            with self.assertRaises(ValueError):
                compare_outputs(a, b)
        with self.assertRaises(ValueError):
            compare_outputs(a, a, atol=-1)


class YOLOIntegrationTests(unittest.TestCase):
    def test_real_yolo_checkpoint_and_onnx_agree(self):
        from ultralytics import YOLO

        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "test.pt"
            # Architecture ships with Ultralytics: no checkpoint download.
            model = YOLO("yolo11n.yaml")
            model.save(weights)
            exported = YOLO(str(weights)).export(format="onnx", imgsz=64, batch=1, device="cpu", simplify=False, opset=17)
            reference = PyTorchBackend(weights).load()
            candidate = ONNXBackend(exported).load()
            inputs = np.random.default_rng(0).random((1, 3, 64, 64), dtype=np.float32)
            result = check_consistency(reference, candidate, inputs)
            self.assertTrue(result["passed"], result)
            self.assertEqual(result["shape"], [1, 84, 84])
            self.assertFalse(reference.model.training)
            self.assertFalse(reference.infer(inputs).requires_grad)
            # Exercise the exact CLI used in Colab, including its JSON report.
            import json
            import subprocess
            import sys
            report = Path(directory) / "report.json"
            subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/check_backends.py"),
                            "--weights", str(weights), "--onnx", str(exported), "--image-size", "64",
                            "--report", str(report)], check=True)
            self.assertEqual(json.loads(report.read_text())["status"], "success")


class CUDAProviderGuards(unittest.TestCase):
    def test_missing_cuda_provider_is_not_silently_accepted(self):
        import onnxruntime as ort
        backend = ONNXBackend("unused.onnx", device="cuda")
        with patch.object(backend, "_check_load"), patch.object(ort, "get_available_providers", return_value=["CPUExecutionProvider"]):
            with self.assertRaisesRegex(RuntimeError, "CUDAExecutionProvider unavailable"):
                backend.load()

    def test_failed_cuda_initialization_is_not_silently_accepted(self):
        import onnxruntime as ort
        from unittest.mock import MagicMock
        backend = ONNXBackend("unused.onnx", device="cuda")
        session = MagicMock()
        session.get_providers.return_value = ["CPUExecutionProvider"]
        with patch.object(backend, "_check_load"), patch.object(ort, "get_available_providers", return_value=["CUDAExecutionProvider"]), patch("torch.cuda.current_stream"), patch.object(ort, "InferenceSession", return_value=session):
            with self.assertRaisesRegex(RuntimeError, "failed to initialize CUDA"):
                backend.load()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class CUDAIntegrationTests(unittest.TestCase):
    def test_yolo_cuda_session_run_and_binding(self):
        from ultralytics import YOLO
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "test.pt"
            YOLO("yolo11n.yaml").save(weights)
            exported = YOLO(str(weights)).export(format="onnx", imgsz=64, batch=1, device="cpu", simplify=False, opset=17)
            reference = PyTorchBackend(weights, device="cuda").load()
            inputs = torch.rand(1, 3, 64, 64, device="cuda")
            for binding in (False, True):
                with self.subTest(io_binding=binding):
                    candidate = ONNXBackend(exported, device="cuda", io_binding=binding).load()
                    result = check_consistency(reference, candidate, inputs)
                    self.assertTrue(result["passed"], result)
                    output = candidate.infer(inputs)
                    candidate.synchronize()
                    self.assertEqual(output.device, torch.device("cuda:0"))
                    saved = output.clone()
                    candidate.infer(torch.zeros_like(inputs))
                    candidate.synchronize()
                    torch.testing.assert_close(output, saved)


if __name__ == "__main__":
    unittest.main()
