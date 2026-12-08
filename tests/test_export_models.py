"""Dependency-free checks; the real model comparison runs during Colab export."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("export_models", Path(__file__).resolve().parents[1] / "scripts/export_models.py")
export = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(export)
CONFIG = {
    "models": [{"name": "yolo11n", "weights": "yolo11n.pt", "image_size": 640, "batch_size": 1}],
    "exports": {"onnx": {"enabled": True, "dynamic": False, "simplify": True}, "tensorrt": {"enabled": False, "precision": "fp16"}},
}


class ExportTests(unittest.TestCase):
    def test_default_config(self):
        self.assertEqual(export.validate_config(copy.deepcopy(CONFIG)), CONFIG)

    def test_invalid_configuration(self):
        for field, value in (("name", "../escape"), ("image_size", 641), ("batch_size", True), ("weights", "model.onnx")):
            config = copy.deepcopy(CONFIG)
            config["models"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                export.validate_config(config)
        config = copy.deepcopy(CONFIG)
        config["models"] *= 2
        with self.assertRaises(ValueError):
            export.validate_config(config)

    def test_export_failure_is_recorded_and_propagated(self):
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(sys.modules, {"torch": torch, "ultralytics": types.SimpleNamespace(YOLO=lambda _: (_ for _ in ()).throw(RuntimeError("download failed")))}):
                with self.assertRaisesRegex(RuntimeError, "download failed"):
                    export.export_one(CONFIG["models"][0], CONFIG["exports"], Path(directory), Path(directory))
            report = json.loads((Path(directory) / "yolo11n.metadata.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIn("download failed", report["error"])

    def test_tensorrt_does_not_replace_validated_onnx(self):
        class FakeYOLO:
            task = "detect"

            def __init__(self, path):
                self.path = Path(path)
                self.path.write_bytes(b"weights")

            def export(self, **kwargs):
                onnx = self.path.with_suffix(".onnx")
                onnx.write_bytes(b"fp32" if kwargs["format"] == "onnx" else b"fp16")
                if kwargs["format"] == "onnx":
                    return str(onnx)
                engine = self.path.with_suffix(".engine")
                engine.write_bytes(b"engine")
                return str(engine)

        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: "test GPU"), version=types.SimpleNamespace(cuda="test"))
        config = copy.deepcopy(CONFIG)
        config["exports"]["tensorrt"]["enabled"] = True
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(sys.modules, {"torch": torch, "ultralytics": types.SimpleNamespace(YOLO=FakeYOLO)}), patch.object(export, "verify_onnx", return_value={"comparison": "passed"}), patch("yolo_benchmark.utils.tensorrt.preflight", return_value={"tensorrt": "test"}):
                export.export_one(config["models"][0], config["exports"], root, root)
            self.assertEqual((root / "yolo11n.onnx").read_bytes(), b"fp32")
            self.assertEqual((root / "yolo11n.engine").read_bytes(), b"engine")
            self.assertEqual(json.loads((root / "yolo11n.metadata.json").read_text())["status"], "success")


if __name__ == "__main__":
    unittest.main()
