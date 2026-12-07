"""Timing protocol tests and real CPU benchmark CLI integration."""
import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from yolo_benchmark.benchmark.runner import validate_config
from yolo_benchmark.benchmark.timing import measure_inference
from yolo_benchmark.utils.results import backup_experiment, save_experiment, summarize_latencies

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {"benchmark": {"model": "yolo11n", "image_size": 64, "batch_sizes": [1],
    "warmup_iterations": 1, "measurement_iterations": 3, "repetitions": 2,
    "timing_scope": "model_only", "device": "cpu", "random_seed": 42,
    "backends": ["pytorch_fp32", "onnx_cpu_fp32"]}}


class ProtocolTests(unittest.TestCase):
    def test_exact_timing_order_and_warmup_exclusion(self):
        events = []
        class Backend:
            def infer(self, inputs):
                events.append("infer")
                return object()
            def synchronize(self):
                events.append("sync")
        clock = iter([1, 1.01, 2, 2.02, 3, 3.03, 4, 4.04])
        def now():
            events.append("clock")
            return next(clock)
        with patch("yolo_benchmark.benchmark.timing.perf_counter", side_effect=now):
            rows = measure_inference(Backend(), None, warmup_iterations=1, measurement_iterations=2,
                repetitions=2, before_measure=lambda: events.append("memory_start"),
                after_measure=lambda: events.append("memory_finish"))
        expected = ["infer", "sync", "sync", "memory_start"]
        expected += ["sync", "clock", "infer", "sync", "clock"] * 2
        expected += ["memory_finish"]
        self.assertEqual(events, expected * 2)
        self.assertEqual(len(rows), 4)
        for row, expected_ms in zip(rows, [10, 20, 30, 40]):
            self.assertAlmostEqual(row["latency_ms"], expected_ms)
        self.assertEqual([r["repetition"] for r in rows], [0, 0, 1, 1])

    def test_statistics_and_batch_throughput(self):
        rows = [{"repetition": 0, "iteration": i, "latency_ms": value} for i, value in enumerate([10., 20., 30.])]
        metrics = summarize_latencies(rows, 2)["aggregate"]
        self.assertEqual(metrics["mean_ms"], 20)
        self.assertEqual(metrics["p50_ms"], 20)
        self.assertAlmostEqual(metrics["p95_ms"], 29)
        self.assertEqual(metrics["throughput_images_per_second"], 100)
        with self.assertRaises(ValueError):
            summarize_latencies([], 1)

    def test_configuration_rejects_misleading_protocols(self):
        for key, value in (("timing_scope", "end_to_end"), ("measurement_iterations", 0),
                           ("repetitions", True), ("batch_sizes", [1, 1]),
                           ("backends", ["onnx_cuda_fp32"]), ("model", "../weights")):
            config = copy.deepcopy(CONFIG)
            config["benchmark"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(config)

    def test_save_backup_and_overwrite_refusal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"repetition": 0, "iteration": 0, "latency_ms": 1.}]
            source = save_experiment(root / "local" / "run", {"status": "success"}, {}, rows)
            destination = backup_experiment(source, root / "drive")
            self.assertEqual((source / "latencies.csv").read_bytes(), (destination / "latencies.csv").read_bytes())
            with self.assertRaises(FileExistsError):
                save_experiment(source, {}, {}, rows)
            with self.assertRaises(FileExistsError):
                backup_experiment(source, root / "drive")


class RunnerIntegrationTests(unittest.TestCase):
    def test_real_cpu_cli_outputs_and_backup(self):
        from ultralytics import YOLO
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "yolo11n.pt"
            YOLO("yolo11n.yaml").save(weights)
            YOLO(str(weights)).export(format="onnx", imgsz=64, batch=1, device="cpu", simplify=False, opset=17)
            config_path = root / "benchmark.yaml"
            config_path.write_text(yaml.safe_dump(CONFIG))
            command = [sys.executable, str(ROOT / "scripts/run_benchmark.py"), "--config", str(config_path),
                       "--models-dir", str(root), "--output-dir", str(root / "runs"),
                       "--backup-dir", str(root / "drive")]
            subprocess.run(command, check=True)
            experiments = list((root / "runs").iterdir())
            self.assertEqual(len(experiments), 2)
            hashes = []
            for experiment in experiments:
                metadata = json.loads((experiment / "metadata.json").read_text())
                metrics = json.loads((experiment / "metrics.json").read_text())
                with (experiment / "latencies.csv").open() as source:
                    rows = list(csv.DictReader(source))
                self.assertEqual(len(rows), 6)
                self.assertEqual(metrics["aggregate"]["count"], 6)
                self.assertEqual(len(metrics["repetitions"]), 2)
                self.assertEqual(metadata["status"], "success")
                self.assertTrue(metadata["consistency"]["passed"])
                self.assertEqual(metadata["input"]["device"], "cpu")
                hashes.append(metadata["input"]["sha256"])
                for name in ("metadata.json", "metrics.json", "latencies.csv"):
                    self.assertEqual((experiment / name).read_bytes(), (root / "drive" / experiment.name / name).read_bytes())
            self.assertEqual(hashes[0], hashes[1])
            # A static batch=1 export must fail rather than benchmark a different shape.
            changed = copy.deepcopy(CONFIG)
            changed["benchmark"]["batch_sizes"] = [2]
            changed["benchmark"]["backends"] = ["onnx_cpu_fp32"]
            config_path.write_text(yaml.safe_dump(changed))
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("does not match", failed.stderr)
            self.assertEqual(len(list((root / "runs").iterdir())), 2)


if __name__ == "__main__":
    unittest.main()
