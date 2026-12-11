"""Load, validate, measure and persist one experiment per backend/batch pair."""
from datetime import datetime, timezone
import gc
import hashlib
from pathlib import Path
import uuid
import math

import numpy as np
import torch
import yaml

from yolo_benchmark.backends import ONNXBackend, PyTorchBackend, TensorRTBackend
from yolo_benchmark.evaluation.consistency import check_consistency
from yolo_benchmark.evaluation.accuracy_gate import AccuracyGate, validation_decision
from yolo_benchmark.utils.hardware import collect_hardware, file_identity
from yolo_benchmark.utils.results import backup_experiment, save_experiment, summarize_latencies
from .memory import MemoryTracker
from .timing import measure_inference

ROOT = Path(__file__).resolve().parents[3]
BACKENDS = {"pytorch_fp32", "onnx_cuda_fp32", "onnx_cpu_fp32", "pytorch_fp16", "tensorrt_fp16"}


def validate_config(config):
    if not isinstance(config, dict) or not isinstance(config.get("benchmark"), dict):
        raise ValueError("Expected a benchmark mapping")
    settings = dict(config["benchmark"])
    expected = {"model", "image_size", "batch_sizes", "warmup_iterations", "measurement_iterations",
                "repetitions", "timing_scope", "device", "random_seed", "backends"}
    optional = {"fp16_rtol", "fp16_atol"}
    if set(settings) - optional != expected:
        raise ValueError(f"Configuration keys differ: {sorted(set(settings) ^ expected)}")
    model = settings["model"]
    if not isinstance(model, str) or not model or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in model):
        raise ValueError("model must be a simple model name")
    for key in ("image_size", "warmup_iterations", "measurement_iterations", "repetitions", "random_seed"):
        minimum = 0 if key in {"warmup_iterations", "random_seed"} else 1
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if settings["image_size"] % 32:
        raise ValueError("image_size must be a multiple of 32")
    if settings["random_seed"] >= 2**32:
        raise ValueError("random_seed must be smaller than 2**32")
    batches = settings["batch_sizes"]
    if not isinstance(batches, list) or not batches or any(type(b) is not int or b <= 0 for b in batches) or len(set(batches)) != len(batches):
        raise ValueError("batch_sizes must contain unique positive integers")
    names = settings["backends"]
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or n not in BACKENDS for n in names) or len(set(names)) != len(names):
        raise ValueError(f"backends must contain unique supported names: {sorted(BACKENDS)}")
    if settings["timing_scope"] != "model_only":
        raise ValueError("Only model_only timing is implemented")
    device = torch.device(settings["device"])
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda[:index]")
    if device.type == "cpu" and "onnx_cuda_fp32" in names:
        raise ValueError("Use onnx_cpu_fp32 with device cpu")
    if device.type == "cuda" and "onnx_cpu_fp32" in names:
        raise ValueError("Use onnx_cuda_fp32 with device cuda")
    if any(n in names for n in ("pytorch_fp16", "tensorrt_fp16")):
        if device.type != "cuda":
            raise ValueError("FP16 configurations require CUDA")
        for key in optional:
            value = settings.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Specify an explicit finite nonnegative {key} for FP16 validation")
    if "tensorrt_fp16" in names and batches != [1]:
        raise ValueError("TensorRT currently requires batch_sizes: [1]")
    return settings


class BenchmarkRunner:
    def __init__(self, config, output_dir="experiments", *, models_dir=None, backup_dir=None, accuracy_report=None):
        """config is a YAML path or a mapping. Relative CLI paths use the cwd."""
        if isinstance(config, (str, Path)):
            config = yaml.safe_load(Path(config).read_text())
        self.settings = validate_config(config)
        self.output_dir = Path(output_dir).resolve()
        self.models_dir = Path(models_dir).resolve() if models_dir else ROOT / "models"
        self.backup_dir = Path(backup_dir).resolve() if backup_dir else None
        self.accuracy_gate = AccuracyGate(accuracy_report) if accuracy_report else None
        self.accuracy_evidence = {}
        self.device = torch.device(self.settings["device"])
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda:0")

    def _backend(self, name):
        model = self.settings["model"]
        if name.startswith("pytorch_"):
            return PyTorchBackend(self.models_dir / f"{model}.pt", device=self.device, precision=name.rsplit("_", 1)[1])
        if name == "tensorrt_fp16":
            return TensorRTBackend(self.models_dir / f"{model}.engine", device=self.device, precision="fp16")
        return ONNXBackend(self.models_dir / f"{model}.onnx", device=self.device,
                           io_binding=self.device.type == "cuda")

    def run(self):
        settings = self.settings
        if self.device.type == "cuda" and (not torch.cuda.is_available() or self.device.index >= torch.cuda.device_count()):
            raise RuntimeError(f"Requested CUDA device unavailable: {self.device}")
        if self.output_dir == Path("/content/drive") or Path("/content/drive") in self.output_dir.parents:
            raise ValueError("Write results on local Colab disk; use backup_dir for Drive")
        if self.backup_dir and (self.backup_dir == self.output_dir or self.output_dir in self.backup_dir.parents):
            raise ValueError("backup_dir must be separate from output_dir")
        # Disable TF32 for a comparable FP32 protocol, restoring caller settings.
        previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.manual_seed(settings["random_seed"])
            environment = collect_hardware(self.device, ROOT)
            # Reject stale evidence before running any experiment.
            self.accuracy_evidence = {}
            if self.accuracy_gate:
                weights_hash = file_identity(self.models_dir / f"{settings['model']}.pt")["sha256"]
                for name in settings["backends"]:
                    if name in {"pytorch_fp16", "tensorrt_fp16"}:
                        suffix = '.engine' if name == 'tensorrt_fp16' else '.pt'
                        artifact_hash = file_identity(self.models_dir / f"{settings['model']}{suffix}")["sha256"]
                        for batch in settings["batch_sizes"]:
                            self.accuracy_evidence[(name, batch)] = self.accuracy_gate.validate(name,
                                weights_sha256=weights_hash, artifact_sha256=artifact_hash,
                                image_size=settings['image_size'], batch=batch, environment=environment)
            paths = []
            for batch in settings["batch_sizes"]:
                shape = (batch, 3, settings["image_size"], settings["image_size"])
                inputs = np.random.default_rng(settings["random_seed"]).random(shape, dtype=np.float32)
                for name in settings["backends"]:
                    paths.append(self._run_one(name, batch, inputs, environment))
            return paths
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous

    def _run_one(self, name, batch, inputs, environment):
        settings = self.settings
        experiment_id = (datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_") +
                         f"{settings['model']}_{name}_b{batch}_" + uuid.uuid4().hex[:8])
        print(f"Starting {experiment_id}", flush=True)
        backend = self._backend(name)
        prepared = None
        try:
            backend.load()
            # Check equivalence on this exact shape and input before any measurement.
            reference = PyTorchBackend(self.models_dir / f"{settings['model']}.pt", device=self.device)
            try:
                reference.load()
                tolerances = {"rtol": settings["fp16_rtol"], "atol": settings["fp16_atol"]} if backend.precision == "fp16" else {}
                consistency = check_consistency(reference, backend, inputs, **tolerances)
                validation = validation_decision(consistency, self.accuracy_evidence.get((name, batch)))
                if not consistency["passed"]:
                    print("Synthetic tolerance exceeded; accepting matching real-image accuracy evidence for " + name, flush=True)
            finally:
                del reference
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            if isinstance(backend, TensorRTBackend) and backend.provenance["weights_sha256"] != file_identity(self.models_dir / f"{settings['model']}.pt")["sha256"]:
                raise ValueError("TensorRT engine was built from different PyTorch weights")
            prepared = backend.prepare(inputs)
            backend.synchronize()
            memory = MemoryTracker(self.device)
            metadata = {
                "status": "success", "experiment_id": experiment_id,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "config": settings, "backend": name, "batch_size": batch, "precision_policy": backend.precision,
                "environment": environment, "model_artifact": file_identity(backend.model_path),
                "reference_artifact": file_identity(self.models_dir / f"{settings['model']}.pt"),
                "input": {"shape": list(prepared.shape), "dtype": str(prepared.dtype),
                          "device": str(prepared.device), "generator": "numpy.default_rng uniform [0,1)",
                          "sha256": hashlib.sha256(inputs.tobytes()).hexdigest()},
                "protocol": {"clock": "time.perf_counter", "scope": "model_only",
                    "input_prepared_outside_timing": True, "output_device": str(self.device),
                    "synchronize_before_and_after_each_inference": True,
                    "warmup_per_repetition": settings["warmup_iterations"],
                    "io_binding": bool(getattr(backend, "io_binding", False)),
                    "includes": "backend.infer host dispatch, validation, output allocation and final synchronization",
                    "excludes": "loading, consistency checks, input generation/transfer, warmup, statistics, file IO",
                    "order": "fixed configured backend order; sequential, not concurrent",
                    "note": "ORT may assign unsupported nodes to CPU; binding avoids input/output host transfers"},
                "consistency": consistency, "validation": validation,
            }
            if isinstance(backend, TensorRTBackend):
                metadata["tensorrt"] = {"runtime": backend.runtime_info, "provenance": backend.provenance,
                                        "input_dtype": str(backend.input_buffer.dtype),
                                        "output_dtype": str(backend.output_buffer.dtype), "reused_buffers": True}
                metadata["protocol"]["includes"] = "backend dispatch and final synchronization; TensorRT buffers reused"
            if hasattr(backend, "session"):
                metadata["onnx_providers"] = backend.session.get_providers()
                metadata["onnx_provider_options"] = backend.session.get_provider_options()
            rows = measure_inference(backend, prepared,
                warmup_iterations=settings["warmup_iterations"],
                measurement_iterations=settings["measurement_iterations"],
                repetitions=settings["repetitions"], before_measure=memory.start, after_measure=memory.finish)
            metrics = summarize_latencies(rows, batch)
            metrics["memory"] = memory.report()
            metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
            path = save_experiment(self.output_dir / experiment_id, metadata, metrics, rows)
            if validation['policy'] == 'real_image_accuracy':
                (path / 'accuracy_evidence.json').write_bytes(self.accuracy_gate.content)
            print(f"Saved {path}: mean={metrics['aggregate']['mean_ms']:.3f} ms", flush=True)
            if self.backup_dir:
                backup_experiment(path, self.backup_dir)
                print(f"Backup verified: {self.backup_dir / path.name}", flush=True)
            return path
        finally:
            del prepared, backend
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
