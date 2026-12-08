"""Export YOLO detection models; run from any directory with Python 3.10+."""

import argparse
import hashlib
import json
import platform
import shutil
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def validate_config(config):
    """Reject invalid settings before downloading weights or starting an export."""
    if not isinstance(config, dict) or not config.get("models"):
        raise ValueError("Configuration must contain a non-empty models list")
    if not isinstance(config["models"], list):
        raise ValueError("models must be a list")
    names = set()
    for model in config["models"]:
        name = model["name"]
        if not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("Model name must be a filename stem")
        if name in names:
            raise ValueError(f"Duplicate model name: {name}")
        names.add(name)
        if not isinstance(model["weights"], str) or not model["weights"].endswith(".pt"):
            raise ValueError("weights must point to a .pt checkpoint")
        for key in ("image_size", "batch_size"):
            if type(model[key]) is not int or model[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if model["image_size"] % 32:
            raise ValueError("image_size must be a multiple of 32")
    exports = config["exports"]
    for backend in ("onnx", "tensorrt"):
        if type(exports[backend]["enabled"]) is not bool:
            raise ValueError(f"{backend}.enabled must be a boolean")
    for key in ("dynamic", "simplify"):
        if type(exports["onnx"][key]) is not bool:
            raise ValueError(f"onnx.{key} must be a boolean")
    if not any(exports[key]["enabled"] for key in ("onnx", "tensorrt")):
        raise ValueError("Enable at least one export format")
    if exports["tensorrt"]["precision"] not in ("fp32", "fp16"):
        raise ValueError("TensorRT precision must be fp32 or fp16; INT8 calibration is not implemented")
    return config


def artifact(path):
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def environment():
    packages = {}
    for name in ("ultralytics", "torch", "onnx", "onnxruntime", "onnxruntime-gpu", "onnxslim", "numpy", "PyYAML", "tensorrt"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}


def verify_onnx(path, weights, spec, seed=0, rtol=1e-3, atol=1e-4):
    """Compare FP32 decoded predictions before NMS, using identical NCHW inputs."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    onnx.checker.check_model(onnx.load(str(path)), full_check=True)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    # Reload so exporter mutations cannot affect the PyTorch reference.
    reference = YOLO(str(weights)).model.cpu().float().eval()
    shape = (spec["batch_size"], 3, spec["image_size"], spec["image_size"])
    rng = np.random.default_rng(seed)
    samples = [np.zeros(shape, dtype=np.float32), np.ones(shape, dtype=np.float32), rng.random(shape, dtype=np.float32)]
    checks = []
    for label, inputs in zip(("zeros", "ones", "random"), samples):
        with torch.inference_mode():
            outputs = reference(torch.from_numpy(inputs))
        # YOLO11 detection returns (decoded predictions, feature maps).
        expected = (outputs[0] if isinstance(outputs, (tuple, list)) else outputs).numpy()
        actual_outputs = session.run(None, {session.get_inputs()[0].name: inputs})
        if len(actual_outputs) != 1:
            raise ValueError("Expected one ONNX output for a YOLO detection model without NMS")
        actual = actual_outputs[0]
        if actual.shape != expected.shape:
            raise ValueError(f"Output shape mismatch: {actual.shape} != {expected.shape}")
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError("Non-finite model outputs")
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=False, err_msg=label)
        error = np.abs(actual - expected)
        checks.append({"input": label, "output_shape": list(actual.shape), "max_absolute_error": float(error.max()), "mean_absolute_error": float(error.mean())})
    return {"checker": "passed", "comparison": "passed", "provider": "CPUExecutionProvider", "seed": seed, "rtol": rtol, "atol": atol, "samples": checks}


def export_one(spec, exports, output_dir, config_dir):
    import torch
    from ultralytics import YOLO

    metadata_path = output_dir / f"{spec['name']}.metadata.json"
    metadata = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat(), "model": spec, "exports": exports, "environment": environment(), "artifacts": {}}
    try:
        if exports["tensorrt"]["enabled"] and not torch.cuda.is_available():
            raise RuntimeError("TensorRT requires an NVIDIA GPU: select a GPU runtime in Colab")
        if exports["tensorrt"]["enabled"]:
            from yolo_benchmark.utils.tensorrt import preflight
            metadata["tensorrt_preflight"] = preflight()
        weights = output_dir / f"{spec['name']}.pt"
        source = Path(spec["weights"]).expanduser()
        # Bare official filenames download directly into models/. Custom paths
        # are resolved relative to the YAML file, never to the shell directory.
        if source.is_absolute() or source.parent != Path("."):
            source = source if source.is_absolute() else config_dir / source
            if source.resolve() != weights.resolve():
                shutil.copy2(source, weights)
        else:
            downloaded = output_dir / source.name
            YOLO(str(downloaded))
            if downloaded != weights:
                shutil.copy2(downloaded, weights)
        model = YOLO(str(weights))
        if model.task != "detect":
            raise ValueError("This phase supports detection models only")
        metadata["artifacts"]["pytorch"] = artifact(weights)
        common = {"imgsz": spec["image_size"], "batch": spec["batch_size"], "nms": False}
        if exports["onnx"]["enabled"]:
            settings = {**common, "format": "onnx", "device": "cpu", "half": False, "dynamic": exports["onnx"]["dynamic"], "simplify": exports["onnx"]["simplify"], "opset": 17}
            exported = Path(model.export(**settings)).resolve()
            metadata["onnx_arguments"] = settings
            metadata["artifacts"]["onnx"] = artifact(exported)
            metadata["validation"] = verify_onnx(exported, weights, spec)
        if exports["tensorrt"]["enabled"]:
            metadata["gpu"] = torch.cuda.get_device_name(0)
            metadata["cuda"] = torch.version.cuda
            # TensorRT creates an intermediate ONNX: isolate it so it cannot
            # replace the validated FP32 ONNX with an FP16 graph.
            with tempfile.TemporaryDirectory(prefix="trt-", dir=output_dir) as temporary:
                staged_weights = Path(temporary) / weights.name
                shutil.copy2(weights, staged_weights)
                settings = {**common, "format": "engine", "device": 0, "half": exports["tensorrt"]["precision"] == "fp16", "dynamic": False, "opset": 17}
                engine = Path(YOLO(str(staged_weights)).export(**settings))
                destination = output_dir / f"{spec['name']}.engine"
                shutil.copy2(engine, destination)
            metadata["tensorrt_arguments"] = settings
            metadata["artifacts"]["tensorrt"] = artifact(destination)
            provenance = {"precision": exports["tensorrt"]["precision"],
                          "sha256": metadata["artifacts"]["tensorrt"]["sha256"],
                          "weights_sha256": metadata["artifacts"]["pytorch"]["sha256"],
                          "runtime": metadata["tensorrt_preflight"], "arguments": settings}
            destination.with_suffix(".engine.json").write_text(json.dumps(provenance, indent=2) + "\n")
        metadata["status"] = "success"
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        metadata["environment"] = environment()
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Export {metadata['status']}: {metadata_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/models.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    import yaml

    config = validate_config(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for spec in config["models"]:
        export_one(spec, config["exports"], output_dir, args.config.resolve().parent)


if __name__ == "__main__":
    main()
