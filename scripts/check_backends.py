"""Validate the two backends on identical deterministic inputs, before benchmarking."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from yolo_benchmark.backends import ONNXBackend, PyTorchBackend, TensorRTBackend
from yolo_benchmark.evaluation.consistency import check_consistency

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "models/yolo11n.pt")
    parser.add_argument("--candidate", choices=["onnx", "pytorch", "tensorrt"], default="onnx")
    parser.add_argument("--engine", type=Path, default=ROOT / "models/yolo11n.engine")
    parser.add_argument("--reference-precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--onnx", type=Path, default=ROOT / "models/yolo11n.onnx")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--io-binding", action="store_true")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--rtol", type=float, default=None)
    parser.add_argument("--atol", type=float, default=None)
    parser.add_argument("--report", type=Path, default=ROOT / "outputs/backend_consistency.json")
    args = parser.parse_args()
    if args.image_size <= 0 or args.image_size % 32 or args.batch_size <= 0:
        parser.error("image-size must be a positive multiple of 32; batch-size must be positive")
    if args.precision == "fp16" and (args.rtol is None or args.atol is None):
        parser.error("FP16 requires explicit --rtol and --atol; thresholds must be reviewed")
    args.rtol = 1e-3 if args.rtol is None else args.rtol
    args.atol = 1e-4 if args.atol is None else args.atol
    report = {"candidate": args.candidate, "reference_precision": args.reference_precision, "engine": str(args.engine),"status": "running", "device": args.device, "precision": args.precision,
              "io_binding": args.io_binding, "weights": str(args.weights), "onnx": str(args.onnx), "seed": 0, "samples": []}
    # Match the FP32 policy used by the benchmark runner.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report["tf32_enabled"] = False
    try:
        reference = PyTorchBackend(args.weights, args.device, args.reference_precision).load()
        if args.candidate == "onnx":
            candidate = ONNXBackend(args.onnx, args.device, args.precision, io_binding=args.io_binding).load()
            report["providers"] = candidate.session.get_providers()
        elif args.candidate == "pytorch":
            candidate = PyTorchBackend(args.weights, args.device, args.precision).load()
        else:
            candidate = TensorRTBackend(args.engine, args.device, args.precision).load()
            from yolo_benchmark.utils.hardware import file_identity
            if candidate.provenance["weights_sha256"] != file_identity(args.weights)["sha256"]:
                raise ValueError("TensorRT engine was built from different PyTorch weights")
            report["tensorrt"] = candidate.runtime_info
            report["engine_provenance"] = candidate.provenance
        report["reference_dtype"] = str(reference.dtype)
        report["candidate_input_dtype"] = str(candidate.dtype)
        shape = (args.batch_size, 3, args.image_size, args.image_size)
        rng = np.random.default_rng(0)
        for name, inputs in (("zeros", np.zeros(shape, np.float32)), ("ones", np.ones(shape, np.float32)), ("random", rng.random(shape, dtype=np.float32))):
            result = check_consistency(reference, candidate, inputs, rtol=args.rtol, atol=args.atol)
            report["samples"].append({"input": name, **result})
            print(f"{name}: passed={result['passed']}, MAE={result['mae']:.6g}, max={result['max_absolute_error']:.6g}", flush=True)
            for group_name, group in result["groups"].items():
                print(f"  {group_name}: mismatches={group['mismatched_elements']} "
                      f"({group['mismatch_fraction']:.3%}), MAE={group['mae']:.6g}, "
                      f"max={group['max_absolute_error']:.6g}", flush=True)
        if not all(sample["passed"] for sample in report["samples"]):
            raise RuntimeError("Backend outputs differ beyond the configured tolerances")
        report["status"] = "success"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Report: {args.report}", flush=True)


if __name__ == "__main__":
    main()
