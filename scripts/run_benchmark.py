"""Run synchronized inference benchmarks; save locally, optionally copy to Drive."""
import argparse
from pathlib import Path

from yolo_benchmark.benchmark.runner import BenchmarkRunner

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/benchmark.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--backup-dir", type=Path, help="Copy and verify completed results here, e.g. mounted Drive")
    parser.add_argument("--accuracy-report", type=Path, help="Passed real-image evaluation for exact FP16 artifacts; default remains strict synthetic validation")
    args = parser.parse_args()
    BenchmarkRunner(args.config, args.output_dir, models_dir=args.models_dir, backup_dir=args.backup_dir, accuracy_report=args.accuracy_report).run()


if __name__ == "__main__":
    main()
