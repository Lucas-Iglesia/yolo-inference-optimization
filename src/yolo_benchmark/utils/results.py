"""Save completed experiments without overwriting prior runs."""
import csv
import json
from pathlib import Path
import shutil

import numpy as np


def summarize_latencies(rows, batch_size):
    def summary(values):
        values = np.asarray(values, dtype=np.float64)
        if not values.size or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Latencies must be finite and positive")
        return {"count": int(values.size), "mean_ms": float(values.mean()),
                "std_ms": float(values.std()), "min_ms": float(values.min()),
                "max_ms": float(values.max()), "p50_ms": float(np.percentile(values, 50)),
                "p95_ms": float(np.percentile(values, 95)),
                "throughput_images_per_second": float(batch_size * 1000 / values.mean())}
    return {"aggregate": summary([r["latency_ms"] for r in rows]),
            "repetitions": [{"repetition": repetition, **summary([r["latency_ms"] for r in rows if r["repetition"] == repetition])}
                            for repetition in sorted({r["repetition"] for r in rows})],
            "throughput_definition": "batch_size / mean synchronized inference latency; excludes warmup and loop gaps"}


def save_experiment(output_dir, metadata, metrics, latencies):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    # Metadata is the completion marker, written last.
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    with (output_dir / "latencies.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=["repetition", "iteration", "latency_ms"])
        writer.writeheader()
        writer.writerows(latencies)
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return output_dir


def backup_experiment(source, backup_root):
    """Copy a finished experiment after timing, refusing overwrite."""
    source, backup_root = Path(source), Path(backup_root)
    backup_root.mkdir(parents=True, exist_ok=True)
    destination = backup_root / source.name
    shutil.copytree(source, destination)
    names = ["metadata.json", "metrics.json", "latencies.csv"]
    if (source / "accuracy_evidence.json").exists():
        names.append("accuracy_evidence.json")
    for name in names:
        if (source / name).read_bytes() != (destination / name).read_bytes():
            raise RuntimeError(f"Backup verification failed: {destination / name}")
    return destination
