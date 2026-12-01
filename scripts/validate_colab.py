"""Run a small CUDA operation locally, then save and reread its report on Drive."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[1]


def save_report(report, local_root, drive_root):
    """Copy only the completed report; never perform GPU work on Drive."""
    run_id = "phase2_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    local_dir = local_root / run_id
    local_dir.mkdir(parents=True)
    source = local_dir / "validation.json"
    source.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    destination = drive_root / run_id
    shutil.copytree(local_dir, destination)
    saved = destination / source.name
    if saved.read_bytes() != source.read_bytes():
        raise RuntimeError(f"Backup verification failed: {saved}")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-results", type=Path, required=True)
    parser.add_argument("--local-results", type=Path, default=ROOT / "experiments")
    args = parser.parse_args()
    # Do not silently create a fake Drive folder when mounting was skipped.
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("Mount Google Drive in the notebook before validation")
    import torch
    import yolo_benchmark

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: select a GPU runtime in Colab")
    values = torch.arange(16, device="cuda", dtype=torch.float32)
    result = (values * values).sum().item()
    if result != 1240.0:
        raise RuntimeError(f"Unexpected GPU result: {result}")
    report = {
        "status": "success",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_result": result,
        "package_path": yolo_benchmark.__file__,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }
    saved = save_report(report, args.local_results, args.drive_results)
    print(f"PHASE 2 VALIDÉE — GPU utilisé et sauvegarde relue : {saved}")


if __name__ == "__main__":
    main()
