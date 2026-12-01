import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("validate_colab", ROOT / "scripts/validate_colab.py")
validation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validation)


class ValidationTests(unittest.TestCase):
    def test_backup_roundtrip_and_unique_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = {"status": "success", "gpu_result": 1240.0}
            first = validation.save_report(report, root / "local", root / "drive")
            second = validation.save_report(report, root / "local", root / "drive")
            self.assertNotEqual(first, second)
            self.assertEqual(json.loads(first.read_text()), report)
            self.assertEqual(first.read_bytes(), (root / "local" / first.parent.name / first.name).read_bytes())

    def test_corrupted_backup_is_rejected(self):
        def corrupt(source, destination):
            destination.mkdir(parents=True)
            (destination / "validation.json").write_text("corrupted")
        with tempfile.TemporaryDirectory() as directory, patch.object(validation.shutil, "copytree", side_effect=corrupt):
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "Backup verification failed"):
                validation.save_report({"status": "success"}, root / "local", root / "drive")

    @unittest.skipUnless(importlib.util.find_spec("IPython"), "IPython required for notebook syntax")
    def test_notebook_code_compiles(self):
        from IPython.core.inputtransformer2 import TransformerManager
        transformer = TransformerManager()
        notebook = json.loads((ROOT / "notebooks/colab_benchmark.ipynb").read_text())
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                compile(transformer.transform_cell("".join(cell["source"])), f"cell-{index}", "exec")


if __name__ == "__main__":
    unittest.main()
