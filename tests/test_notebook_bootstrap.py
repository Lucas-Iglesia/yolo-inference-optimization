"""Regression: editable package becomes importable in an existing kernel."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class BootstrapTests(unittest.TestCase):
    def test_activates_new_editable_pth_in_running_process(self):
        notebook = json.loads((ROOT / 'notebooks/colab_benchmark.ipynb').read_text())
        source = ''.join(next(c for c in notebook['cells'] if c['id'] == 'phase2-02')['source'])
        activation = source.split('# Activate newly installed editable .pth files')[1].split('!{PYTHON} -c')[0]
        activation = '# Activate newly installed editable .pth files' + activation
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / 'src/yolo_benchmark'
            package.mkdir(parents=True)
            (package / '__init__.py').write_text('')
            target_site = root / 'new_site'
            target_site.mkdir()
            # This .pth appears after process startup, as with pip install -e.
            (target_site / 'editable.pth').write_text(str(root / 'src') + '\n')
            program = f'''from pathlib import Path
import sys, site, importlib, importlib.util
REPO_DIR = Path({str(root)!r})
assert importlib.util.find_spec('yolo_benchmark') is None
site.getsitepackages = lambda: [{str(target_site)!r}]
site.getusersitepackages = lambda: {str(target_site)!r}
{activation}
{activation}
'''
            # -S models a process that has not processed the new site directory.
            subprocess.run([sys.executable, '-I', '-S', '-c', program], check=True)
