import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch
import yaml

from yolo_benchmark.evaluation.accuracy import (load_sample, postprocess, summarize_accuracy,
    compare_detections, match_detections)


class AccuracyTests(unittest.TestCase):
    def test_letterbox_and_inverse_preserve_boxes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'images').mkdir(); (root/'labels').mkdir()
            path = root/'images/test.png'
            cv2.imwrite(str(path), np.full((32, 64, 3), 255, np.uint8))
            (root/'labels/test.txt').write_text('0 0.5 0.5 0.5 0.5\n')
            inputs, gt, geometry, _ = load_sample(path, 64, 1)
            self.assertEqual(inputs.shape, (1, 3, 64, 64))
            raw = torch.tensor([[[32.], [32.], [32.], [16.], [0.9]]])
            pred = postprocess(raw, geometry, 1)
            torch.testing.assert_close(pred[:, :4], gt[:, 1:5])
            self.assertAlmostEqual(float(inputs[0, 0, 0, 0]), 114/255, places=6)
            (root/'labels/test.txt').unlink()
            with self.assertRaisesRegex(ValueError, 'Missing label'):
                load_sample(path, 64, 1)

    def test_perfect_wrong_class_duplicate_and_empty_predictions(self):
        gt = torch.tensor([[0., 0, 0, 10, 10]])
        pred = torch.tensor([[0., 0, 10, 10, .9, 0]])
        metric = summarize_accuracy([(gt, pred)], {0:'object'})
        self.assertGreater(metric['map50_95'], .99)
        self.assertEqual(match_detections(gt, pred.repeat(2, 1), .5), [(0, 0)])
        wrong = pred.clone(); wrong[:, 5] = 1
        self.assertEqual(summarize_accuracy([(gt, wrong)], {0:'object',1:'other'})['map50'], 0)
        self.assertEqual(summarize_accuracy([(gt, torch.empty(0,6))], {0:'object'})['map50'], 0)
        inspection = compare_detections(pred, torch.empty(0,6))
        self.assertEqual(inspection['unmatched_reference'], 1)
        self.assertIsNone(inspection['max_coordinate_error_pixels'])
        with self.assertRaises(ValueError):
            summarize_accuracy([(torch.empty(0,5), pred)], {0:'object'})

    def test_nms_is_class_aware(self):
        raw = torch.tensor([[[10.,10.], [10.,10.], [10.,10.], [10.,10.], [.9,.8], [.0,.85]]])
        result = postprocess(raw, (32,32,1,0,0), 2)
        self.assertEqual(len(result), 2)
        self.assertEqual(set(result[:,5].tolist()), {0,1})

    def test_smoke_never_approves_accuracy(self):
        spec = importlib.util.spec_from_file_location('validate_accuracy', Path(__file__).resolve().parents[1]/'scripts/validate_accuracy.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        reference = {'map50': .6, 'map50_95': .4}
        self.assertEqual(module.assess(reference, reference, 'smoke', None)['status'], 'not_assessed_smoke_test')
        self.assertEqual(module.assess(reference, {'map50': .5, 'map50_95': .4}, 'evaluation', .01)['status'], 'failed')

    def test_real_cpu_cli_on_local_labelled_image(self):
        from ultralytics import YOLO
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'images/val').mkdir(parents=True); (root/'labels/val').mkdir(parents=True)
            cv2.imwrite(str(root/'images/val/a.png'), np.full((48,64,3), 100,np.uint8))
            (root/'labels/val/a.txt').write_text('0 0.5 0.5 0.4 0.4\n')
            model = YOLO('yolo11n.yaml')
            weights = root/'test.pt'; model.save(weights)
            dataset = root/'data.yaml'
            dataset.write_text(yaml.safe_dump({'path':str(root), 'train':'images/val', 'val':'images/val', 'names': model.names}))
            command = [sys.executable, str(Path(__file__).resolve().parents[1]/'scripts/validate_accuracy.py'),
                '--data', str(dataset), '--device','cpu','--weights',str(weights), '--candidates','pytorch_fp32',
                '--image-size','64','--output-dir',str(root/'outputs'), '--backup-dir',str(root/'backup')]
            subprocess.run(command, check=True)
            report_path = next((root/'outputs').glob('*/accuracy.json'))
            report = json.loads(report_path.read_text())
            self.assertEqual(report['status'], 'completed')
            self.assertEqual(report['assessment'], 'not_assessed_smoke_test')
            comparison = report['results']['pytorch_fp32']['comparison']
            self.assertEqual(comparison['drop']['map50_95'], 0)
            self.assertEqual((root/'backup'/report_path.parent.name/'accuracy.json').read_bytes(), report_path.read_bytes())
