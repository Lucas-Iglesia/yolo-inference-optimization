import unittest
import numpy as np
from yolo_benchmark.evaluation.consistency import compare_outputs


class DiagnosticTests(unittest.TestCase):
    def test_separates_coordinates_and_scores_without_changing_acceptance(self):
        reference = np.ones((1, 84, 2), dtype=np.float32)
        reference[:, :4] = 100
        candidate = reference.copy()
        candidate[0, 0, 0] += 2
        candidate[0, 4, 1] += 0.1
        report = compare_outputs(reference, candidate, rtol=0.01, atol=0.01, detection_layout=True)
        plain = compare_outputs(reference, candidate, rtol=0.01, atol=0.01)
        self.assertFalse(report['passed'])
        self.assertEqual(report['passed'], plain['passed'])
        self.assertEqual(report['mismatched_elements'], 2)
        boxes = report['groups']['boxes_xywh_pixels']
        scores = report['groups']['class_scores']
        self.assertEqual(boxes['mismatched_elements'], 1)
        self.assertEqual(scores['mismatched_elements'], 1)
        self.assertEqual(scores['worst_threshold_excess']['index'], [0, 4, 1])
        self.assertAlmostEqual(boxes['worst_threshold_excess']['allowed_error'], 1.01)

    def test_large_absolute_error_can_pass_relative_tolerance(self):
        reference = np.ones((1, 84, 1), dtype=np.float32)
        reference[:, :4] = 640
        candidate = reference.copy()
        candidate[0, 0, 0] += 3
        report = compare_outputs(reference, candidate, rtol=0.01, atol=0.01, detection_layout=True)
        self.assertTrue(report['passed'])
        self.assertEqual(report['groups']['boxes_xywh_pixels']['mismatched_elements'], 0)
