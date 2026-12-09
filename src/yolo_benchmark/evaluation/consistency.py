"""Compare equivalent decoded predictions, never postprocessed detections."""
import math

import numpy as np
import torch


def compare_outputs(reference, candidate, *, rtol=1e-3, atol=1e-4, detection_layout=False):
    """Return error metrics and allclose result. Reject invalid or unequal shapes."""
    if not all(math.isfinite(v) and v >= 0 for v in (rtol, atol)):
        raise ValueError("Tolerances must be finite and non-negative")

    def as_array(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        array = np.asarray(value)
        if array.dtype.kind != "f" or not array.size or not np.isfinite(array).all():
            raise ValueError("Outputs must contain finite, non-empty floating-point values")
        return array.astype(np.float64)

    a, b = as_array(reference), as_array(candidate)
    if a.shape != b.shape:
        raise ValueError(f"Output shapes differ: {a.shape} != {b.shape}")
    error = np.abs(a - b)
    within = error <= atol + rtol * np.abs(a)
    result = {"passed": bool(within.all()), "shape": list(a.shape), "mae": float(error.mean()),
            "max_absolute_error": float(error.max()), "mismatched_elements": int((~within).sum()),
            "rtol": rtol, "atol": atol}
    result["mismatch_fraction"] = float((~within).mean())
    if detection_layout:
        if a.ndim != 3 or a.shape[1] <= 4:
            raise ValueError("Detection diagnostics require [batch, 4 + classes, candidates]")
        groups = {}
        for name, start, stop in (("boxes_xywh_pixels", 0, 4), ("class_scores", 4, a.shape[1])):
            group_error = error[:, start:stop, :]
            group_a, group_b = a[:, start:stop, :], b[:, start:stop, :]
            limit = atol + rtol * np.abs(group_a)
            failed = group_error > limit
            # Largest excess over its own threshold, not merely largest raw error.
            index = np.unravel_index(np.argmax(group_error - limit), group_error.shape)
            groups[name] = {
                "mae": float(group_error.mean()),
                "p95_absolute_error": float(np.percentile(group_error, 95)),
                "max_absolute_error": float(group_error.max()),
                "mismatched_elements": int(failed.sum()),
                "mismatch_fraction": float(failed.mean()),
                "worst_threshold_excess": {
                    "index": [int(index[0]), int(index[1] + start), int(index[2])],
                    "reference": float(group_a[index]), "candidate": float(group_b[index]),
                    "absolute_error": float(group_error[index]), "allowed_error": float(limit[index]),
                    "failed": bool(failed[index]),
                },
            }
        result["groups"] = groups
    return result


def check_consistency(reference_backend, candidate_backend, input_tensor, **tolerances):
    """Backends must already be loaded; use exactly the same preprocessed input."""
    reference = reference_backend.infer(input_tensor)
    reference_backend.synchronize()
    candidate = candidate_backend.infer(input_tensor)
    candidate_backend.synchronize()
    return compare_outputs(reference, candidate, detection_layout=True, **tolerances)
