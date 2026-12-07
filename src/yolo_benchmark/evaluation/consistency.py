"""Compare equivalent decoded predictions, never postprocessed detections."""
import math

import numpy as np
import torch


def compare_outputs(reference, candidate, *, rtol=1e-3, atol=1e-4):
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
    return {"passed": bool(within.all()), "shape": list(a.shape), "mae": float(error.mean()),
            "max_absolute_error": float(error.max()), "mismatched_elements": int((~within).sum()),
            "rtol": rtol, "atol": atol}


def check_consistency(reference_backend, candidate_backend, input_tensor, **tolerances):
    """Backends must already be loaded; use exactly the same preprocessed input."""
    reference = reference_backend.infer(input_tensor)
    reference_backend.synchronize()
    candidate = candidate_backend.infer(input_tensor)
    candidate_backend.synchronize()
    return compare_outputs(reference, candidate, **tolerances)
