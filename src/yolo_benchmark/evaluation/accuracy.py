"""Labelled YOLO detection evaluation using project backends and shared FP32 CPU NMS.

This evaluates YOLO text boxes, not the full COCO crowd/area/maxDet protocol.
"""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms, box_iou
from ultralytics.data.utils import img2label_paths
from ultralytics.utils.metrics import ap_per_class


def image_paths(split):
    paths = []
    for value in split if isinstance(split, list) else [split]:
        path = Path(value)
        if path.is_dir():
            paths.extend(p.resolve() for p in path.rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'})
        elif path.suffix == '.txt' and path.is_file():
            for line in path.read_text().splitlines():
                if line.strip():
                    p = Path(line.strip())
                    paths.append((p if p.is_absolute() else path.parent / p).resolve())
        else:
            raise ValueError(f"Expected an image directory or list file: {path}")
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Dataset split is empty or contains duplicate images")
    return sorted(paths)


def load_sample(path, image_size, class_count):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    height, width = image.shape[:2]
    label_path = Path(img2label_paths([str(path)])[0])
    if not label_path.is_file():
        raise ValueError(f"Missing label file: {label_path}. Use an empty .txt for a confirmed background image")
    rows = [line.split() for line in label_path.read_text().splitlines() if line.strip()]
    if any(len(row) != 5 for row in rows):
        raise ValueError(f"Expected detection labels 'class x y w h': {label_path}")
    labels = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
    if labels.size:
        if not np.isfinite(labels).all() or (labels[:, 0] != np.floor(labels[:, 0])).any() or (labels[:, 0] < 0).any() or (labels[:, 0] >= class_count).any():
            raise ValueError(f"Invalid label classes: {label_path}")
        if (labels[:, 1:] < 0).any() or (labels[:, 1:] > 1).any() or (labels[:, 3:] <= 0).any():
            raise ValueError(f"Invalid normalized boxes: {label_path}")
    gt = torch.from_numpy(labels.copy())
    if len(gt):
        center, size = gt[:, 1:3].clone(), gt[:, 3:5].clone()
        gt[:, 1:3] = (center - size / 2) * torch.tensor([width, height])
        gt[:, 3:5] = (center + size / 2) * torch.tensor([width, height])
        gt[:, [1, 3]] = gt[:, [1, 3]].clamp(0, width)
        gt[:, [2, 4]] = gt[:, [2, 4]].clamp(0, height)
    gain = min(image_size / height, image_size / width)
    resized_width, resized_height = round(width * gain), round(height * gain)
    image = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    left = (image_size - resized_width) // 2
    top = (image_size - resized_height) // 2
    image = cv2.copyMakeBorder(image, top, image_size - resized_height - top,
                              left, image_size - resized_width - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))).float().unsqueeze(0) / 255
    return tensor, gt, (height, width, gain, left, top), label_path


def postprocess(raw, geometry, class_count, conf=0.001, iou=0.7, max_det=300):
    raw = raw.detach().float().cpu()
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != 4 + class_count or not torch.isfinite(raw).all():
        raise ValueError("Expected finite decoded predictions [1, 4 + classes, candidates], without NMS")
    pred = raw[0].T
    rows, classes = torch.where(pred[:, 4:] > conf)  # multi-label, identical across backends
    if rows.numel() == 0:
        return torch.empty((0, 6), dtype=torch.float32)
    scores = pred[rows, 4 + classes]
    order = scores.argsort(descending=True, stable=True)[:30000]
    rows, classes, scores = rows[order], classes[order], scores[order]
    boxes = torch.cat((pred[rows, :2] - pred[rows, 2:4] / 2,
                       pred[rows, :2] + pred[rows, 2:4] / 2), 1)
    keep = batched_nms(boxes, scores, classes, iou)[:max_det]
    boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
    height, width, gain, left, top = geometry
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / gain).clamp(0, width)
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / gain).clamp(0, height)
    return torch.cat((boxes, scores[:, None], classes[:, None].float()), 1)


def match_detections(gt, predictions, threshold):
    """Class-aware descending-IoU greedy one-to-one matches (gt index, pred index)."""
    if not len(gt) or not len(predictions):
        return []
    ious = box_iou(gt[:, 1:5], predictions[:, :4]).numpy()
    eligible = (gt[:, 0, None].numpy() == predictions[:, 5].numpy()[None, :]) & (ious >= threshold)
    pairs = np.argwhere(eligible)
    pairs = sorted(pairs.tolist(), key=lambda ij: (-float(ious[tuple(ij)]), ij[0], ij[1]))
    used_gt, used_pred, matches = set(), set(), []
    for g, p in pairs:
        if g not in used_gt and p not in used_pred:
            used_gt.add(g)
            used_pred.add(p)
            matches.append((g, p))
    return matches


def summarize_accuracy(records, names):
    if sum(len(gt) for gt, _ in records) == 0:
        raise ValueError("Validation split contains no labelled objects; mAP is undefined")
    correct, confidence, predicted, target = [], [], [], []
    for gt, pred in records:
        tp = np.zeros((len(pred), 10), dtype=bool)
        for column, threshold in enumerate(np.linspace(0.5, 0.95, 10)):
            for _, p in match_detections(gt, pred, threshold):
                tp[p, column] = True
        correct.append(tp)
        confidence.append(pred[:, 4].numpy())
        predicted.append(pred[:, 5].numpy())
        target.append(gt[:, 0].numpy())
    result = ap_per_class(np.concatenate(correct), np.concatenate(confidence), np.concatenate(predicted),
                          np.concatenate(target), names=names, plot=False)
    ap, classes = result[5], result[6]
    return {"map50": float(ap[:, 0].mean()), "map50_95": float(ap.mean()),
            "images": len(records), "labelled_objects": sum(len(g) for g, _ in records),
            "detections": sum(len(p) for _, p in records),
            "per_class": [{"class_id": int(c), "name": names[int(c)], "map50": float(ap[i, 0]),
                           "map50_95": float(ap[i].mean())} for i, c in enumerate(classes)]}


def compare_detections(reference, candidate, conf=0.25, iou=0.5):
    reference_indices = torch.where(reference[:, 4] >= conf)[0]
    candidate_indices = torch.where(candidate[:, 4] >= conf)[0]
    reference, candidate = reference[reference_indices], candidate[candidate_indices]
    gt = torch.cat((reference[:, 5:6], reference[:, :4]), 1)
    pairs = match_detections(gt, candidate, iou)
    errors = [torch.abs(reference[g, :4] - candidate[p, :4]).tolist() for g, p in pairs]
    scores = [float(abs(reference[g, 4] - candidate[p, 4])) for g, p in pairs]
    return {"reference_count": len(reference), "candidate_count": len(candidate), "matched": len(pairs),
            "unmatched_reference": len(reference) - len(pairs), "unmatched_candidate": len(candidate) - len(pairs),
            "mean_coordinate_error_pixels": float(np.mean(errors)) if errors else None,
            "max_coordinate_error_pixels": float(np.max(errors)) if errors else None,
            "mean_confidence_error": float(np.mean(scores)) if scores else None,
            "pairs": [{"reference_index": int(reference_indices[g]), "candidate_index": int(candidate_indices[p])} for g, p in pairs]}


def sample_identity(path, label_path):
    return {"image": str(path), "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "label": str(label_path), "label_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest()}
