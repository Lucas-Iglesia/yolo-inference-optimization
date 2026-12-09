"""Evaluate project backends on labelled real images with identical preprocessing/NMS."""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import shutil
import uuid

import torch
from ultralytics.data.utils import check_det_dataset

from yolo_benchmark.backends import PyTorchBackend, ONNXBackend, TensorRTBackend
from yolo_benchmark.evaluation.accuracy import (image_paths, load_sample, postprocess,
    summarize_accuracy, compare_detections, sample_identity)
from yolo_benchmark.utils.hardware import collect_hardware, file_identity

ROOT = Path(__file__).resolve().parents[1]


def assess(reference, candidate, purpose, max_drop):
    drops = {key: reference[key] - candidate[key] for key in ('map50', 'map50_95')}
    return {"drop": drops, "drop_percentage_points": {k: v * 100 for k, v in drops.items()},
            "status": "not_assessed_smoke_test" if purpose == 'smoke' else
            ("passed" if all(v <= max_drop for v in drops.values()) else "failed"),
            "max_absolute_map_drop": max_drop}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, help='YOLO detection dataset YAML, e.g. coco8.yaml')
    parser.add_argument('--download', action='store_true', help='Allow Ultralytics dataset download instructions')
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--weights', type=Path, default=ROOT / 'models/yolo11n.pt')
    parser.add_argument('--onnx', type=Path, default=ROOT / 'models/yolo11n.onnx')
    parser.add_argument('--engine', type=Path, default=ROOT / 'models/yolo11n.engine')
    parser.add_argument('--candidates', nargs='+', choices=['pytorch_fp32', 'pytorch_fp16', 'onnx_fp32', 'tensorrt_fp16'], default=['pytorch_fp16'])
    parser.add_argument('--image-size', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.001, help='Low confidence cutoff for AP integration')
    parser.add_argument('--iou', type=float, default=0.7, help='NMS IoU threshold')
    parser.add_argument('--max-det', type=int, default=300)
    parser.add_argument('--inspection-conf', type=float, default=0.25)
    parser.add_argument('--match-iou', type=float, default=0.5)
    parser.add_argument('--purpose', choices=['smoke', 'evaluation'], default='smoke')
    parser.add_argument('--max-map-drop', type=float, help='Absolute 0..1 mAP loss allowed for BOTH metrics; 0.01 means 1 percentage point')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/accuracy')
    parser.add_argument('--backup-dir', type=Path)
    args = parser.parse_args()
    if args.image_size <= 0 or args.image_size % 32 or args.max_det <= 0:
        parser.error('image-size must be a positive multiple of 32; max-det must be positive')
    if not all(0 <= v <= 1 for v in (args.conf, args.iou, args.inspection_conf, args.match_iou)) or args.inspection_conf < args.conf:
        parser.error('Thresholds must be in [0,1], with inspection-conf >= conf')
    if args.purpose == 'evaluation' and (args.max_map_drop is None or not 0 <= args.max_map_drop <= 1):
        parser.error('Evaluation requires an explicit --max-map-drop in [0,1], selected before examining results')
    if args.purpose == 'smoke' and args.max_map_drop is not None:
        parser.error('Smoke tests cannot be used to approve an accuracy threshold')
    if len(set(args.candidates)) != len(args.candidates):
        parser.error('Duplicate candidates')
    run = args.output_dir / (datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'purpose': args.purpose, 'arguments': {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
              'protocol': {'batch': 1, 'preprocessing': 'square letterbox, pad 114, RGB float32 /255; cast by backend',
                           'postprocessing': 'identical FP32 CPU class-aware multi-label NMS',
                           'metric': 'Ultralytics AP integration over YOLO text boxes, IoU 0.50:0.95; not official COCO crowd/area evaluation',
                           'matching': 'class-aware descending-IoU greedy one-to-one',
                           'scope': 'accuracy only; no latency conclusions',
                           'ap_iou_thresholds': [round(0.5 + 0.05*i, 2) for i in range(10)],
                           'nms_max_candidates': 30000, 'subset': 'entire selected split, sorted by path',
                           'limitation': 'Accuracy assessment is specific to this dataset; training overlap and representativeness must be checked'}, 'results': {}}
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        report['environment'] = collect_hardware(args.device, ROOT)
        dataset = check_det_dataset(args.data, autodownload=args.download, split=args.split)
        if not dataset.get(args.split):
            raise ValueError(f'Dataset has no {args.split} split')
        paths = image_paths(dataset[args.split])
        names = {int(k): v for k,v in dataset['names'].items()}
        report['dataset'] = {'yaml': str(dataset.get('yaml_file', args.data)), 'split': args.split,
                             'names': names, 'images': len(paths), 'manifest': []}
        report['weights'] = file_identity(args.weights)
        baseline, baseline_predictions = None, None
        for name in ['reference_fp32'] + args.candidates:
            if name in ('reference_fp32', 'pytorch_fp32', 'pytorch_fp16'):
                backend = PyTorchBackend(args.weights, args.device, 'fp16' if name.endswith('fp16') else 'fp32')
            elif name == 'onnx_fp32':
                backend = ONNXBackend(args.onnx, args.device, io_binding=torch.device(args.device).type == 'cuda')
            else:
                backend = TensorRTBackend(args.engine, args.device)
            records, predictions, inspections = [], [], []
            try:
                backend.load()
                if name == 'reference_fp32' and backend.model.names != names:
                    raise ValueError('Dataset class IDs/names do not match model classes; provide an explicitly matching label schema')
                if name == 'tensorrt_fp16' and backend.provenance['weights_sha256'] != report['weights']['sha256']:
                    raise ValueError('TensorRT engine was built from different weights')
                for index, path in enumerate(paths):
                    inputs, gt, geometry, label_path = load_sample(path, args.image_size, len(names))
                    identity = sample_identity(path, label_path)
                    if name == 'reference_fp32':
                        report['dataset']['manifest'].append(identity)
                    elif identity != report['dataset']['manifest'][index]:
                        raise ValueError('Dataset changed during evaluation')
                    raw = backend.infer(inputs)
                    backend.synchronize()
                    pred = postprocess(raw, geometry, len(names), args.conf, args.iou, args.max_det)
                    del raw
                    records.append((gt, pred))
                    predictions.append({'image': str(path), 'boxes_xyxy_score_class': pred.tolist(), 'ground_truth_class_xyxy': gt.tolist()})
                    if baseline_predictions is not None:
                        inspections.append({'image': str(path), **compare_detections(baseline_predictions[index], pred, args.inspection_conf, args.match_iou)})
                metrics = summarize_accuracy(records, names)
                report['results'][name] = {'metrics': metrics, 'artifact': file_identity(backend.model_path)}
                if name == 'reference_fp32':
                    baseline = metrics
                    baseline_predictions = [pred for _,pred in records]
                else:
                    report['results'][name]['comparison'] = assess(baseline, metrics, args.purpose, args.max_map_drop)
                    report['results'][name]['inspection'] = inspections
                (run / f'{name}_predictions.json').write_text(json.dumps(predictions, allow_nan=False) + '\n')
                print(f"{name}: mAP50={metrics['map50']:.6f}, mAP50-95={metrics['map50_95']:.6f}, images={metrics['images']}", flush=True)
            finally:
                del backend
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        report['status'] = 'completed'
        report['assessment'] = ('not_assessed_smoke_test' if args.purpose == 'smoke' else
                                ('passed' if all(r.get('comparison', {}).get('status', 'passed') == 'passed' for r in report['results'].values()) else 'failed'))
    except Exception as exc:
        report['status'] = 'error'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous
        (run / 'accuracy.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(f'Report: {run / "accuracy.json"}', flush=True)
        if args.backup_dir:
            destination = args.backup_dir / run.name
            shutil.copytree(run, destination)
            for source in run.iterdir():
                if source.read_bytes() != (destination / source.name).read_bytes():
                    raise RuntimeError(f'Backup verification failed: {source.name}')
            print(f'Backup verified: {destination}', flush=True)
    if report['assessment'] == 'failed':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
