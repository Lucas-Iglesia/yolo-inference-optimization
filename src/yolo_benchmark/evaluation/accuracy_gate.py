"""Explicit, artifact-bound evidence for accepting FP16 numerical differences."""
import hashlib
import json
import math
from pathlib import Path


class AccuracyGate:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.content = self.path.read_bytes()
        self.sha256 = hashlib.sha256(self.content).hexdigest()
        self.report = json.loads(self.content)

    def validate(self, backend, *, weights_sha256, artifact_sha256, image_size, batch, environment):
        try:
            return self._validate(backend, weights_sha256, artifact_sha256, image_size, batch, environment)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"Incomplete or malformed accuracy evidence: {exc}") from exc

    def _validate(self, backend, weights_hash, artifact_hash, image_size, batch, environment):
        def require(condition, message):
            if not condition:
                raise ValueError(f"Accuracy evidence rejected: {message}")
        def number(value):
            return type(value) in (int, float) and math.isfinite(value)
        report = self.report
        require(backend in {'pytorch_fp16', 'tensorrt_fp16'}, 'evidence applies only to FP16 backends')
        require(report['status'] == 'completed' and report['purpose'] == 'evaluation'
                and report['assessment'] == 'passed', 'a completed, passed evaluation is required (not a smoke test)')
        args = report['arguments']
        require(args['purpose'] == 'evaluation' and backend in args['candidates'], 'candidate was not evaluated')
        require(args['image_size'] == image_size and report['protocol']['batch'] == batch,
                'image size or batch differs from the evaluated configuration')
        require(str(args['device']).startswith('cuda'), 'evidence must come from CUDA inference')
        budget = args['max_map_drop']
        require(number(budget) and 0 <= budget <= 0.01, 'budget must be no greater than the approved 0.01 absolute mAP loss')
        reference = report['results']['reference_fp32']
        result = report['results'][backend]
        require(report['weights']['sha256'] == reference['artifact']['sha256'] == weights_hash,
                'reference weights do not match current weights')
        require(result['artifact']['sha256'] == artifact_hash, 'candidate artifact changed; evaluate this exact artifact again')
        comparison = result['comparison']
        require(comparison['status'] == 'passed' and comparison['max_absolute_map_drop'] == budget,
                'candidate assessment or budget is inconsistent')
        count = report['dataset']['images']
        require(type(count) is int and count > 0 and len(report['dataset']['manifest']) == count,
                'dataset manifest is incomplete')
        require(len({item['image'] for item in report['dataset']['manifest']}) == count,
                'dataset contains duplicate image entries')
        for metrics in (reference['metrics'], result['metrics']):
            require(metrics['images'] == count and metrics['labelled_objects'] > 0, 'metric sample counts are invalid')
        require(reference['metrics']['labelled_objects'] == result['metrics']['labelled_objects'], 'label counts differ')
        drops = {}
        for key in ('map50', 'map50_95'):
            a, b = reference['metrics'][key], result['metrics'][key]
            require(number(a) and number(b) and 0 <= a <= 1 and 0 <= b <= 1, 'non-finite or invalid accuracy metric')
            drops[key] = a - b
            require(drops[key] <= budget, f'{key} exceeds the approved accuracy loss')
            recorded = comparison['drop'][key]
            require(number(recorded) and math.isclose(recorded, drops[key], rel_tol=1e-9, abs_tol=1e-12),
                    'recorded drop does not match the metrics')
        tested = report['environment']
        for key in ('cuda_runtime', 'cudnn_version', 'matmul_allow_tf32', 'cudnn_allow_tf32'):
            require(tested[key] == environment[key], f'environment changed: {key}; rerun accuracy evaluation')
        for key in ('torch', 'ultralytics', 'numpy'):
            require(tested['packages'][key] == environment['packages'][key], f'package changed: {key}; rerun accuracy evaluation')
        for key in ('name', 'compute_capability'):
            require(tested['gpu'][key] == environment['gpu'][key], f'GPU changed: {key}; rerun accuracy evaluation')
        return {'policy': 'real_image_accuracy', 'backend': backend,
                'report_source': str(self.path), 'report_sha256': self.sha256,
                'evidence_file': 'accuracy_evidence.json', 'images': count,
                'max_absolute_map_drop': budget, 'observed_drop': drops,
                'evaluation_git_commit': tested.get('git_commit'),
                'evaluation_protocol': report['protocol'],
                'note': 'Finite values and output shapes remain mandatory; synthetic tolerances are diagnostic for this FP16 run'}


def validation_decision(consistency, evidence=None):
    """Only a completed finite/shape comparison may reach this decision."""
    if evidence is not None:
        return {**evidence, 'synthetic_passed': consistency['passed']}
    if not consistency['passed']:
        raise RuntimeError(f"Consistency check failed: {consistency}. FP16 may use --accuracy-report with matching passed real-image evaluation")
    return {'policy': 'synthetic_allclose', 'synthetic_passed': True}
