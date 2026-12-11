"""Join saved benchmarks to artifact-matched accuracy evidence, without GPU access."""
import math


RESULT_KEYS = {"pytorch_fp32": "reference_fp32", "pytorch_fp16": "pytorch_fp16",
               "onnx_cuda_fp32": "onnx_fp32", "tensorrt_fp16": "tensorrt_fp16"}


def join_experiment(metadata, metrics, report):
    """Reject incompatible runs rather than joining on a display name alone."""
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    require(report['status'] == 'completed' and report['purpose'] == 'evaluation',
            'A completed evaluation (not smoke) is required')
    backend = metadata['backend']
    result = report['results'][RESULT_KEYS[backend]]
    require(metadata['model_artifact']['sha256'] == result['artifact']['sha256'],
            'Model artifact mismatch')
    require(metadata['reference_artifact']['sha256'] == report['weights']['sha256'],
            'Reference weights mismatch')
    require(metadata['batch_size'] == report['protocol']['batch'] and
            metadata['config']['image_size'] == report['arguments']['image_size'],
            'Input configuration mismatch')
    for key in ('cuda_runtime', 'cudnn_version', 'matmul_allow_tf32', 'cudnn_allow_tf32', 'gpu', 'packages'):
        require(metadata['environment'][key] == report['environment'][key],
                f'Environment mismatch: {key}')
    accuracy = result['metrics']
    require(accuracy['images'] == report['dataset']['images'] == len(report['dataset']['manifest']),
            'Dataset count mismatch')
    for key in ('map50', 'map50_95'):
        require(math.isfinite(accuracy[key]) and 0 <= accuracy[key] <= 1,
                f'Invalid {key}')
    aggregate = metrics['aggregate']
    samples = [s for s in metrics['memory']['repetitions'] if s['available']]
    def peak_mib(key):
        return max(s[key] for s in samples) / 2**20 if samples else None
    return {
        'backend': backend, 'precision': metadata['precision_policy'],
        'images': accuracy['images'], 'mean_ms': aggregate['mean_ms'],
        'p50_ms': aggregate['p50_ms'], 'p95_ms': aggregate['p95_ms'],
        'throughput_images_per_second': aggregate['throughput_images_per_second'],
        'map50': accuracy['map50'], 'map50_95': accuracy['map50_95'],
        'assessment': result.get('comparison', {}).get('status', 'reference'),
        'torch_peak_allocated_mib': peak_mib('torch_peak_allocated_bytes'),
        'device_used_snapshot_max_mib': peak_mib('device_used_bytes_after_measurement'),
    }
