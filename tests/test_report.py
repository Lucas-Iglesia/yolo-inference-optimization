import copy

import pytest

from yolo_benchmark.evaluation.report import join_experiment


def fixtures():
    environment = dict(cuda_runtime='12', cudnn_version=1, matmul_allow_tf32=False,
                       cudnn_allow_tf32=False, gpu={'name': 'test'}, packages={'torch': 'test'})
    metadata = dict(backend='onnx_cuda_fp32', precision_policy='fp32', batch_size=1,
                    config={'image_size': 640}, environment=environment,
                    model_artifact={'sha256': 'onnx'}, reference_artifact={'sha256': 'weights'})
    report = dict(status='completed', purpose='evaluation', environment=copy.deepcopy(environment),
                  weights={'sha256': 'weights'}, protocol={'batch': 1}, arguments={'image_size': 640},
                  dataset={'images': 2, 'manifest': [{}, {}]}, results={
                      'onnx_fp32': {'artifact': {'sha256': 'onnx'},
                                    'metrics': {'images': 2, 'map50': .5, 'map50_95': .3},
                                    'comparison': {'status': 'passed'}}})
    metrics = dict(aggregate=dict(mean_ms=2, p50_ms=2, p95_ms=3, throughput_images_per_second=500),
                   memory={'repetitions': [{'available': False}]})
    return metadata, metrics, report


def test_join_onnx_alias_and_unavailable_memory():
    row = join_experiment(*fixtures())
    assert row['map50_95'] == .3
    assert row['throughput_images_per_second'] == 500
    assert row['torch_peak_allocated_mib'] is None


@pytest.mark.parametrize('change', ['artifact', 'smoke', 'environment', 'size', 'count'])
def test_reject_incompatible_evidence(change):
    metadata, metrics, report = fixtures()
    if change == 'artifact':
        metadata['model_artifact']['sha256'] = 'other'
    elif change == 'smoke':
        report['purpose'] = 'smoke'
    elif change == 'environment':
        report['environment']['cuda_runtime'] = 'other'
    elif change == 'size':
        metadata['config']['image_size'] = 320
    else:
        report['dataset']['images'] = 3
    with pytest.raises(ValueError):
        join_experiment(metadata, metrics, report)


def test_memory_snapshot_is_separate_from_allocator_peak():
    metadata, metrics, report = fixtures()
    metrics['memory']['repetitions'] = [dict(available=True,
        torch_peak_allocated_bytes=2**20, device_used_bytes_after_measurement=8 * 2**20)]
    row = join_experiment(metadata, metrics, report)
    assert row['torch_peak_allocated_mib'] == 1
    assert row['device_used_snapshot_max_mib'] == 8
