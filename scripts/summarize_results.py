"""Create a Phase 7 table from explicit saved benchmark directories and an accuracy report."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from yolo_benchmark.evaluation.report import join_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments', nargs='+', type=Path, required=True)
    parser.add_argument('--accuracy-report', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='New directory; existing outputs are never overwritten')
    args = parser.parse_args()
    content = args.accuracy_report.read_bytes()
    report = json.loads(content)
    rows, evidence = [], []
    for path in args.experiments:
        metadata = json.loads((path / 'metadata.json').read_text())
        metrics = json.loads((path / 'metrics.json').read_text())
        row = {'experiment': path.name, **join_experiment(metadata, metrics, report)}
        rows.append(row)
        evidence.append({**row, 'model': metadata['config']['model'],
                         'dataset': {k: v for k, v in report['dataset'].items() if k != 'manifest'},
                         'protocol': report['protocol'], 'model_artifact': metadata['model_artifact'],
                         'accuracy_report': str(args.accuracy_report.resolve()),
                         'accuracy_report_sha256': hashlib.sha256(content).hexdigest(),
                         'benchmark_source': str(path.resolve()),
                         'memory_scope': metrics['memory']['scope']})
    if len({r['experiment'] for r in rows}) != len(rows):
        raise ValueError('Duplicate experiment names')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for row in evidence:
        destination = args.output_dir / row['experiment']
        destination.mkdir()
        (destination / 'accuracy.json').write_text(json.dumps(row, indent=2, allow_nan=False) + '\n')
    with (args.output_dir / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    columns = list(rows[0])
    lines = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * len(columns)) + ' |']
    for row in rows:
        lines.append('| ' + ' | '.join('N/A' if v is None else str(v) for v in row.values()) + ' |')
    lines.extend(['', 'mAP uses YOLO text boxes, not the official COCO crowd/area protocol.',
                  'Throughput is derived from synchronized inference latency, not end-to-end throughput.',
                  'Memory is in MiB: torch peak covers only the PyTorch allocator; device usage is the maximum of end-of-repetition snapshots across all processes, not a process peak.',
                  'Keep the source accuracy report and benchmark files with this summary.'])
    (args.output_dir / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(f'Saved {len(rows)} matched experiments to {args.output_dir}')


if __name__ == '__main__':
    main()
