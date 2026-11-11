"""Run and summarize the matched fresh-retraining baseline."""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.paired_retrain_run import read_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/cicids2017/fresh-retrain'))
    parser.add_argument('--reference-root', type=Path, default=Path('results/cicids2017/12h-experiment'))
    parser.add_argument('--config', type=Path, default=Path('configs/cicids2017-12h.yaml'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required for this run')
    read_reference(args.reference_root, args.config)
    if args.root.exists() and any(args.root.iterdir()) and not args.resume:
        raise FileExistsError(f'{args.root} is not empty; use --resume or a new root')
    args.root.mkdir(parents=True, exist_ok=True)
    snapshot = args.root / 'source-snapshot'
    if not args.resume:
        for folder in ('src', 'scripts'):
            target = snapshot / folder
            target.mkdir(parents=True, exist_ok=True)
            sources = list(Path(folder).glob('*.py')) if folder == 'src' else [Path('scripts/run_fresh_retrain.py'), Path('scripts/summarize_fresh_retrain.py'), Path('scripts/summarize_12h.py')]
            for source in sources:
                shutil.copy2(source, target / source.name)
        shutil.copy2(args.config, snapshot / 'experiment-config.yaml')
        with (args.root / 'environment.txt').open('w', encoding='utf-8') as out:
            subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=out, check=True)

    def verify_snapshot():
        saved = snapshot / 'experiment-config.yaml'
        if not saved.is_file() or saved.read_bytes() != args.config.read_bytes():
            raise ValueError('experiment configuration changed')
        for folder in ('src', 'scripts'):
            files = list((snapshot / folder).glob('*.py'))
            if not files:
                raise ValueError(f'missing source snapshot for {folder}')
            for saved in files:
                live = Path(folder) / saved.name
                if not live.is_file() or live.read_bytes() != saved.read_bytes():
                    raise ValueError(f'experiment source changed: {live}')

    def note(message):
        line = f'{datetime.now(timezone.utc).isoformat()} {message}'
        print(line, flush=True)
        with (args.root / 'orchestrator.log').open('a', encoding='utf-8') as out:
            out.write(line + '\n')

    verify_snapshot()
    output = args.root / 'chronological/fresh_retrain/budget-0.01/seed-42'
    status_path = output / 'run-status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else None
    if status is None or status.get('status') != 'completed':
        resume = (output / 'checkpoint.pt').is_file() or (output / 'training-checkpoint.pt').is_file()
        if output.exists() and any(output.iterdir()) and not resume:
            raise RuntimeError(f'output exists without a checkpoint; preserve and inspect {output}')
        command = [sys.executable, '-m', 'src.paired_retrain_run', '--config', str(args.config),
                   '--reference-root', str(args.reference_root), '--output-dir', str(args.root), '--device', 'cuda']
        if resume:
            command.append('--resume')
        note('Starting fresh retraining' + (' from checkpoint' if resume else ''))
        with (args.root / 'fresh_retrain.log').open('a', encoding='utf-8') as out:
            process = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=False)
        if process.returncode:
            raise RuntimeError(f'fresh retraining exited with code {process.returncode}; inspect {args.root / "fresh_retrain.log"}')
        status = json.loads(status_path.read_text())
    verify_snapshot()
    if status['status'] != 'completed' or status['result']['evaluation_chunks'] != 87:
        raise ValueError('fresh retraining did not complete all 87 chunks')
    for name in ('metrics.jsonl', 'label_usage.jsonl', 'updates.jsonl', 'bootstrap-memory.csv', 'bootstrap-model.pt'):
        if not (output / name).is_file():
            raise ValueError(f'missing {name}')
    for name in ('predictions', 'selected'):
        if len(list((output / name).glob('*.csv'))) != 87:
            raise ValueError(f'wrong number of {name} files')
    note('Run completed; validating paired selections and calculating metrics')
    with (args.root / 'summary.log').open('a', encoding='utf-8') as out:
        result = subprocess.run([sys.executable, '-m', 'scripts.summarize_fresh_retrain', '--root', str(args.root),
            '--reference-root', str(args.reference_root), '--config', str(args.config)],
            stdout=out, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f'summary failed; inspect {args.root / "summary.log"}')
    note('Paired fresh-retraining experiment and summary completed')


if __name__ == '__main__':
    main()
