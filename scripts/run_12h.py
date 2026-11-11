"""Run the three registered 12-hour-design methods sequentially."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.author_ssf import load_author_components
from src.run import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/cicids2017/12h-experiment'))
    parser.add_argument('--config', type=Path, default=Path('configs/cicids2017-12h.yaml'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required for the 12-hour experiment')
    config = load_config(args.config)
    training = config['model']['training']
    memory = config['model']['memory']
    if (training['bootstrap_epochs'], training['update_epochs'], training['batch_size'],
        memory.get('initial_sample_size'), memory.get('sampling_seed'),
        config['data']['stream']['chunk_size']) != (100, 90, 128, 35068, 42, 20000):
        raise ValueError('configuration does not match the agreed 12-hour design')
    os.environ.setdefault('MPLCONFIGDIR', str(Path('results/cicids2017/matplotlib-cache').resolve()))
    load_author_components(Path('third_party/ssf-audit'))
    if args.root.exists() and any(args.root.iterdir()) and not args.resume:
        raise FileExistsError(f'{args.root} is not empty; use --resume or a new root')
    args.root.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        snapshot = args.root / 'source-snapshot'
        for folder in ('src', 'scripts'):
            target = snapshot / folder
            target.mkdir(parents=True, exist_ok=True)
            sources = list(Path(folder).glob('*.py')) if folder == 'src' else [Path('scripts/run_12h.py'), Path('scripts/summarize_12h.py')]
            for source in sources:
                shutil.copy2(source, target / source.name)
        shutil.copy2(args.config, snapshot / 'experiment-config.yaml')
        with (args.root / 'environment.txt').open('w', encoding='utf-8') as out:
            subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=out, check=True)
    snapshot = args.root / 'source-snapshot'

    def verify_source_snapshot():
        saved_config = snapshot / 'experiment-config.yaml'
        if not saved_config.is_file() or saved_config.read_bytes() != args.config.read_bytes():
            raise RuntimeError('experiment configuration changed since the sequence started')
        for folder in ('src', 'scripts'):
            saved_files = list((snapshot / folder).glob('*.py'))
            if not saved_files:
                raise RuntimeError(f'missing saved source snapshot for {folder}')
            for saved in saved_files:
                live = Path(folder) / saved.name
                if not live.is_file() or live.read_bytes() != saved.read_bytes():
                    raise RuntimeError(f'experiment source changed since the sequence started: {live}')
    log = args.root / 'orchestrator.log'

    def note(message):
        line = f'{datetime.now(timezone.utc).isoformat()} {message}'
        print(line, flush=True)
        with log.open('a', encoding='utf-8') as out:
            out.write(line + '\n')

    paths = {method: args.root / 'chronological' / method / 'budget-0.01' / 'seed-42'
             for method in ('static', 'experience_replay', 'ssf')}
    for method, path in paths.items():
        verify_source_snapshot()
        status_path = path / 'run-status.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else None
        if status is not None and status.get('status') == 'completed':
            note(f'{method}: already completed; validating artifacts')
        else:
            resume = (path / 'checkpoint.pt').is_file() or (path / 'training-checkpoint.pt').is_file()
            if path.exists() and any(path.iterdir()) and not resume:
                raise RuntimeError(f'{method}: output exists without checkpoint; preserve and inspect {path}')
            module = 'src.author_ssf_run' if method == 'ssf' else 'src.run'
            command = [sys.executable, '-m', module, '--config', str(args.config), '--device', 'cuda',
                       '--budget', '0.01', '--seed', '42', '--output-dir', str(args.root)]
            if method != 'ssf':
                command.extend(['--mode', 'chronological', '--method', method, '--checkpoint'])
            if resume:
                command.append('--resume')
            note(f'{method}: starting' + (' from checkpoint' if resume else ''))
            with (args.root / f'{method}.log').open('a', encoding='utf-8') as out:
                process = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=False)
            if process.returncode:
                raise RuntimeError(f'{method} exited with code {process.returncode}; inspect {args.root / (method + ".log")}')
            status = json.loads(status_path.read_text())
        verify_source_snapshot()
        if status.get('status') != 'completed' or status['result']['evaluation_chunks'] != 87:
            raise RuntimeError(f'{method} did not complete all 87 chunks')
        for name in ('metrics.jsonl', 'label_usage.jsonl', 'updates.jsonl', 'bootstrap-memory.csv',
                     'bootstrap-memory-summary.json', 'bootstrap-model.pt', 'preprocessor.joblib'):
            if not (path / name).is_file():
                raise RuntimeError(f'{method} missing {name}')
        sample_summary = json.loads((path / 'bootstrap-memory-summary.json').read_text())
        if (sample_summary['size'], sample_summary['attacks'], sample_summary['benign']) != (35068, 99, 34969):
            raise RuntimeError(f'{method} bootstrap sample has unexpected composition')
        for name in ('predictions', 'selected'):
            if len(list((path / name).glob('*.csv'))) != 87:
                raise RuntimeError(f'{method} has incorrect number of {name} files')
        if method != 'static':
            if (path / 'bootstrap-memory.csv').read_bytes() != (paths['static'] / 'bootstrap-memory.csv').read_bytes():
                raise RuntimeError(f'{method} has a different initial memory sample')
            reference = torch.load(paths['static'] / 'bootstrap-model.pt', map_location='cpu', weights_only=True)['model']
            actual = torch.load(path / 'bootstrap-model.pt', map_location='cpu', weights_only=True)['model']
            for key in reference:
                torch.testing.assert_close(reference[key], actual[key], rtol=1e-4, atol=1e-6)
        note(f'{method}: completed and artifacts validated')

    note('Calculating pooled, daily and attack-family metrics')
    verify_source_snapshot()
    with (args.root / 'summary.log').open('a', encoding='utf-8') as out:
        result = subprocess.run([sys.executable, '-m', 'scripts.summarize_12h', '--root', str(args.root),
                                 '--config', str(args.config)], stdout=out, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f'summary failed; inspect {args.root / "summary.log"}')
    note('All three methods and summary completed')


if __name__ == '__main__':
    main()
