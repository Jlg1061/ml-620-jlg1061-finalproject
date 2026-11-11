"""Reproduce the full chronological comparison and paired fresh baseline."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch

from scripts.prepare_inputs import prepare_inputs


EXPECTED = {
    'numpy': '2.5.4', 'pandas': '3.1.1', 'scipy': '1.18.1', 'scikit-learn': '1.9.1',
    'matplotlib': '3.11.2', 'PyYAML': '6.0.3', 'joblib': '1.6.0',
}


def verify_runtime() -> dict:
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError('the recorded environment uses Python 3.13; run make setup with Python 3.13')
    versions = {name: importlib.metadata.version(name) for name in EXPECTED}
    mismatches = {name: (versions[name], expected) for name, expected in EXPECTED.items() if versions[name] != expected}
    if mismatches:
        raise RuntimeError(f'dependency version mismatch: {mismatches}; run make setup')
    if torch.__version__ != '2.11.0+cu128' or torch.version.cuda != '12.8':
        raise RuntimeError('the recorded configuration requires PyTorch 2.11.0+cu128; run make setup')
    if not torch.cuda.is_available():
        raise RuntimeError('a CUDA-capable GPU accessible to PyTorch is required')
    return {'python': sys.version, 'platform': platform.platform(), 'torch': torch.__version__,
            'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0), 'packages': versions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=Path('results/cicids2017/reproduction'))
    parser.add_argument('--config', type=Path, default=Path('configs/cicids2017-12h.yaml'))
    parser.add_argument('--offline', action='store_true', help='verify existing inputs without downloading')
    parser.add_argument('--resume', action='store_true', help='resume incomplete outputs from this code and environment')
    parser.add_argument('--check-only', action='store_true', help='verify prerequisites without running experiments')
    args = parser.parse_args()
    runtime = verify_runtime()
    prepare_inputs(data_dir=Path('data/cicids2017/engelen2022'),
                   author_dir=Path('third_party/ssf-audit'), allow_download=not args.offline)
    if not args.config.is_file():
        raise FileNotFoundError(f'missing experiment config: {args.config}')
    print('Verified pinned dependencies, CUDA, inputs, and author source.', flush=True)
    if args.check_only:
        return
    if args.output_root.exists() and any(args.output_root.iterdir()) and not args.resume:
        raise FileExistsError(f'{args.output_root} is not empty; use RESUME=1 or choose another OUTPUT root')
    manifest = args.output_root / 'reproduction-manifest.json'
    config_sha256 = hashlib.sha256(args.config.read_bytes()).hexdigest()
    if args.resume:
        if not manifest.is_file():
            raise FileNotFoundError(f'no existing reproduction manifest: {manifest}')
        prior = json.loads(manifest.read_text(encoding='utf-8'))
        if prior['config_sha256'] != config_sha256:
            raise ValueError('reproduction configuration changed since the original run')
    args.output_root.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        manifest.write_text(json.dumps({'runtime': runtime, 'config_sha256': config_sha256,
                                       'scope': '12h comparison plus paired fresh retraining',
                                       'note': 'Results may differ across hardware and operating systems.'}, indent=2)+'\n', encoding='utf-8')
    for module, name in (('scripts.run_12h', '12h-experiment'), ('scripts.run_fresh_retrain', 'fresh-retrain')):
        root = args.output_root / name
        command = [sys.executable, '-u', '-m', module, '--root', str(root), '--config', str(args.config)]
        if name == 'fresh-retrain':
            command.extend(['--reference-root', str(args.output_root / '12h-experiment')])
        if args.resume and root.exists() and any(root.iterdir()):
            command.append('--resume')
        print(f'Starting {name}.', flush=True)
        subprocess.run(command, check=True)
    print(f'Reproduction complete. Summaries are under {args.output_root}.', flush=True)


if __name__ == '__main__':
    main()
