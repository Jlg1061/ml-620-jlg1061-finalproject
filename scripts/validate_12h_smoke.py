"""Validate sampled-memory plumbing on four real chunks, with tiny training."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import yaml

from src.author_ssf import author_method_factory, backend_signature, load_author_components
from src.cicids_runner import CICIDSChronologicalData, run_chronological
from src.continual import ChronologicalMethod, TrainingSettings
from src.run import load_config, save_run_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--output-dir', type=Path, default=Path('results/cicids2017/12h-validation'))
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    root = args.output_dir
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f'validation output already exists: {root}')
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(Path('results/cicids2017/matplotlib-cache').resolve()))
    author = load_author_components(Path('third_party/ssf-audit'))
    config = load_config(Path('configs/cicids2017-12h.yaml'))
    config['model']['training']['bootstrap_epochs'] = 1
    config['model']['training']['update_epochs'] = 1
    config['model']['ssf']['mask_optimization_steps'] = 1
    config['validation_only'] = {'max_training_examples': 512, 'chunks': ['tue-002', 'tue-003', 'tue-004', 'tue-005']}
    config_path = root / 'validation-config.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    settings = TrainingSettings(bootstrap_epochs=1, update_epochs=1, mask_steps=1, max_training_examples=512)
    data = CICIDSChronologicalData(Path(config['data']['root']), excluded_columns=config['features']['exclude'])
    manifest = Path('docs/cicids2017-chunk-audit.csv')
    fingerprint = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (config_path, manifest)}
    paths = {}
    for method in ('static', 'experience_replay', 'ssf'):
        output = root / method
        paths[method] = output
        save_run_inputs(output_dir=output, config_path=config_path)
        result = run_chronological(data=data, method_name=method, budget_rate=.01, seed=42, output_dir=output,
            settings=settings, evaluation_chunk_ids=set(config['validation_only']['chunks']), device=args.device,
            checkpoint=True, memory_sample_size=35068, memory_sample_seed=42, input_fingerprint=fingerprint,
            method_factory=author_method_factory(author) if method == 'ssf' else ChronologicalMethod,
            backend_signature=backend_signature() if method == 'ssf' else None)
        if result['evaluation_chunks'] != 4:
            raise ValueError(f'{method} did not score all validation chunks')
        print(method, 'completed', flush=True)
    reference = (paths['static'] / 'bootstrap-memory.csv').read_bytes()
    baseline = torch.load(paths['static'] / 'bootstrap-model.pt', map_location='cpu', weights_only=True)['model']
    for method in ('experience_replay', 'ssf'):
        if (paths[method] / 'bootstrap-memory.csv').read_bytes() != reference:
            raise ValueError(f'{method} memory sample differs')
        actual = torch.load(paths[method] / 'bootstrap-model.pt', map_location='cpu', weights_only=True)['model']
        for key in baseline:
            torch.testing.assert_close(baseline[key], actual[key], rtol=1e-4, atol=1e-6)
    summary = json.loads((paths['ssf'] / 'bootstrap-memory-summary.json').read_text())
    if (summary['size'], summary['attacks'], summary['benign']) != (35068, 99, 34969):
        raise ValueError('unexpected memory sample composition')
    print('Validation completed: shared bootstrap models and memory sample match.', flush=True)


if __name__ == '__main__':
    main()
