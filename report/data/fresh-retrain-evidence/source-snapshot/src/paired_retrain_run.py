"""Evaluate fresh retraining using the completed SSF run's label selections."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.cicids_runner import CICIDSChronologicalData, run_chronological
from src.continual import TrainingSettings
from src.fresh_retrain import FreshRetrainMethod
from src.run import load_config, save_run_inputs


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_reference(reference: Path, config_path: Path) -> tuple[Path, dict[str, dict]]:
    path = reference / 'chronological/ssf/budget-0.01/seed-42'
    status = json.loads((path / 'run-status.json').read_text())
    if status['status'] != 'completed' or status['result']['evaluation_chunks'] != 87:
        raise ValueError('reference SSF run is not complete')
    if (path / 'config.yaml').read_bytes() != config_path.read_bytes():
        raise ValueError('reference SSF configuration differs')
    ledger = {x['chunk_id']: x for x in (json.loads(line) for line in (path / 'label_usage.jsonl').read_text().splitlines())}
    files = sorted((path / 'selected').glob('*.csv'))
    if len(ledger) != 87 or len(files) != 87 or {f.stem for f in files} != set(ledger):
        raise ValueError('reference selection files and ledger do not cover the same 87 chunks')
    entries = {}
    for file in files:
        frame = pd.read_csv(file)
        expected = {'chunk_id', 'source_file', 'chunk_position', 'original_row_order'}
        if set(frame.columns) != expected or len(frame) != ledger[file.stem]['manual_arrivals']:
            raise ValueError(f'invalid reference selection or label count: {file}')
        if len(frame) and not frame.chunk_id.eq(file.stem).all():
            raise ValueError(f'wrong chunk ID in {file}')
        entries[file.stem] = {'source_file': frame.source_file.to_numpy(),
                              'positions': frame.chunk_position.to_numpy(dtype=np.int64),
                              'original_rows': frame.original_row_order.to_numpy(dtype=np.int64)}
    return path, entries


class PairedSelections:
    def __init__(self, entries, reference, output, *, verify_bootstrap):
        self.entries, self.reference, self.output = entries, reference, output
        self.verify_bootstrap, self.checked = verify_bootstrap, False

    def __call__(self, chunk_id, source_file, original_rows, allowance):
        if self.verify_bootstrap and not self.checked:
            if (self.output / 'bootstrap-memory.csv').read_bytes() != (self.reference / 'bootstrap-memory.csv').read_bytes():
                raise ValueError('initial memory sample differs from SSF reference')
            expected = torch.load(self.reference / 'bootstrap-model.pt', map_location='cpu', weights_only=True)['model']
            actual = torch.load(self.output / 'bootstrap-model.pt', map_location='cpu', weights_only=True)['model']
            for name in expected:
                torch.testing.assert_close(expected[name], actual[name], rtol=1e-4, atol=1e-6)
            self.checked = True
        if chunk_id not in self.entries:
            raise ValueError(f'missing SSF selection for {chunk_id}')
        entry = self.entries[chunk_id]
        pos = entry['positions']
        if (len(pos) > allowance or len(np.unique(pos)) != len(pos) or
            (len(pos) and (pos.min() < 0 or pos.max() >= len(original_rows))) or
            not np.all(entry['source_file'] == source_file) or
            not np.array_equal(original_rows[pos], entry['original_rows'])):
            raise ValueError(f'SSF selection identity/budget mismatch for {chunk_id}')
        return pos.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/cicids2017-12h.yaml'))
    parser.add_argument('--reference-root', type=Path, default=Path('results/cicids2017/12h-experiment'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/cicids2017/fresh-retrain'))
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    config = load_config(args.config)
    training, ssf, memory = config['model']['training'], config['model']['ssf'], config['model']['memory']
    if (config['seed'], training['bootstrap_epochs'], training['update_epochs'], training['batch_size'],
        memory.get('initial_sample_size'), memory.get('sampling_seed')) != (42, 100, 90, 128, 35068, 42):
        raise ValueError('configuration differs from the completed comparison')
    settings = TrainingSettings(batch_size=training['batch_size'], learning_rate=config['model']['optimizer']['learning_rate'],
        bootstrap_epochs=training['bootstrap_epochs'], update_epochs=training['update_epochs'],
        temperature=training['infonce_temperature'], threshold=config['model']['prediction_threshold'],
        lwf_lambda=training['lwf_lambda'], new_sample_weight=training['new_sample_weight'],
        replay_sample_size=memory['replay']['sample_size'], mask_bins=ssf['histogram_bins'], mask_steps=ssf['mask_optimization_steps'],
        old_mask_learning_rate=ssf['old_mask_learning_rate'], new_mask_learning_rate=ssf['new_mask_learning_rate'],
        drift_p_value=ssf['drift_p_value'])
    chunks = None
    if args.smoke:
        settings = replace(settings, bootstrap_epochs=1, update_epochs=1, max_training_examples=512)
        chunks = set(config['smoke_test']['chunks'])
        output = args.output_dir / 'smoke/fresh_retrain'
    else:
        output = args.output_dir / 'chronological/fresh_retrain/budget-0.01/seed-42'
    reference, entries = read_reference(args.reference_root, args.config)
    manifest = Path('docs/cicids2017-chunk-audit.csv')
    if (reference / 'chunk-manifest.csv').read_bytes() != manifest.read_bytes():
        raise ValueError('reference chunk manifest differs')
    if args.resume:
        for source, target in ((args.config, output / 'config.yaml'), (manifest, output / 'chunk-manifest.csv')):
            if not target.is_file() or source.read_bytes() != target.read_bytes():
                raise ValueError(f'resume input differs: {source}')
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f'output is not empty: {output}')
        save_run_inputs(output_dir=output, config_path=args.config)
        snapshot = output / 'paired-selection'
        snapshot.mkdir(parents=True, exist_ok=True)
        for source in sorted((reference / 'selected').glob('*.csv')):
            shutil.copy2(source, snapshot / source.name)
    snapshot = output / 'paired-selection'
    selection_hashes = {f.name: sha(f) for f in sorted(snapshot.glob('*.csv'))}
    current_hashes = {f.name: sha(f) for f in sorted((reference / 'selected').glob('*.csv'))}
    if len(selection_hashes) != 87 or selection_hashes != current_hashes:
        raise ValueError('saved SSF selection snapshot differs from reference')
    backend = {'name': 'fresh-retrain-paired-ssf-v1', 'selection_policy': 'fixed-ssf-positions',
               'memory_policy': 'fifo-manual-only', 'pseudo_labels': False,
               'chunk_initialization': 'sha256-fresh-retrain-v1', 'smoke': args.smoke,
               'reference_model_sha256': sha(reference / 'bootstrap-model.pt'),
               'reference_memory_sha256': sha(reference / 'bootstrap-memory.csv'),
               'reference_selections': selection_hashes,
               'code_sha256': {str(p): sha(p) for p in (Path('src/fresh_retrain.py'), Path('src/paired_retrain_run.py'))}}
    data = CICIDSChronologicalData(Path(config['data']['root']), excluded_columns=config['features']['exclude'],
                                  chunk_size=config['data']['stream']['chunk_size'])
    result = run_chronological(data=data, method_name='fresh_retrain', budget_rate=.01, seed=42, output_dir=output,
        settings=settings, evaluation_chunk_ids=chunks, device=args.device, checkpoint=True, resume=args.resume,
        input_fingerprint={str(p): sha(p) for p in (args.config, manifest)},
        method_factory=FreshRetrainMethod, backend_signature=backend, memory_sample_size=35068, memory_sample_seed=42,
        selection_provider=PairedSelections(entries, reference, output, verify_bootstrap=not args.smoke))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
