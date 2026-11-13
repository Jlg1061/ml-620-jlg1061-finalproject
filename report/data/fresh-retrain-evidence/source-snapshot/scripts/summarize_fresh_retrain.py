"""Validate and summarize fresh retraining against the matched SSF run."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.summarize_12h import metrics
from src.cicids_runner import CICIDSChronologicalData
from src.run import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/cicids2017/fresh-retrain'))
    parser.add_argument('--reference-root', type=Path, default=Path('results/cicids2017/12h-experiment'))
    parser.add_argument('--config', type=Path, default=Path('configs/cicids2017-12h.yaml'))
    args = parser.parse_args()
    fresh = args.root / 'chronological/fresh_retrain/budget-0.01/seed-42'
    ssf = args.reference_root / 'chronological/ssf/budget-0.01/seed-42'
    for path in (fresh, ssf):
        status = json.loads((path / 'run-status.json').read_text())
        if status['status'] != 'completed' or status['result']['evaluation_chunks'] != 87:
            raise ValueError(f'incomplete run: {path}')
    config = load_config(args.config)
    data = CICIDSChronologicalData(Path(config['data']['root']), excluded_columns=config['features']['exclude'],
                                  chunk_size=config['data']['stream']['chunk_size'])
    data.bootstrap()
    scores = {'fresh_retrain': [], 'ssf': []}
    labels, days, families = [], [], []
    source_labels = {}
    chunks = []
    for chunk in data.iter_evaluation():
        chunks.append(chunk.chunk_id)
        if chunk.source_file not in source_labels:
            source_labels[chunk.source_file] = pd.read_csv(data.root / chunk.source_file, usecols=['Label']).Label.str.strip().to_numpy()
        raw = source_labels[chunk.source_file][chunk.original_row_order]
        if not np.array_equal((raw != 'BENIGN').astype(np.int64), chunk.labels):
            raise ValueError(f'label mismatch: {chunk.chunk_id}')
        labels.append(chunk.labels)
        days.append(np.full(len(chunk.labels), chunk.source_file.removesuffix('.csv')))
        families.append(raw)
        pd.testing.assert_frame_equal(pd.read_csv(fresh / 'selected' / f'{chunk.chunk_id}.csv'),
                                      pd.read_csv(ssf / 'selected' / f'{chunk.chunk_id}.csv'))
        for method, path in (('fresh_retrain', fresh), ('ssf', ssf)):
            prediction = pd.read_csv(path / 'predictions' / f'{chunk.chunk_id}.csv')
            if (len(prediction) != len(chunk.labels) or not prediction.source_file.eq(chunk.source_file).all() or
                not np.array_equal(prediction.original_row_order.to_numpy(), chunk.original_row_order)):
                raise ValueError(f'prediction mismatch: {method}/{chunk.chunk_id}')
            values = prediction.score.to_numpy()
            if not np.isfinite(values).all() or not np.array_equal(prediction.prediction.to_numpy(), (values >= .5).astype(int)):
                raise ValueError(f'invalid predictions: {method}/{chunk.chunk_id}')
            scores[method].append(values)
    y, day, family = np.concatenate(labels), np.concatenate(days), np.concatenate(families)
    if len(chunks) != 87 or len(y) != 1688352 or int(y.sum()) != 516252:
        raise ValueError('unexpected evaluation stream')
    result = {'chunks': len(chunks), 'rows': len(y), 'attacks': int(y.sum()),
              'qualification': 'SSF-selected manual labels shared; different memory policies and pseudo-label use', 'methods': {}}
    for method, path in (('fresh_retrain', fresh), ('ssf', ssf)):
        s = np.concatenate(scores[method])
        ledger = [json.loads(line) for line in (path / 'label_usage.jsonl').read_text().splitlines()]
        entry = {'pooled': metrics(y, s), 'days': {}, 'attack_labels': {},
                 'manual_labels': ledger[-1]['cumulative_manual_arrivals'],
                 'pseudo_labels': ledger[-1]['cumulative_pseudo_labels']}
        for value in np.unique(day):
            mask = day == value
            entry['days'][str(value)] = metrics(y[mask], s[mask])
        for value in np.unique(family):
            if value != 'BENIGN':
                mask = family == value
                entry['attack_labels'][str(value)] = {'rows': int(mask.sum()), 'detected': int((s[mask] >= .5).sum()),
                                                     'recall': float((s[mask] >= .5).mean())}
        result['methods'][method] = entry
    if result['methods']['fresh_retrain']['manual_labels'] != result['methods']['ssf']['manual_labels']:
        raise ValueError('manual-label totals differ')
    (args.root / 'paired-summary.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    print(json.dumps({name: item['pooled'] for name, item in result['methods'].items()}, indent=2))


if __name__ == '__main__':
    main()
