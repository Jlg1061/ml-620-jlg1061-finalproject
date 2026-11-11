"""Validate and summarize a complete matched chronological comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score

from src.cicids_runner import CICIDSChronologicalData
from src.run import load_config


def metrics(y, scores):
    predicted = (scores >= .5).astype(np.int64)
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    return {"rows": len(y), "attacks": int(y.sum()), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "precision": float(precision_score(y, predicted, zero_division=0)),
            "recall": float(recall_score(y, predicted)) if y.sum() else None,
            "f1": float(f1_score(y, predicted, zero_division=0)),
            "false_negative_rate": fn / (fn + tp) if fn + tp else None,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "average_precision": float(average_precision_score(y, scores)) if y.sum() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/cicids2017-12h.yaml'))
    args = parser.parse_args()
    config = load_config(args.config)
    data = CICIDSChronologicalData(Path(config['data']['root']), excluded_columns=config['features']['exclude'],
                                   chunk_size=config['data']['stream']['chunk_size'])
    data.bootstrap()
    names = ('static', 'experience_replay', 'ssf')
    dirs = {name: args.root / 'chronological' / name / 'budget-0.01' / 'seed-42' for name in names}
    ledgers = {}
    for name, path in dirs.items():
        status = json.loads((path / 'run-status.json').read_text())
        if status['status'] != 'completed' or status['result']['evaluation_chunks'] != 87:
            raise ValueError(f'{name} did not complete the 87-chunk stream')
        ledgers[name] = {item['chunk_id']: item for item in
                         (json.loads(line) for line in (path / 'label_usage.jsonl').read_text().splitlines())}
    sampled = [(path / 'bootstrap-memory.csv').read_bytes() for path in dirs.values()]
    if sampled[1:] != sampled[:-1]:
        raise ValueError('the methods did not use the same bootstrap memory sample')
    targets, days, families = [], [], []
    scores = {name: [] for name in names}
    daily_labels = {}
    observed_chunks = []
    for chunk in data.iter_evaluation():
        observed_chunks.append(chunk.chunk_id)
        source = chunk.source_file
        if source not in daily_labels:
            daily_labels[source] = pd.read_csv(data.root / source, usecols=['Label']).Label.str.strip().to_numpy()
        raw_labels = daily_labels[source][chunk.original_row_order]
        if not np.array_equal((raw_labels != 'BENIGN').astype(np.int64), chunk.labels):
            raise ValueError(f'label mismatch in {chunk.chunk_id}')
        targets.append(chunk.labels)
        days.append(np.full(len(chunk.labels), source.removesuffix('.csv')))
        families.append(raw_labels)
        for name, path in dirs.items():
            prediction = pd.read_csv(path / 'predictions' / f'{chunk.chunk_id}.csv')
            if (len(prediction) != len(chunk.labels) or not np.array_equal(prediction.original_row_order.to_numpy(), chunk.original_row_order)
                    or not prediction.source_file.eq(source).all()):
                raise ValueError(f'prediction identity mismatch: {name}/{chunk.chunk_id}')
            values = prediction.score.to_numpy()
            if not np.isfinite(values).all() or not np.array_equal(prediction.prediction.to_numpy(), (values >= .5).astype(int)):
                raise ValueError(f'invalid predictions: {name}/{chunk.chunk_id}')
            selected = pd.read_csv(path / 'selected' / f'{chunk.chunk_id}.csv')
            positions = selected.chunk_position.to_numpy(dtype=np.int64)
            if (len(positions) != len(np.unique(positions)) or len(positions) != ledgers[name][chunk.chunk_id]['manual_requests']
                    or (len(positions) and (positions.min() < 0 or positions.max() >= len(chunk.labels)))
                    or not np.array_equal(selected.original_row_order.to_numpy(), chunk.original_row_order[positions])):
                raise ValueError(f'invalid selected rows: {name}/{chunk.chunk_id}')
            scores[name].append(values)
    if len(observed_chunks) != 87:
        raise ValueError('unexpected evaluation chunk count')
    y, day, family = np.concatenate(targets), np.concatenate(days), np.concatenate(families)
    if len(y) != 1688352 or int(y.sum()) != 516252:
        raise ValueError('unexpected evaluation data counts')
    result = {'chunks': len(observed_chunks), 'rows': len(y), 'attacks': int(y.sum()), 'methods': {}}
    for name in names:
        s = np.concatenate(scores[name])
        entry = {'pooled': metrics(y, s), 'days': {}, 'attack_labels': {},
                 'manual_labels': ledgers[name][observed_chunks[-1]]['cumulative_manual_arrivals'],
                 'pseudo_labels': ledgers[name][observed_chunks[-1]]['cumulative_pseudo_labels']}
        for d in np.unique(day):
            mask = day == d
            entry['days'][str(d)] = metrics(y[mask], s[mask])
        for label in np.unique(family):
            if label != 'BENIGN':
                mask = family == label
                entry['attack_labels'][str(label)] = {'rows': int(mask.sum()), 'detected': int((s[mask] >= .5).sum()),
                                                       'recall': float((s[mask] >= .5).mean())}
        result['methods'][name] = entry
    (args.root / 'pooled-summary.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    print(json.dumps({name: item['pooled'] for name, item in result['methods'].items()}, indent=2))


if __name__ == '__main__':
    main()
