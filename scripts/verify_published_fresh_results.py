"""Recalculate the published paired summary from archived predictions and labels."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

EVIDENCE = Path('report/data/fresh-retrain-evidence')


def main():
    for line in (EVIDENCE / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        if hashlib.sha256((EVIDENCE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'checksum mismatch: {name}')
    with tempfile.TemporaryDirectory(prefix='fresh-results-') as tmp:
        root = Path(tmp)
        for method in ('fresh_retrain', 'ssf'):
            target = root / method / 'chronological' / method / 'budget-0.01' / 'seed-42'
            target.mkdir(parents=True)
            source = EVIDENCE / method
            for filename in ('run-status.json', 'label_usage.jsonl'):
                shutil.copy2(source / filename, target / filename)
            for kind in ('selected', 'predictions'):
                dest = target / kind
                dest.mkdir()
                with zipfile.ZipFile(source / f'{kind}.zip') as archive:
                    names = archive.namelist()
                    if len(names) != 87 or any(Path(n).name != n or not n.endswith('.csv') for n in names):
                        raise ValueError(f'invalid archive: {method}/{kind}')
                    archive.extractall(dest)
        subprocess.run([sys.executable, '-m', 'scripts.summarize_fresh_retrain',
                        '--root', str(root / 'fresh_retrain'),
                        '--reference-root', str(root / 'ssf')], check=True)
        actual = json.loads((root / 'fresh_retrain' / 'paired-summary.json').read_text())
        expected = json.loads((EVIDENCE / 'paired-summary.json').read_text())
        if actual != expected:
            raise ValueError('recalculated summary differs from archived summary')
        print('Verified checksums, 87 paired selections and predictions, and the full summary.')


if __name__ == '__main__':
    main()
