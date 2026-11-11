# Runbook: moving the experiment to another computer

**The default reproducible experiment is now the 100/90-epoch comparison and
paired baseline in [reproduce.md](reproduce.md).** The commands below describe
the older 200/180-epoch chronological milestone and remain as historical
context; they do not reproduce the completed 12-hour comparison.

This repository does not contain datasets or generated results. Use a Linux
host with Python 3.10+; a CUDA-capable GPU is strongly recommended for a full
run because the recorded SSF schedule uses 200 bootstrap epochs and 180 epochs
per update.

## 1. Clone and install

```bash
git clone git@github.com:Jlg1061/ml-620-jlg1061-finalproject.git
cd ml-620-jlg1061-finalproject
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
make test
```

If GPU acceleration is required, install the PyTorch build appropriate for the
host's CUDA driver before running the experiment, then rerun
`.venv/bin/pip install -r requirements.txt` for the remaining packages.
Pass `--device cuda` to each `src.run` command to actually use the GPU; the
default is CPU. A requested CUDA device fails fast if PyTorch cannot access it.
The chronological run status records the chosen device.

On Windows, the equivalent interpreter is `.venv\Scripts\python.exe`. The
Makefile commands above use Linux paths; invoke Python directly instead. This
machine's RTX 4070 was validated with Python 3.13 and PyTorch 2.11.0+cu128.
Check `torch.cuda.is_available()` before launching a GPU run.

## 2. Obtain the CICIDS2017 input

Download the corrected timestamped `CICIDS2017_improved.zip` release from the
[project dataset audit](cicids2017-experiment.md), verify its SHA-256, and
extract it to this ignored layout:

```text
data/cicids2017/engelen2022/
├── CICIDS2017_improved.zip
└── extracted/
    ├── monday.csv
    ├── tuesday.csv
    ├── wednesday.csv
    ├── thursday.csv
    └── friday.csv
```

Run the data checks and regenerate the stream summary:

```bash
.venv/bin/python scripts/audit_cicids2017.py \
  data/cicids2017/engelen2022/extracted \
  --archive data/cicids2017/engelen2022/CICIDS2017_improved.zip \
  --output results/cicids2017/audit.json

.venv/bin/python scripts/build_cicids2017_stream.py \
  data/cicids2017/engelen2022/extracted \
  --audit-csv docs/cicids2017-chunk-audit.csv \
  --summary-json results/cicids2017/stream-summary.json
```

The audit must confirm the documented file checksums, 2,099,976 total rows,
and valid UTC timestamps. Do not use an untimestamped `MachineLearningCSV`
distribution or infer chronology from CSV row order.

## 3. Validate before a full run

```bash
.venv/bin/python -m src.run --mode smoke --budget 0.01
```

Inspect `results/cicids2017/smoke/` for predictions, label ledgers, update
logs, metrics, and saved preprocessors. Smoke settings are deliberately
smaller and are not final results.

## 4. Launch the core milestone

Run the complete 1%-budget, seed-42 methods separately, retaining each
generated directory:

```bash
.venv/bin/python -m src.run --mode chronological --method static --budget 0.01 --seed 42
.venv/bin/python -m src.run --mode chronological --method experience_replay --budget 0.01 --seed 42
.venv/bin/python -m src.run --mode chronological --method ssf --budget 0.01 --seed 42
```

Each directory under `results/cicids2017/chronological/` captures the frozen
config and manifest, run state/runtime, pre-update predictions, label usage,
updates, metrics, and preprocessing state. Do not expand to other budgets or
seeds until these three runs complete and their artifacts are checked.

For the paper reproduction, use the separately cloned, unmodified authors'
repository and `scripts/run_author_ssf.sh`; its pinned revision, data hashes,
and license limitation are in [the SSF source record](references/ssf.md).

### Resuming a checkpointed chronological run

Start a fresh run with `--checkpoint --device cuda`. Checkpoints are committed
after each bootstrap or SSF update epoch and after each completed chunk.
The `checkpoint-progress.json` file shows the last committed epoch or chunk.
After an interruption, rerun the same command with `--resume` (and the same
`--output-dir`, if supplied). Resume checks the saved configuration, manifest,
source code, dataset file metadata, software versions, and device; do not change
these during a run. Checkpoints are local Python/PyTorch files and must only be
loaded from trusted sources. A checkpoint can be large because it contains the
full labeled/pseudo-labeled memory. The previous interrupted SSF run has no
checkpoint and cannot be resumed; its partial predictions are not final results.

SSF selection now selects the actual indices before their labels are released.
Earlier SSF artifacts produced before this correction should not be compared as
completed results. Existing static and replay runs are unaffected.
