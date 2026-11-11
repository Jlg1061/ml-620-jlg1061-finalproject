# Reproducing the chronological experiments

## Scope

`make reproduce` runs, in order:

1. The 100/90-epoch, seed-42, 1%-budget chronological comparison of static,
   experience replay, and the author-components SSF wrapper across all 87
   CICIDS2017 evaluation chunks, followed by pooled, per-day and per-attack
   summaries.
2. The paired fresh-retraining baseline, using the SSF run's selected flow
   identities and the same initial memory sample and maximum capacity.

It does **not** reproduce the authors' NSL-KDD/UNSW-NB15 scores, a
stratified-random reference, the other label budgets, or multiple seeds. It does
not regenerate or silently overwrite the historical results in the paper.
The paired baseline needs the SSF output produced in step 1 and will not start
if that output is incomplete.

## Environment

Use Python 3.13, GNU Make and an NVIDIA GPU with a CUDA-12.8-compatible driver.
The validated host used Windows, an RTX 4070, Python 3.13.15, and PyTorch
2.11.0+cu128. `requirements-reproduce.txt` records the package versions from
that run, including the CUDA wheel index. Linux can use the same Python and
CUDA wheel family, but the complete Linux pipeline has not been validated on
the original machine. Different GPU models, drivers, operating systems, and
non-deterministic kernels can change timings or numeric results; reproduce the
configuration and report the environment rather than claiming bitwise identity.

```bash
make setup PYTHON=python3.13  # on Windows, use PYTHON=python
make test
make reproduce
```

`make setup` creates `.venv` and installs the pinned packages; the CUDA wheel
is several GB. `make test` is a bounded test suite, not the full experiment.
If author source files have not yet been installed, author-specific tests
are skipped; `make reproduce` verifies or downloads them before training.
PyTorch must report `torch.cuda.is_available() == True` before the full run.

## Inputs

`make reproduce` verifies the five corrected CICIDS2017 CSV checksums from
`docs/cicids2017-experiment.md` and the authors' two raw files at pinned
revision `3f0678dc57aa0941840677875917ab6dcb3be8f0`. Missing files are
downloaded from the sources in `scripts/prepare_inputs.py`. The 344 MB dataset
archive and 1.2 GB extracted files are placed under the ignored `data/` path;
the two author files are placed under ignored `third_party/ssf-audit/`. The
source record describes the missing author-code license. The script verifies
the archive and each extracted file before using them and fails on an existing
checksum mismatch instead of overwriting it. It only extracts the five exact
expected CSV members. With all inputs already installed, `make reproduce
OFFLINE=1` forbids network downloads; `make reproduce-check` runs the same
checks without training.

This repository includes an older checkpoint in Git LFS containing transformed
features and labels. It is not needed for a fresh reproduction. A normal
checkout may download that approximately 233 MB file; if it is not needed,
`GIT_LFS_SKIP_SMUDGE=1 git clone ...` skips its contents. It cannot be used to
resume the new wrapper or the paired retraining run.

## Outputs and interruption

The default root is `results/cicids2017/reproduction/`; it must be empty for a
fresh run. Choose another root with `make reproduce OUTPUT=...`. The
`12h-experiment` subdirectory contains per-method frozen inputs, source
snapshots, bootstrap sample and model, checkpoints, per-chunk predictions and
selected identities, metrics, update logs, label ledgers, and
`pooled-summary.json`. The `fresh-retrain` subdirectory contains its paired
selection snapshot and `paired-summary.json`. The latter verifies that every
selected identity matches the SSF reference. Datasets, author files and run
outputs are ignored by Git; archive the resulting directories separately.

After an interruption, check that the old process has stopped and run:

```bash
make reproduce RESUME=1
```

Use the same `OUTPUT`, `CONFIG` and environment as the original run. The
sequence validates source snapshots and checksums; individual checkpoint
signatures additionally include code, library versions, GPU identity and CSV
sizes/mtime. If a failure occurs before the first checkpoint is written, the
partially created method directory must be inspected and preserved, and a new
output root chosen. Resume will not automatically overwrite it. The process
does not restart itself after an operating-system failure.

## Interpretation

The experiment is a single-seed, single-budget exploratory comparison using a
computationally constrained 100/90-epoch schedule and a 35,068-flow adaptive
memory cap. It uses the full 411,624-flow labeled bootstrap, a separate cost
from the incoming 1% label budget. The project uses pre-update predictions and
a chronological stream; these differ from the original SSF evaluation.
Its wrapper uses the original model, loss, drift and mask components when
finite, and records stable mask fallbacks. The fresh-retraining baseline uses
SSF-selected manual labels, FIFO memory, and no pseudo-labels, so it cannot
isolate a single causal mechanism. See `cicids2017-12h-design.md`,
`author-ssf-wrapper.md`, and `paired-fresh-retraining.md`.

The completed reference summary is in `report/data/cicids2017-12h-summary.json`.
The LaTeX paper files are drafts; sections outside the replaced results still
describe the earlier configuration, and the original stream figure is not
included. Update the paper deliberately rather than treating the draft as a
consistent final report.
