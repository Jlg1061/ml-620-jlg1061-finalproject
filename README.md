# CSEC 620 — Continual Learning for Intrusion Detection

This project compares a static detector, experience replay, and a chronological
adaptation of Strategic Selection and Forgetting (SSF) on the corrected,
timestamped CICIDS2017 release. It also evaluates a fresh-from-scratch model
using the same manually labeled flows as SSF. Results describe completed-flow
binary detection on this dataset, not early packet-level detection.

## Reproduce the experiments

The recorded run used Python 3.13, PyTorch 2.11.0+cu128, an NVIDIA GPU and
the package versions in `requirements-reproduce.txt`. Install GNU Make and a
compatible NVIDIA driver, then from the repository root:

```bash
make setup
make test
make reproduce
```

On a system where Python 3.13 is named `python3.13`, use
`make setup PYTHON=python3.13`. The Windows equivalent uses `python` and a
GNU Make installation. `make reproduce` downloads missing inputs from the
documented upstream sources, verifies their SHA-256 hashes, runs the full
static/replay/SSF comparison, and then runs paired fresh retraining. The data
archive is roughly 344 MB, the extracted CSVs are about 1.2 GB, and the CUDA
PyTorch installation is large. The four-method sequence can take well over
12 hours depending on hardware; the 12-hour target described the first three
methods, not the additional fresh-retraining baseline.

Existing input files with the wrong hash are **not overwritten**. If inputs
are already installed, run `make reproduce-check` to verify them without
starting an experiment, or `make reproduce OFFLINE=1` to forbid downloads.
The default output is `results/cicids2017/reproduction/`; set `OUTPUT=path`
to use a new root. To resume after an interruption, first confirm that the
old process is not running, then use `make reproduce RESUME=1`. Resume checks
code, input metadata, configuration, environment and checkpoint identity.
It does not resume across code or environment changes.

See [the reproduction guide](docs/reproduce.md) for platform requirements,
output structure, input provenance, and limitations. The SSF wrapper imports
verified author files into an ignored local directory; the authors did not
provide a license and their files are not redistributed here. This is an
adaptation using selected author components, not an exact reproduction of
their NSL-KDD/UNSW-NB15 experiments.

## Experiment and results

The primary comparison uses seed 42, the full 411,624-flow labeled bootstrap,
100 bootstrap epochs, 90 update epochs, a fixed 35,068-flow memory capacity,
and a 1% incoming manual-label budget. It scores every chunk before releasing
selected labels. The corrected stream contains 87 evaluation chunks and
1,688,352 flows. The completed single-seed comparison is summarized in
[`report/data/cicids2017-12h-summary.json`](report/data/cicids2017-12h-summary.json).
The paired fresh-retraining run completed all 87 chunks. Its archived summary,
per-chunk metrics, label selections, predictions, source snapshot, and logs are
in [`report/data/fresh-retrain-evidence/`](report/data/fresh-retrain-evidence/).
To independently recalculate the paired summary after preparing the inputs,
run `python -m scripts.verify_published_fresh_results`. The check verifies the
archive hashes, flow identities, paired manual selections, predictions, and
summary against the corrected dataset. It does not rerun model training.

The study is an exploratory amendment, not a blinded pre-registration: earlier
evaluation results had already been inspected. It does not establish statistical
significance across seeds or long-term operational robustness. The SSF wrapper
uses a documented numerically stable mask fallback when upstream masks are
non-finite, and records each fallback. The fresh-retraining baseline uses SSF's
recorded manual selections, a FIFO memory, and no pseudo-labels; it therefore
does not isolate the effect of model reinitialization alone. Details are in the
[experiment design](docs/cicids2017-12h-design.md), [wrapper description](docs/author-ssf-wrapper.md),
[fidelity audit](docs/ssf-fidelity-audit-2026-11-09.md), and
[paired baseline design](docs/paired-fresh-retraining.md).

## Repository layout

- `src/`, `scripts/`, `tests/`: implementations, orchestration and tests.
- `configs/cicids2017-12h.yaml`: the recorded comparison settings.
- `docs/`: data provenance, stream protocol and implementation audits.
- `report/`: completed paper source, reconstructed build inputs, and archived
  experiment evidence. See [paper build notes](report/README.md).
- `data/`, `third_party/`, `results/`: local inputs and outputs, ignored by Git.
- `checkpoints/ssf-seed42-20261108/`: an older paused checkpoint snapshot in
  Git LFS; it is not the completed 12-hour experiment. It contains transformed
  flow features and labels and is not required for a fresh reproduction.

The exact original-author NSL-KDD/UNSW-NB15 reproduction and the other planned
budgets/seeds are not completed. Do not present them as results of `make reproduce`.
