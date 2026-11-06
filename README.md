# CSEC 620 Final Project — Continual Learning for Intrusion Detection

This repository evaluates continual learning for network intrusion detection under chronological concept
drift. It will reproduce Strategic Selection and Forgetting (SSF) on NSL-KDD and UNSW-NB15, then compare
static training, experience replay, and SSF on a chronological CICIDS2017 stream.

## Research questions

1. Can the published SSF accuracy and F1 results be reproduced on NSL-KDD and UNSW-NB15?
2. How much does CICIDS2017 performance change under chronological rather than stratified random splits?
3. Under limited labels, does SSF outperform a static detector and experience replay?

The planned label budgets are 0.1%, 1%, and 5%. Evaluation will include attack precision, recall, F1,
false-negative rate, PR-AUC, and per-chunk performance across multiple seeds.

## Quick start

```bash
make setup
make test
.venv/bin/python -m src.run --mode smoke --budget 0.01
```

The smoke command validates chronological ordering, delayed labels, fixed preprocessing, and method artifacts
on a bounded subset. Full experiment commands are intentionally separate from it because their pre-registered
200/180-epoch training schedule is substantially more expensive.

Moving the project to another machine? Follow the [handoff runbook](docs/handoff-runbook.md).

## Repository layout

```text
├── config.yaml          # experiment settings and reproducibility controls
├── Makefile             # setup, test, lint, and reproduction commands
├── requirements.txt     # Python dependencies
├── src/                 # data, model, continual-learning, and evaluation code
├── tests/               # automated tests and small synthetic fixtures
├── data/                # untracked datasets; provenance documented in data/README.md
├── results/             # regenerated experiment outputs
├── report/              # final report source, figures, and PDF
└── .github/workflows/   # continuous integration
```

## Reproducibility rules

- Preserve chronological order before constructing the CICIDS2017 stream.
- Fit preprocessing and select hyperparameters using training data only.
- Keep features, preprocessing, model settings, and seeds fixed when comparing random and chronological splits.
- Store datasets outside Git and record their source, version, retrieval date, and checksum in `data/README.md`.
- Generate report values and figures from tracked configuration and regenerated result files.

## Project status

Repository scaffolding and the SSF paper/code audit are complete. See the
[SSF source record](docs/references/ssf.md), [reproduction checklist](docs/reproduction-checklist.md), and
[reproduction results](docs/reproduction-results.md). The planned CICIDS2017 experiment and completed data audit
are documented in [docs/cicids2017-experiment.md](docs/cicids2017-experiment.md). Its deterministic 20,000-flow
chunk manifest, labeled bootstrap boundary, and test-then-update label-delay contract are in
[docs/cicids2017-stream-protocol.md](docs/cicids2017-stream-protocol.md). The repository also contains tested
components for fractional manual-label accounting and preprocessing fitted only on the bootstrap prefix.
The shared static, replay, SSF-adaptation, random-reference, and smoke-test setup is documented in
[docs/cicids2017-methods.md](docs/cicids2017-methods.md).

