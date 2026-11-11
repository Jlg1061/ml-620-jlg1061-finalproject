# CICIDS2017 core-run status

**Historical record:** This predates the completed 100/90-epoch,
35,068-memory comparison. See [the current workflow](reproduce.md) and
the [completed summary](../report/data/cicids2017-12h-summary.json).

Last updated: 2026-11-06.

The pre-registered core milestone is **not complete**. No accuracy, F1, or
continual-learning comparison should be reported from this attempt.

## Attempted run

| Field | Value |
|---|---|
| Method | Static (the first required core method) |
| Seed | 42 |
| Incoming-label budget | 1% (static correctly requests no post-bootstrap labels) |
| Device | CPU; CUDA unavailable |
| Bootstrap rows | 411,624 labeled flows |
| Bootstrap schedule | 200 epochs, batch size 128, SGD learning rate 0.001 |
| Start | 2026-11-06T21:28:07Z |
| Stop | 2026-11-06T21:51:43Z |
| Elapsed | approximately 23.6 minutes |
| Outcome | Interrupted during initial bootstrap fitting before the first evaluation chunk |

The run used `config.yaml` without any training, feature, ordering, or label
budget overrides. The host was CPU-only (`torch.cuda.is_available() == False`).
At interruption it had saved the exact config, frozen chunk manifest, and
bootstrap-fitted preprocessor, but had produced no prediction CSVs, manual-label
ledger, update log, metric log, or comparable performance value.

The generated local status artifact is
`results/cicids2017/chronological/static/budget-0.01/seed-42/run-status.json`.
It is marked `interrupted`, not `completed` or `failed`, because the terminal
sent the controlled interrupt before Python could finalize its normal exception
record.

## Consequence for the experiment matrix

Replay, SSF, the additional seeds, the 0.1% and 5% budgets, and the random
reference have **not** been launched. Doing so would violate the specified
order of validating one complete 1%-budget core run first, and it would not
make the incomplete static result comparable. A later full run needs adequate
compute or an explicitly revised, preregistered training schedule; a smoke-test
setting must not be substituted for this milestone.
