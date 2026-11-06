# CICIDS2017 chronological smoke test

Completed 2026-11-06 using CPU-only PyTorch 1.13.1, Python 3.11.2, the
verified corrected CICIDS2017 files, and seed 42. This is an implementation
check, not an experiment result.

## Bounded inputs

The smoke run used the full permitted 411,624-flow bootstrap prefix to fit the
preprocessor, then the final 4,096 bootstrap rows as the deliberately bounded
model/memory input. It scored these four consecutive post-bootstrap chunks:

| Chunk | Rows | Attacks | Purpose |
|---|---:|---:|---|
| `tue-002` | 20,000 | 1,058 | Attack-containing chunk |
| `tue-003` | 20,000 | 1,224 | Chronological continuation |
| `tue-004` | 20,000 | 544 | Chronological continuation |
| `tue-005` | 20,000 | 0 | Benign-only chunk |

For speed it used one bootstrap epoch, one update epoch, a 512-example maximum
training set, one strategic-mask optimization step, and a 4,096-entry memory.
Those are smoke-only overrides; final settings remain the pre-registered
200/180 epochs, 100 mask steps, and full bootstrap-size memory.

## Checks and inspection

Static, experience replay, and SSF each completed all four chunks. Their
ignored local artifacts are under `results/cicids2017/smoke/<method>/`:
pre-update prediction CSVs, `label_usage.jsonl`, `updates.jsonl`,
`metrics.jsonl`, and saved preprocessor state.

Manual inspection and assertions confirmed:

- Every method wrote four prediction files containing identity, score, and
  prediction fields—but no `Label` field—before its update log was written.
- Static requested and received zero labels. Replay and SSF each received 200
  manual labels per 20,000-flow chunk at the 1% rate (800 total), never above
  their allowance.
- Manual arrivals equal requests; pseudo-label counts are separate. This run
  logged zero pseudo-labels because its bounded SSF memory did not free an
  additional position after each drift update.
- Replay and SSF memory stayed at exactly 4,096 entries. The controller checks
  capacity on every update and stops a bounded run after its last requested
  chunk, so it does not parse later chunks.

Run the installed project command to regenerate it:

```bash
make smoke
```

Inspect the artifacts again before any full run; the smoke outputs are ignored
and intentionally not reported as final metrics.
