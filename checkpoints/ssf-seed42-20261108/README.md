# SSF checkpoint snapshot, November 8, 2026

This is a frozen copy of the corrected chronological SSF run: 1% budget,
seed 42, eight completed evaluation chunks and epoch 14 of the `tue-010`
update. `checkpoint.pt` is stored with Git LFS and includes transformed flow
features and labels. The saved predictions include the already-scored
`tue-010` chunk, whose update was not complete. `run-status.json` is stale:
the process was stopped after the snapshot's last checkpoint.

The snapshot is separate from the live, ignored output directory. To restore it
on this machine, with no run active, copy its contents into
`results/cicids2017/checkpointed/chronological/ssf/budget-0.01/seed-42/` and
run the resume command in `docs/handoff-runbook.md`. Preserve any newer live
checkpoint first. Git LFS must download the actual checkpoint, not just its
pointer. Checkpoints use Python pickle; load only trusted files.

Resume validates the exact run code, configuration and chunk manifest,
software versions, GPU model, and input CSV sizes and modification times.
It also requires the original dataset files at the configured path. The saved
metadata therefore does not guarantee portability to a new machine or dataset
copy, even if its contents are identical. The results and dataset are otherwise
ignored by Git. `environment-windows-cuda.txt` records the installed packages.
