# Authors' SSF components on the chronological stream

`src.author_ssf_run` provides a separate SSF backend for the CICIDS2017
controller. It imports the authors' **unmodified** `utils.py` from an ignored
local directory after verifying both upstream files against their SHA-256
hashes and revision `3f0678dc57aa0941840677875917ab6dcb3be8f0`. The project
does not redistribute those source files. The authors did not supply a license;
check the repository's terms before redistributing the source.

The wrapper calls the authors' `AE_classifier`, `InfoNCELoss`, `detect_drift`,
`optimize_old_mask`, and `optimize_new_mask` directly. The chronological
controller owns the train/evaluation loop, the bootstrap-fitted preprocessor,
stream order, budget and checkpoints. Its SSF selection/memory adapter returns
actual incoming-flow indices **before** the controller releases the requested
labels. The authors' selection helpers take the full target vector and return
some indices relative to a filtered subset, so those helpers cannot be used
unchanged for this label-isolation protocol.

This is an adaptation, not an unchanged invocation of the original `ssf.py`
or an exact reproduction of the paper. It retains the following documented
differences:

- The flow features, dataset, bootstrap, buffer size, seed, preprocessing,
  chronological stream, label accounting, and pre-update prediction policy
  are the project's CICIDS2017 protocol.
- If either upstream optimized mask is non-finite, the wrapper restores the
  pre-mask RNG state and uses the existing numerically stable local mask
  implementation. `updates.jsonl` records `mask_backend` as `author` or
  `stable_fallback` for each completed chunk. The fallback is not identical
  to the original math on zero-probability histogram bins. In the four-chunk,
  one-step GPU smoke test on this machine, all four chunks required it.
- Pseudo-label refill follows the upstream representative-first/random-fallback
  policy, but excludes previously selected incoming positions to avoid adding
  duplicate rows. The upstream fallback can select an already-used position.
- For a batch with no normal flows, the wrapper returns zero contrastive loss
  instead of the upstream undefined empty mean. The project retains its fixed
  `>= 0.5` threshold; the authors use `> 0.5`.

The supplied author files currently reside at `third_party/ssf-audit/ssf.py`
and `third_party/ssf-audit/utils.py`. On a new machine, obtain those two raw
files from the pinned revision linked in `references/ssf.md`, preserving their
bytes, and pass their directory with `--author-dir`. The backend refuses missing
or altered files. It records the source and wrapper hashes with run status and
checkpoints. The external files are ignored by Git.

From the repository root on Windows, the bounded GPU implementation check is:

```powershell
.venv\Scripts\python -m src.author_ssf_run --smoke --device cuda --output-dir results\cicids2017\author-wrapper-validation
```

That smoke run is not a research result: it uses one bootstrap epoch, one update
epoch, one mask step, and at most 512 training examples. Use a new output root
if it has already been run. For the registered full configuration, start a
separate run with:

```powershell
.venv\Scripts\python -m src.author_ssf_run --device cuda --budget 0.01 --seed 42
```

Its default root is `results/cicids2017/author-components`; it is automatically
checkpointed. Add `--resume` to the identical command after an interruption.
Resume requires unchanged source files, settings, input data metadata, software,
and GPU model. Output directories must be empty for a fresh run. The old
SSF checkpoint is a different backend and is not compatible with this run.
The wrapper has not been run on the full stream, and the original paper's
NSL-KDD/UNSW-NB15 reproduction remains a separate, unfinished task.
