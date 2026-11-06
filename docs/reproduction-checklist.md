# SSF reproduction checklist

This checklist targets the exact authors’ protocol first. The later CICIDS2017 chronological extension must
be kept separate because the SSF paper’s stream is randomly constructed rather than chronological. Source and
code details are recorded in [references/ssf.md](references/ssf.md).

## Published targets

Table I reports percentages averaged over five consecutive runs.

| Dataset | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| NSL-KDD | 90.50 | 89.22 | 94.79 | 91.90 |
| UNSW-NB15 | 90.27 | 89.06 | 93.89 | 91.40 |

These are the primary numeric reproduction targets. The paper does not report standard deviations,
confidence intervals, per-seed values, tolerances, per-chunk values, PR-AUC, or false-negative rate.

## Shared protocol

- [ ] Pin the authors’ code to commit `3f0678dc57aa0941840677875917ab6dcb3be8f0`.
- [ ] Record that no license or tagged release is supplied; do not redistribute code or processed data without
  permission.
- [ ] Recreate the documented Ubuntu 20.04 / CUDA 11.7 / PyTorch 1.13.1 environment, or record every
  deviation (Python, GPU, CUDA, cuDNN, PyTorch, NumPy, SciPy, pandas, scikit-learn).
- [ ] Verify all four bundled CSV hashes against the source record before running.
- [ ] Use seeds 5011, 5012, 5013, 5014, and 5015 and aggregate by arithmetic mean.
- [ ] Note that the released script has no one-seed control; unchanged execution always iterates all five seeds.
- [ ] Preserve the authors’ random, non-stratified 20% initial split and shuffled stream for the exact
  reproduction; do not call this chronological.
- [ ] Preserve code behavior that predicts a chunk only after its labels have been sampled and its update has
  completed, then excludes manually labeled points from final scoring.
- [ ] Capture stdout and add machine-readable per-seed and aggregate metric records without changing model
  behavior.
- [ ] Compare the reproduced mean accuracy, precision, recall, and F1 with Table I and report absolute
  percentage-point differences.

## NSL-KDD

- [ ] Dataset version: authors’ processed `PKDDTrain+.csv` and `PKDDTest+.csv`, evidently derived from the
  standard NSL-KDD `KDDTrain+`/`KDDTest+` split. Exact upstream URL, archive version, and preprocessing script
  are **not supplied**.
- [ ] Split sizes: 125,973 official training rows and 22,544 official test rows.
- [ ] Feature/target form: 121 processed features; `normal` = 0, every attack class = 1.
- [ ] Initial labeled memory: 20% random, non-stratified subset of official training data; paper/code size
  25,194.
- [ ] Incoming stream: remaining 80% of official training data followed by a separately shuffled official
  test set.
- [ ] Update interval: **5,000 samples — verified in paper and README command**.
- [ ] Manual-label budget: **50 samples per full update = 1% of 5,000**. Decide and record how the final short
  chunk is interpreted: code still requests up to 50, so its fraction is not necessarily 1%.
- [ ] Model: `[121, 64, 32, 64, 121]` autoencoder, InfoNCE-style loss, Gaussian-density detector on decoder
  cosine similarity.
- [ ] Initial/online epochs: 200 / 20; mask learning rates old/new: 100 / 8; new-sample weight: 3.
- [ ] Primary targets: 90.50 accuracy, 89.22 precision, 94.79 recall, 91.90 F1.

## UNSW-NB15

- [ ] Dataset version: authors’ processed `UNSWTrain.csv` and `UNSWTest.csv`, matching the standard
  UNSW-NB15 training/testing row counts. Exact upstream URL, archive version, and preprocessing script are
  **not supplied**.
- [ ] Split sizes: 175,341 official training rows and 82,332 official test rows.
- [ ] Feature/target form: 196 processed features and existing binary `label`.
- [ ] Initial labeled memory: 20% random, non-stratified subset of official training data.
- [ ] Resolve and report the initial-size conflict: the paper prints **38,068**, but 20% of 175,341 is
  35,068.2 and the code’s split/memory calculation yields approximately **35,068**. Exact-code reproduction
  should use the code-derived size; 38,068 should be treated as a likely paper typo unless the authors clarify.
- [ ] Incoming stream: remaining 80% of official training data followed by a separately shuffled official
  test set.
- [ ] Update interval: **20,000 samples — verified in paper and README command**.
- [ ] Manual-label budget: **200 samples per full update = 1% of 20,000**. Decide and record how the final
  short chunk is interpreted: code still requests up to 200.
- [ ] Model: `[196, 128, 64, 128, 196, 1]` encoder/decoder/classifier, InfoNCE-style plus binary
  cross-entropy loss, sigmoid threshold 0.5.
- [ ] Initial/online epochs: 200 / 180; mask learning rates old/new: 24 / 50; new-sample weight: 60.
- [ ] Primary targets: 90.27 accuracy, 89.06 precision, 93.89 recall, 91.40 F1.

## Ambiguities and unavailable artifacts

- [ ] Ask the authors which Python version and exact CUDA/PyTorch build produced Table I.
- [ ] Ask for the preprocessing scripts, raw dataset URLs/versions, categorical vocabulary, and clarification
  of why the code fits MinMax scaling independently on full train and test splits.
- [ ] Ask whether the intended UNSW initial buffer is 35,068 or the paper’s 38,068.
- [ ] Ask whether the 1% budget should be recomputed for a final short chunk or remain fixed at 50/200.
- [ ] Ask whether the paper’s gamma applies to all incoming samples, while the code weights only particular
  manually labeled/new loss terms and does not mark pseudo-labeled additions as new.
- [ ] Ask whether final evaluation intentionally excludes manually labeled official-test points and whether
  predictions are intentionally post-update on the same chunk.
- [ ] Ask for per-seed Table I results, aggregation scripts, and acceptable reproduction tolerance.
- [ ] Ask for the exact baseline implementations/configurations; only SSF is present in the released
  repository, so Table I baseline reproduction is not currently possible from this artifact alone.
- [ ] Ask the authors to state a software license and the redistribution terms for bundled processed datasets.

