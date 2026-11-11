# Proposed CICIDS2017 experiment with a 12-hour runtime target

**Status: the three-method comparison is complete; paired fresh retraining was
still running when this repository update was prepared.** The original
checkpointed SSF experiment stays paused and its artifacts stay separate.
This is a computationally constrained, exploratory amendment to the existing
protocol, not a reproduction of the paper or the previously registered
200/180-epoch, full-bootstrap-memory experiment. Some earlier evaluation
results have already been inspected, so this should not be represented as a
fully blinded pre-registration. The changes below are motivated by runtime,
not selected by comparing final evaluation scores.

## Research question

On the corrected CICIDS2017 stream, how do a fixed model, experience replay,
and the wrapper using the authors' SSF components perform as network traffic
changes over time, with a 1% incoming manual-label budget?

## Proposed common protocol

- Preserve the existing verified timestamp ordering and **all 87 consecutive
  evaluation chunks**; do not pick favorable days or skip intervening updates.
- Preserve the 411,624-flow labeled chronological bootstrap prefix, its
  410,466 benign/1,158 attack labels, all 82 features, and the bootstrap-fitted
  preprocessor. Report this initial labeling cost separately from the incoming
  label budget.
- Train each method's initial model for **100 epochs** on the full bootstrap;
  use **90 epochs per update** for replay and SSF, batch size 128, the existing
  optimizer and the corrected contrastive loss. These are half the project’s
  previously planned UNSW-derived 200/180 schedule, and are not paper settings.
- Use seed 42 for the first complete comparison. This is a single-seed
  feasibility study, not an estimate of performance variation across seeds.
- Use the same 1% fractional-carry incoming-label ledger for both adaptive
  methods; static obtains no incoming labels. Save pre-update predictions,
  then release selected labels and update only before scoring the next chunk.
  Report actual manual and pseudo-label counts separately.
- Give replay and SSF the same maximum buffer capacity: **35,068 flows**. This
  is motivated by the authors' approximate UNSW code buffer size, but is a
  distinct adaptation to our bootstrap and is not the authors' data split.
  Initially fill it by deterministic stratified sampling without replacement
  from the already labeled bootstrap, preserving its class proportion: 99
  attacks and 34,969 benign flows. Use a dedicated NumPy PCG64 generator seeded
  with 42, sample each class separately, and sort the selected bootstrap
  positions. Save the positions and class counts so both adaptive methods start
  with exactly the same initial memory. Sampling uses only bootstrap labels.
  Record actual buffer size after each update; capacity is an upper bound.
- Replay retains its stated uniform 4,096-example replay sample and FIFO memory
  replacement. SSF uses the separately installed pinned author components via
  the wrapper, with the numerical mask fallback and selection/label-isolation
  changes documented in `author-ssf-wrapper.md`. Record which mask backend was
  used for every chunk and how many pseudo-labels were inserted.
- Save selected flow identities for audit, without making them model features,
  alongside the frozen configuration, source hashes, predictions, label ledger,
  updates, metrics, preprocessing state, and resumable checkpoints. Use new
  output paths and preserve all previous results unchanged.

## Evaluation and interpretation

For each method, report pooled attack precision, recall, F1, false-negative
rate, false-positive rate, and **average precision** on the same complete
1,688,352-flow evaluation stream at the fixed 0.5 threshold. Average precision
is not the same numerical definition as trapezoidal PR-AUC; identify which is
reported. Also report per-day and per-chunk metrics with attack counts, and
retrospective attack-family recall where support permits. Mark recall and FNR
undefined for a chunk with no attacks. Report drift decisions, actual labels,
mask fallbacks, runtime and buffer occupancy. Do not tune thresholds or select
hyperparameters using the evaluation stream.

The first bootstrap contains only FTP-Patator attacks. Conclusions must account
for this limited training diversity, the large initial labeled prefix, the
single seed, completed-flow features, and differences between this wrapper and
the authors' evaluation protocol. The existing full-stream static/replay runs
used an earlier contrastive-loss implementation and different epoch settings;
rerun both baselines under this design before comparing their metrics to new
SSF results. Keep legacy results identified by their original configuration.

## Runtime evidence and go/no-go check

On the RTX 4070, a **synthetic**, untrained-model timing check with checkpoint
writes took 68.91 s for three full-size bootstrap epochs, 21.34 s for a
90-epoch replay update, 201.50 s for a 90-epoch SSF update with no drift and
183.04 s with forced drift. Both SSF timings used a 35,068-flow memory,
20,000-flow chunk, 100 mask steps and the stable mask fallback. The forced
drift case did not happen to produce pseudo-labels. These are not research
results or guarantees about real-data runtime.

Using the slower SSF timing for all 87 chunks and scaling the bootstrap timing
to three 100-epoch fits gives roughly 7.3 hours of modeled work. A 25% margin
raises that to roughly 9.1 hours, before any additional overhead beyond that
margin. Real data, pseudo-label refill, data loading, preprocessing,
evaluation, checkpoint I/O, operating system load and thermal conditions may
change the total. The 12-hour goal remains a target, not a promise.

The sampled-memory protocol is implemented in the runner and configured by
`configs/cicids2017-12h.yaml`. A bounded real-data GPU validation with one
epoch per training stage, one mask step, at most 512 training examples and four
evaluation chunks completed for all three methods. Their initial model weights
and 35,068-flow memory samples matched; the sample contained 99 attacks and
34,969 benign flows. SSF used the stable mask fallback on all four validation
chunks. The validation is not a research result. All five input CSV checksums
were reverified against the local dataset audit before launch.

Run the methods sequentially, validate artifacts and compute matched pooled,
per-day and per-attack-label summaries with:

```powershell
.venv\Scripts\python -u -m scripts.run_12h
```

The default output root is `results/cicids2017/12h-experiment`. A fresh run
requires an empty root. To continue after interruption, use the same command
with `--resume` only after confirming the prior process has stopped; resume
requires unchanged source files, configuration, input metadata, and runtime.
The sequence stops if a method fails, artifacts are incomplete, bootstrap
memory samples differ, or initial models disagree. It saves the code snapshot,
package versions and per-method logs under the output root. The current
implementation does not automatically resume a stopped process.
