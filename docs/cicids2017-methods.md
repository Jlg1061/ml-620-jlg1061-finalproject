# CICIDS2017 methods and controlled comparisons

This document freezes the common learning configuration before final
chronological evaluation. The implementation is a clean-room adaptation of
the behavior audited at authors' SSF commit
`3f0678dc57aa0941840677875917ab6dcb3be8f0`; no author source is copied into
this repository because that repository supplies no license.

The November 9 component audit found and corrected a contrastive-loss weighting
divergence after the existing runs were made. See
[the fidelity audit](ssf-fidelity-audit-2026-11-09.md) for the version-specific
impact, remaining differences, and checkpoint compatibility.
The separately selectable [author-components wrapper](author-ssf-wrapper.md)
uses verified upstream functions and writes results to a distinct directory.

## Shared backbone and training state

All chronological methods receive the same 82 completed-flow features, the
same bootstrap prefix, fixed bootstrap-fitted preprocessor, model seed,
prediction threshold, and optimizer. The backbone is the authors' UNSW
encoder/decoder/classifier generalized to 82 inputs:

```text
82 → 32 → 16 → 32 → 82 → 1 sigmoid
```

It retains SGD learning rate 0.001, batch size 128, InfoNCE temperature 0.02,
sigmoid threshold 0.5, and the authors' UNSW initial/update epoch settings of
200/180. No setting may be selected on final evaluation chunks. These values
come from the source configuration; any later change must be justified by a
bootstrap-only or earlier held-out validation record. The common configuration
is in `config.yaml` and every run saves a preprocessor state, prediction files,
manual-label ledger, per-chunk update log, and metrics log.

## Methods

### Static

The static detector trains once on the entire labeled bootstrap prefix. It
scores every later chunk with unchanged model and preprocessing state and
requests no incoming labels. It is run once per seed, rather than being
presented as a different label-budget condition.

### Experience replay

Replay uses the common backbone and a fixed memory capacity equal to the full
bootstrap size. At each update it selects the most uncertain allowed flows
(smallest distance between the pre-update probability and 0.5), obtains only
those labels after scoring, uniformly samples up to 4,096 current memory
entries without replacement, and trains on that sample plus the new manually
labeled entries. It then evicts the oldest entries first (FIFO) and inserts
the manual entries. This policy is deliberately simple, deterministic given a
seed, and fixed before final results. The update log records memory label and
provenance composition, training example count, and elapsed update time.

### SSF adaptation

SSF retains the released UNSW-style backbone, two-sample KS drift test
(`p < 0.05`), 10-bin old/new strategic-mask objectives, 100 SGD mask steps,
representative threshold 0.5, fixed bootstrap-size memory, and pseudo-label
refill behavior. Drift and masks consume only model scores from the existing
memory and current already-scored chunk. They never consume current hidden
labels or later chunks.

The necessary chronological changes are explicit:

1. The authors score a chunk after updating on labels selected from that same
   chunk. This extension saves its score and binary prediction first, then
   requests labels, then updates only for the following chunk.
2. The available manual count is the fractional-carry ledger allowance. SSF
   ranks representative flows first and can request fewer only when its
   permitted trigger/policy returns fewer; it cannot exceed the allowance.
3. When drift frees memory positions, pseudo-labels come from the saved
   pre-update score threshold, never from ground truth. Manual and pseudo
   labels are counted separately.
4. The authors' data-specific source preprocessing and 196-feature input are
   replaced by the separately documented fixed CICIDS2017 preprocessor and
   82-feature input. This is an extension, not an exact paper reproduction.

The code preserves the authors' short-window rule: a chunk shorter than
20,000 flows does not declare drift. Its strategic-mask implementation follows
the documented score-only objectives; it is not a licensed copy of the
authors' code.

## Static random-split reference

`run_random_static_reference` creates a separate descriptive comparison. It
uses one stratified random split with seed 42, training exactly 411,624 flows
(the chronological bootstrap size) and testing the remaining 1,688,352.
It uses the same feature definitions, backbone, optimizer, epochs, threshold,
and static-only behavior. Its preprocessor is fit only on the random training
partition and saved independently.

This reference can train on traffic from later periods, so it is potentially
optimistic and must never be included in the continual-learning label-budget
comparison. It also changes training class and attack-family composition, so
it is descriptive rather than a pure temporal-ordering ablation.

## Smoke test

The smoke command runs static, replay, and SSF over chronological chunks
`tue-002` through `tue-005`. `tue-002` has attacks and `tue-005` has none.
For CPU practicality only, it trains models on the final 4,096 chronologically
ordered bootstrap rows, caps each fit to 512 examples, and uses one bootstrap
epoch, one update epoch, and one mask step. Preprocessing is still fit on the
complete permitted bootstrap prefix. These overrides are confined to the
`results/cicids2017/smoke/` artifacts and are not final-evaluation settings.

The test checks that predictions are written before update calls, label usage
does not exceed the ledger allowance, memory never exceeds its configured
smoke capacity, and update logs contain no future chunks. Inspect its JSONL
logs and prediction CSVs before launching a full run.
