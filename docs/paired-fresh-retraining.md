# Paired fresh-retraining baseline

This is a new chronological baseline for the completed 12-hour CICIDS2017
comparison. It asks how a freshly initialized model trained after every chunk
performs when it receives the **same manually labeled flow identities** as the
completed SSF run and has the same 35,068-flow memory capacity. It is not a
standalone labeling policy: the selected indices come from SSF's recorded
selection decisions, which depended on SSF's own prior state. Results should be
called a *paired-selection* or *SSF-selected-label* baseline.

The baseline uses the same 411,624-flow labeled prefix and the same seed-42
stratified 35,068-flow initial sample as the completed SSF run. It trains the
initial model for 100 epochs and verifies the resulting parameters and memory
sample against the SSF run before scoring the first chunk. Each of the 87
chunks is scored before releasing its labels. After scoring, the controller
checks the SSF-selected source positions and 1% budget, releases precisely
those labels, evicts oldest memory entries by FIFO, and adds the new manually
labeled rows. It initializes a new model from scratch, using a deterministic
chunk-specific seed, and trains on the full current memory for 90 epochs.
It uses the same backbone and corrected contrastive/classification loss family,
including the configured weight for the newly labeled samples. The model is
then used for the next chunk. It uses no SSF-style drift detector, strategic
forgetting, pseudo-labels, or distillation.

The methods therefore have the same incoming **manual labels** and maximum
memory capacity, but not necessarily the same actual memory contents. SSF
uses different retention rules and added pseudo-labels in its completed run;
this baseline uses manually labeled data and FIFO. A difference in metrics
cannot isolate the effect of continuing weights versus resetting them, or
the individual effects of SSF selection, forgetting, and pseudo-labeling.
The existing SSF artifacts do not contain enough information to reconstruct
an identical training buffer at every update.

The new run saves the source selection files and hashes, per-chunk selected
identities, label ledger, model seed, predictions, model checkpoints and
configuration separately under `results/cicids2017/fresh-retrain/`. It validates
the saved SSF selection identities against each actual chunk before accessing
the selected labels. The reference 12-hour results are not modified.

On Windows, after the tests and smoke check, the full GPU experiment is:

```powershell
.venv\Scripts\python -u -m scripts.run_fresh_retrain
```

The orchestrator validates the completed output and writes a matched pooled,
daily and attack-family summary. After an interruption, first confirm no old
process is running, then use the same command with `--resume`. Checkpoints
require the same code, environment, data metadata and reference selections.
The 90-epoch full-memory training is substantially more expensive than the
4,096-example replay update, so it may run for several hours.
