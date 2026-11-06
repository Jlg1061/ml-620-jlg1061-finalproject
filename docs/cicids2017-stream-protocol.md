# CICIDS2017 chronological stream and label-delay protocol

This specification freezes the executable chronological protocol before any
method is evaluated. It applies to the corrected, timestamped CICIDS2017
release selected in [the dataset audit](cicids2017-experiment.md), not to a
CSV distribution whose timestamps cannot be verified.

## Build the stream

Run the deterministic manifest builder after placing the verified release at
the documented ignored data path:

```bash
python scripts/build_cicids2017_stream.py \
  data/cicids2017/engelen2022/extracted \
  --audit-csv docs/cicids2017-chunk-audit.csv \
  --summary-json results/cicids2017/stream-summary.json
```

`Timestamp` is parsed strictly as `%Y-%m-%d %H:%M:%S.%f` and localized to
UTC, the release's documented timezone. A parse failure, a nonexistent or
ambiguous local time, or a value falling outside the calendar day named by its
source file is an error. The source CSVs are unsorted, so the builder performs
one stable global sort using this frozen total order:

```text
(timestamp_utc, source_file, original_row_order)
```

`source_file` uses the fixed order `monday.csv` through `friday.csv`; the
original zero-based CSV row is used only to break an exact timestamp tie in
the same source. Neither field is a feature or a chronological observation in
its own right. The date check makes the resulting global order monotone across
the five daily files.

The sorted flows are chunked independently within each day, with at most
20,000 flows per chunk. The smaller final chunk of a day is retained; chunks
are never filled using the next day. The generated
[chunk audit](cicids2017-chunk-audit.csv) has 108 chunks and 2,099,976 rows.
For each chunk it records UTC start/end times, source, row count, benign and
attack counts, attack-family counts, and the raw attack-label counts. It is an
audit artifact: all of its label-derived fields are retrospective only.

## Frozen supervised bootstrap

The bootstrap starts at the first Monday flow and remains consecutive through
the first **full** 20,000-flow chunk whose labels contain at least 100 attack
flows. This is a one-time, explicitly labeled calibration prefix. The rule is
evaluated only while creating the prefix; it does not give later selection,
training, or prediction code access to a chunk's hidden labels.

The first qualifying chunk is `tue-001`: it has 1,157 attacks (and 18,843
benign flows). Consequently, the frozen bootstrap includes all Monday chunks,
Monday's 11,624-flow end chunk, `tue-000`, and `tue-001`.

| Bootstrap property | Value |
|---|---:|
| Endpoint | `tue-001`, 2017-07-04 12:37:07.706013 UTC |
| Labeled calibration cost | 411,624 flows (19.601% of this release) |
| Benign / attack | 410,466 / 1,158 |
| Attack family | `FTP-Patator`: 1,158 |
| Raw attack labels | `FTP-Patator`: 1,146; `FTP-Patator - Attempted`: 12 |
| First scored evaluation chunk | `tue-002`, 2017-07-04 12:37:07.768109 UTC |
| Remaining evaluation stream | 87 chunks, 1,688,352 flows |

This is a large initial labeling cost, but it is the direct consequence of a
consecutive prefix when Monday is benign-only; it is not silently reduced or
charged against the 0.1%, 1%, or 5% incoming-label budgets. The prefix has
well over the stipulated 100 attacks, so no data-driven revision is made. The
chosen model must still be fit successfully on this prefix as a pre-evaluation
feasibility check. If it cannot train reliably, the project will document a
protocol amendment before scoring `tue-002`; it will not select a different
boundary after inspecting later evaluation results.

## Manual-label budget ledger

For every post-bootstrap chunk with `n` flows, each replay or SSF run at rate
`b ∈ {0.001, 0.01, 0.05}` computes its selectable manual-label allowance as:

```text
entitlement_t = fractional_carry_in + b × n
allowance_t   = floor(entitlement_t)
fractional_carry_out = entitlement_t − allowance_t
```

The carry starts at zero for each `(method, budget, seed)` run and contains
only a fractional remainder. It prevents a small chunk from repeatedly losing
its fraction of a label. A selector may request from zero through
`allowance_t` labels. Any unrequested **whole** labels expire at that chunk's
end; they cannot increase the next chunk's allowance. The chunk-level delay
means every request is logged as an arrival before the next chunk is scored.

Static runs have no post-bootstrap update path and request no manual labels.
Their ledger logs the same nominal rate calculation as a disabled static
allowance, while `manual_allowance`, requests, arrivals, and pseudo-labels are
all zero. Replay and SSF receive the same selectable maximum in the same
chunk. SSF may request fewer—or zero—when its pre-registered published trigger
does not fire; that expired allowance is not reallocated.

Each run writes `label_usage.jsonl` under its ignored result directory. Every
line logs the chunk size; fractional carry in/out; nominal and selectable
allowances; manual requests, arrivals, and expired allowance; pseudo-labels;
and cumulative versions of those counts. Manual labels and pseudo-labels are
separate fields. Results must report actual manual and pseudo-label use, not
only the common maximum budget.

## Fixed bootstrap-only preprocessing

All transformation state is fit once on the labeled bootstrap prefix and saved
as `preprocessor.joblib` with a JSON metadata sidecar in each run directory.
The fitted state includes the 82 declared model columns, numeric medians and
scaling parameters, categorical imputation and one-hot vocabulary (if a
feature is categorical), and the fact that feature selection is disabled.
It is then applied unchanged to every later chunk.

Before either fitting or applying the transformer, `+∞` and `−∞` in numeric
features become missing values. Numeric missing values use bootstrap-fitted
median imputation and bootstrap-fitted standardization. Categorical missing
values use bootstrap-fitted most-frequent imputation; unknown future categories
are ignored by the fixed one-hot encoder. No fitting operation may read a
future chunk, all five days, or retrospective labels. The transformer rejects
missing or undeclared feature columns rather than silently changing the model
schema.

This initial protocol has no adaptive preprocessing. If an SSF adaptation
requires a transform update, that change must be separately specified and
logged before evaluation, and it may use only observations and delayed labels
available at that update point.

## Per-chunk test-then-update contract

For every non-bootstrap chunk `t`, the following order is mandatory:

1. Start with only preprocessing, model, replay/memory, and random-generator
   state carried from the bootstrap and earlier chunks.
2. Transform and score every flow in `t` with that state. Save an immutable
   prediction and continuous score for each flow before selection or update.
3. Use the method's pre-registered permitted selector to request the
   budgeted manual labels. It may use the chunk features, saved model outputs,
   permitted prior state, and its seed, but never the hidden true label, raw
   attack family, or a label-derived audit field for a chunk-`t` flow.
4. Treat the requested labels as arriving after all of chunk `t` was scored
   and before `t + 1`. Only then may a method apply its allowed pseudo-labels,
   alter memory, or update its model. The initial preprocessing state remains
   fixed; an adaptive transform is prohibited unless a later protocol
   amendment defines its past-only update rule.
5. Use that resulting state to score `t + 1`.

Thus no label from a chunk improves that chunk's own predictions. The static
baseline keeps its bootstrap-fitted model and preprocessing fixed; a replay or
SSF method may update only in step 4 according to its pre-registered rule.
If a method has no legitimate update for a received label, it must record that
fact rather than using it to tune the same chunk.

The full labels remain in an evaluator-only view. The metrics job joins them
to the already-saved prediction artifacts after scoring, and may use attack
families only for retrospective reporting. Training, pseudo-labeling, memory,
and selection interfaces must not receive that view. This is a chunk-level
label-delay assumption for the experiment, not a claim about real analyst
response latency.

The concrete shared model, static/replay/SSF rules, random-split reference,
and smoke-test result are recorded in [the methods specification](cicids2017-methods.md)
and [smoke-test record](cicids2017-smoke-test.md).
