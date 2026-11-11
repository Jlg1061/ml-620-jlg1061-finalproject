# SSF adaptation fidelity audit — 2026-11-09

Compared the local CICIDS2017 adaptation against the authors' released UNSW
code at commit `3f0678dc57aa0941840677875917ab6dcb3be8f0`, including
[`ssf.py`](https://github.com/xinchen930/SSF-Strategic-Selection-and-Forgetting/blob/3f0678dc57aa0941840677875917ab6dcb3be8f0/ssf.py)
and [`utils.py`](https://github.com/xinchen930/SSF-Strategic-Selection-and-Forgetting/blob/3f0678dc57aa0941840677875917ab6dcb3be8f0/utils.py).
The authors' files were downloaded solely into ignored `third_party/ssf-audit/`;
they are not included in this repository. This is a component audit, not proof
of complete equivalence or an end-to-end reproduction.

## Corrected divergence: contrastive loss

The released UNSW training loop multiplies the normal-by-normal contrastive
loss matrix by a one-dimensional mask of new normal examples. PyTorch broadcasts
this mask across the **columns**. The prior adaptation averaged each row and
then weighted the **rows**, producing different losses and gradients whenever
the weights and loss matrix were asymmetric. A controlled CPU example produced
losses of 4.85760975 in the authors' code and 5.48893356 in the earlier
adaptation, with maximum absolute gradient difference 4.51360321. The corrected
adaptation matches the authors' loss and gradient on this example.

The earlier adaptation also returned zero when a batch contained exactly one
normal flow. The authors' loss can be nonzero when such a batch also contains
attacks. A controlled example gave 0.24128890 in the authors' code and zero in
the prior adaptation. The revised implementation now agrees on that example.
It deliberately retains a zero loss for *no* normal samples, where the authors'
empty mean is undefined; this is a numerical robustness departure.

## Other comparisons and known differences

- The 82-input encoder/decoder/classifier has the authors' dynamic architecture
  adapted to a different input width. The default UNSW training schedule,
  optimizer, temperature, drift threshold, mask parameters and LwF coefficient
  follow the released configuration.
- In a controlled case with all ten histogram bins populated and identical
  initial random seeds, the old and new optimized masks agreed within
  2.4e-7. This single test does not prove parity for all inputs.
- Empty bins are a material numerical difference: in a controlled sparse-bin
  example, the authors' old-mask optimizer produced four NaN weights whereas
  the adaptation's clamped calculation produced finite weights. The
  adaptation also uses safeguards in the new-mask KL calculation; its masks
  therefore cannot be claimed numerically identical in all cases.
- For pseudo-label refill after drift, the authors rank representative new
  flows then may use random incoming flows to fill remaining slots; the
  adaptation ranks remaining flows by mask score and excludes manually
  selected indices. The authors' random fallback may overlap previously used
  flows. This can change the training buffer even when masks agree.
- The authors use PyTorch's random generator for random selection, whereas
  the adaptation uses a NumPy generator and consumes an uncertainty-ranking
  permutation before SSF selection. Matching seed integers alone does not
  imply identical selected rows. The authors' prediction threshold is `> 0.5`;
  the adaptation uses `>= 0.5`.
- Preprocessing, chronological stream, pre-update evaluation, label budgeting,
  bootstrap, memory size, features and seeds are project-specific protocol
  choices, detailed in `cicids2017-methods.md` and `references/ssf.md`.

## Effect on existing results and checkpoints

The paused checkpointed SSF run used the prior, row-weighted loss. Its 21
completed chunks remain valid records of that earlier implementation, but do
not measure the newly corrected loss. Its saved update records include 20 drift
updates and 814 pseudo-label insertions; the exact effect of each discrepancy
on its metrics has not been measured. The old checkpoint and predictions are
preserved. Since checkpoints record source hashes, the old checkpoint cannot
be resumed against the modified `src/models.py`; continuing it requires the
original committed code, while evaluating the correction requires a fresh run.

The shared contrastive loss was also used by experience replay, so its
completed result reflects the earlier weighting and must not be described as
the result of the revised implementation. Static bootstrap had no new-sample
weights, so the row-versus-column error does not apply to it; the singleton
normal edge case is a separate qualification. Existing artifacts were not
rerun or overwritten. Any new comparison should label implementation versions
and use a consistent predeclared experimental protocol.

The controlled direct comparison is recorded locally in ignored
`results/cicids2017/audit_author_parity.py`. Regression tests are in
`tests/test_ssf_components.py`; existing resume tests use small synthetic data.
These tests do not establish end-to-end equivalence with the original paper.
