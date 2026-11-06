# SSF reproduction results

This is the immutable record for the authors’ protocol. It must not be replaced by the later CICIDS2017
extension.

## Environment status

| Item | Status |
|---|---|
| Author source | Pinned to `3f0678dc57aa0941840677875917ab6dcb3be8f0`; unmodified |
| Author processed inputs | Four CSV SHA-256 values verified; see [source record](references/ssf.md) |
| Python/dependencies | Python 3.11.2; the exact five listed package pins plus undocumented `matplotlib==3.7.5` |
| GPU/CUDA runtime | Blocked: host has no NVIDIA driver or GPU (`torch.cuda.is_available() == False`) |
| Source integrity | No tracked author files were changed; Python generated an untracked `__pycache__/` directory |
| Exact paper runs | Deferred to a CUDA-capable host. NSL’s `evaluate()` hard-codes CUDA even after model selection falls back to CPU. The script also hard-codes five seeds, so it cannot run one seed unchanged. |

## Preflight execution

The preflight invokes unmodified `ssf.py` with `--epochs 0 --epoch_1 0` only to validate inputs and expose
runtime blockers quickly. It is **not** a reported reproduction run and does not use the paper hyperparameters.
The command, full output, environment freeze, and runtime report are stored as ignored local artifacts under
`artifacts/ssf-author/preflight/`.

| Dataset | Command source | Result | Runtime | Metrics |
|---|---|---|---:|---|
| NSL-KDD | `scripts/run_author_ssf.sh nsl --epochs 0 --epoch_1 0` | Loaded both verified inputs, then failed in `evaluate()` while requesting CUDA | 4.566 s | None |
| UNSW-NB15 | `scripts/run_author_ssf.sh unsw --epochs 0 --epoch_1 0` | Loaded both verified inputs and completed the code’s hard-coded five seeds on CPU | 59.492 s | Present in log but invalid: no initial or online training occurred |

The UNSW preflight confirms the reported 175,341/82,332 input shapes and computes a code-derived memory size
of 35,068. It must not be compared with Table I: with all training epochs set to zero, its final values are
random-initialization behavior, not SSF performance.

## Paper comparison

No reproduction metric is available yet, so a match classification would be misleading.

| Dataset | Paper accuracy | Paper F1 | Reproduced accuracy | Reproduced F1 | Classification |
|---|---:|---:|---:|---:|---|
| NSL-KDD | 90.50% | 91.90% | — | — | Blocked before evaluation: no CUDA device |
| UNSW-NB15 | 90.27% | 91.40% | — | — | Exact paper command deferred; zero-epoch preflight is deliberately excluded |

## Required next environment

Use a CUDA-capable host that can run the authors’ declared PyTorch 1.13.1/CUDA 11.7 stack. Then execute the
README’s supplied commands without changing source, archive stdout/stderr and timing output, extract per-seed
metrics, and only then compare their five-seed means against Table I. Do not claim one-seed results from the
authors’ code: it unconditionally iterates five seeds and exposes no seed-count option.

