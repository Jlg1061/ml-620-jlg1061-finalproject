# SSF source record and implementation audit

Last verified: 2026-11-06.

## Primary sources

- Paper: Xinchen Zhang et al., “Continual Learning with Strategic Selection and Forgetting for Network
  Intrusion Detection,” *IEEE INFOCOM 2025*, pp. 1–10,
  [DOI 10.1109/INFOCOM55648.2025.11044615](https://doi.org/10.1109/INFOCOM55648.2025.11044615).
- Open preprint version: [arXiv:2412.16264v4](https://arxiv.org/abs/2412.16264), dated 2025-07-02.
- Authors’ implementation:
  [xinchen930/SSF-Strategic-Selection-and-Forgetting](https://github.com/xinchen930/SSF-Strategic-Selection-and-Forgetting).
- Inspected revision: commit `3f0678dc57aa0941840677875917ab6dcb3be8f0` on `main`, committed
  2025-08-28. The repository has no tags or GitHub releases at the inspected revision.
- License: **not supplied**. No `LICENSE`, `COPYING`, or source-file license notice exists. Treat the code and
  bundled processed datasets as all-rights-reserved unless the authors clarify otherwise. For that reason,
  this project records the immutable revision but does not vendor or redistribute the authors’ files.

Retrieve the inspected implementation without copying it into this repository:

```bash
git clone https://github.com/xinchen930/SSF-Strategic-Selection-and-Forgetting.git
cd SSF-Strategic-Selection-and-Forgetting
git checkout 3f0678dc57aa0941840677875917ab6dcb3be8f0
```

## Authors’ environment and installation

The README reports Ubuntu 20.04, an NVIDIA RTX 3090, CUDA 11.7, Anaconda3, and PyTorch 1.13.1. It gives
only this installation command:

```bash
pip install -r requirements.txt
```

The supplied requirements are exact pins: `numpy==1.23.5`, `pandas==1.5.3`,
`scikit-learn==1.2.1`, `scipy==1.10.0`, and `torch==1.13.1`. Python and CUDA-compatible PyTorch install
instructions are not specified. There is no environment lockfile, container, packaging metadata, or CPU
runtime claim.

The dependency file is incomplete: unmodified `utils.py` imports `matplotlib.pyplot`, which is not listed.
For the local preflight, `matplotlib==3.7.5` was installed in addition to the authors’ five pins; this version
keeps the required `numpy==1.23.5` intact. Python 3.11.2 successfully installed the five pinned packages, but
the host has no CUDA device or NVIDIA driver. The complete local package freeze is retained as an ignored
experiment artifact, not as a claimed author environment.

## Supplied run configurations

There are no YAML/JSON configuration files. The README supplies two CLI configurations:

```bash
python ssf.py --dataset nsl --epochs 200 --epoch_1 20 \
  --sample_interval 5000 --num_labeled_sample 50 \
  --opt_old_lr 100 --opt_new_lr 8 --new_sample_weight 3

python ssf.py --dataset unsw --epochs 200 --epoch_1 180 \
  --sample_interval 20000 --num_labeled_sample 200 \
  --opt_old_lr 24 --opt_new_lr 50 --new_sample_weight 60
```

Important hard-coded values are seeds 5011–5015, batch size 128, SGD learning rate 0.001, InfoNCE
temperature 0.02, K-S significance level 0.05, LwF coefficient 0.5, 10 histogram bins, 100 mask-optimization
steps, old-mask initialization in [0.5, 1], and new-mask initialization in [0, 0.5]. The default CLI values
are debugging defaults and do not reproduce the paper; use the README commands above.

## Paper-to-code method map

### Data and preprocessing

- The repository bundles processed CSVs with 121 NSL-KDD features and 196 UNSW-NB15 features. Its README
  says continuous attributes were normalized and categorical attributes one-hot encoded, but the scripts that
  created these files, original download URLs, preprocessing fit scope, and categorical vocabulary are absent.
- NSL labels are collapsed to binary: `normal` = 0 and every attack = 1. UNSW uses its existing binary
  `label` column.
- `SplitData.transform` fits a new `MinMaxScaler` independently on each complete train CSV and each complete
  test CSV. Thus test-set statistics influence test preprocessing, and train/test do not share a scaler. This
  occurs even though the bundled files are described as already normalized.
- `train_test_split(..., test_size=0.8)` randomly selects the initial 20% from the official training split; it
  is not stratified. The remaining 80% becomes the first portion of the incoming stream. The official test set
  is independently shuffled and appended to that stream. This is a randomized online protocol, not a
  chronological protocol.

### Detection models and training

- NSL-KDD: autoencoder `[121, 64, 32, 64, 121]`; training uses the repository’s supervised InfoNCE-style
  loss. Detection L2-normalizes decoder outputs, compares their cosine similarity to the mean normalized
  decoder output of normal memory samples, fits two Gaussians to normal/attack similarity values, and predicts
  using the larger class density.
- UNSW-NB15: encoder/decoder/classifier `[196, 128, 64, 128, 196, 1]`; training adds binary cross-entropy to
  the same InfoNCE-style loss, and the sigmoid classifier is thresholded at 0.5.
- Initial training runs 200 epochs. Every online update fine-tunes for 20 NSL epochs or 180 UNSW epochs.
  SGD uses learning rate 0.001 and batch size 128.
- The paper says all new samples receive loss weight gamma. In code, classification loss weights manually
  labeled new samples, while pseudo-labeled additions have a zero “new” mask. For the contrastive term, the
  mask is additionally restricted to new samples whose label is normal. This narrower code behavior should be
  preserved for exact-code reproduction and identified as a paper/code difference.

### Memory, drift, selection, forgetting, and pseudo-labeling

- Memory capacity is the initial random 20% of the official training split: 25,194 NSL samples and, under
  the code, approximately 35,068 UNSW samples. Capacity remains fixed.
- At each update, the code applies a two-sample Kolmogorov–Smirnov test to model-output distributions from
  current memory and the incoming chunk. Drift is declared when `p < 0.05`.
- The final short chunk is a special case: `detect_drift` skips windows shorter than `sample_interval`, so it
  always returns no drift for that chunk.
- Old and new continuous masks are optimized by SGD for 100 steps against 10-bin KL-divergence objectives.
  Values at least 0.5 are representative.
- Without detected drift, exactly the manual-label budget `k` is selected from the new chunk and `k` old
  samples are removed. Representative new samples are ranked highest; random non-representative samples fill
  a shortfall. Non-representative old samples are randomly removed first; low-score representative old samples
  fill a removal shortfall.
- With detected drift, all non-representative old samples are removed, but at least `k` are removed. The top
  `k` selected incoming samples receive their ground-truth labels. If more than `k` buffer positions were freed,
  the current detector pseudo-labels additional incoming samples to restore fixed capacity.
- With no drift, LwF/MSE distillation against the immediately preceding model is added with coefficient 0.5.
  With drift, the regularization term is omitted.

### Evaluation procedure

- Five consecutive seeds (5011–5015) are run, and the paper says Table I contains their average.
- Predictions for each chunk are made **after** selecting labels from that chunk, updating memory, and
  fine-tuning. At final scoring, manually labeled points are excluded.
- The reported final score is restricted to the appended official test-set portion of the stream, excluding
  official-test points selected for manual labeling. It is not an average of per-chunk scores.
- Metrics are positive-class accuracy, precision, recall, and F1 using scikit-learn defaults. The repository
  prints results but does not save seeds, per-seed metrics, aggregate tables, configurations, checkpoints, or
  machine-readable outputs.

## Bundled-data identity

Counts below exclude each CSV header and match the paper’s official split counts.

| Dataset file | Rows | SHA-256 at inspected commit |
|---|---:|---|
| `NSL_pre_data/PKDDTrain+.csv` | 125,973 | `abc4971bb1dadee721d99a91b58b592dc8bbe8d79e2bbe9225e969a2b997081b` |
| `NSL_pre_data/PKDDTest+.csv` | 22,544 | `b7228e02b85449b8392a80d428409e41b734964031b4862a9fb0114402f0a6c8` |
| `UNSW_pre_data/UNSWTrain.csv` | 175,341 | `ccde5f25af172b8e7ee8312f369337e6924d2d5362e470514d2ec653a79dfed4` |
| `UNSW_pre_data/UNSWTest.csv` | 82,332 | `84261c69241ff2f8be6fab0eeaf9216c7a73ceb0549a43e2d05893938f560cba` |
