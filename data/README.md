# Data

Do not commit datasets to this repository. Place local copies beneath this directory; all contents except
this README and `.gitkeep` are ignored.

## Reproduction inputs

The exact SSF reproduction uses processed copies supplied by the authors inside their public repository, not
files committed here. Clone the pinned revision in [the source record](../docs/references/ssf.md) to an ignored
`third_party/` directory, then verify its CSV SHA-256 values before execution. The authors provide no script or
provenance record that transforms the upstream datasets into those 121-feature (NSL) and 196-feature (UNSW)
CSVs, so exact reproduction must use the supplied files.

### Upstream benchmark sources

- **NSL-KDD:** The original [UNB/ISCX NSL-KDD page](https://www.unb.ca/cic/datasets/nsl.html) identifies
  `KDDTrain+` and `KDDTest+`, but reports the dataset is no longer downloadable there. The authors’ processed
  `PKDDTrain+.csv` / `PKDDTest+.csv` are the reproducible input for this project. Do not substitute an
  unverified mirror and label the result an exact SSF reproduction.
- **UNSW-NB15:** Download the official train/test partition from the
  [UNSW dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset). It specifies 175,341 training
  rows and 82,332 testing rows. The authors’ processed `UNSWTrain.csv` / `UNSWTest.csv` have these same row
  counts, but their preprocessing pipeline is unavailable.

Raw downloads, author-supplied processed inputs, and generated artifacts must stay untracked. Preserve the
original archive/file names and record the retrieval date plus SHA-256 in a local provenance log. This project
tracks only instructions, source URLs, pinned revision, row counts, and checksums needed to verify the authors’
processed copies.

## Chronological extension dataset

- **CICIDS2017:** the chronological experiment uses the timestamped corrected release documented in
  [docs/cicids2017-experiment.md](../docs/cicids2017-experiment.md). The original labeled-flow release has
  ambiguous timestamp formats, so it is retained as provenance rather than used to infer a stream order.
  Store the source ZIP and extracted CSV files under `data/cicids2017/`; they remain ignored.

For each dataset, record the authoritative source URL, version, retrieval date, archive filename, SHA-256
checksum, extraction steps, and expected row/file counts before running experiments. Preserve CICIDS2017
timestamps and day boundaries; do not shuffle before creating chronological splits.

The exact CICIDS2017 corrected-release URL, SHA-256 values, extraction layout, and expected row counts are
recorded in [the CICIDS2017 experiment audit](../docs/cicids2017-experiment.md). Build the tracked chunk audit
and ignored run summary with the command in [the stream protocol](../docs/cicids2017-stream-protocol.md).
