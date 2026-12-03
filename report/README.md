# Paper and archived results

`report.tex` is the current source for the completed four-method CICIDS2017
paper. `Final620-reference.pdf` is retained as a comparison copy. The current
source and archived metrics describe the completed single-seed chronological
comparison and paired fresh-retraining baseline.

`references.bib` and `figures/chunk_attack_share.pdf` are reconstructed build
inputs from the available reference material; they are not claimed to be the
original authoring files.

With a LaTeX distribution containing IEEEtran, BibTeX, and latexmk installed,
build from the `report/` directory:

```sh
latexmk -pdf report.tex
```

Alternatively run `pdflatex report`, then `bibtex report`, then `pdflatex report`
twice. The desktop LaTeX editor can also compile the source in place.

`data/fresh-retrain-evidence/` contains the completed run's summary,
logs, environment, source snapshot, per-chunk metrics and label ledgers, plus
compressed selected-row identities and predictions for fresh retraining and
SSF. The paired summary uses the same 16,883 manually selected incoming flows
but different model and memory policies. SHA-256 checksums cover the archived
files. The corrected dataset itself is not redistributed.

From the repository root, prepare inputs with `make reproduce-check` and run
`python -m scripts.verify_published_fresh_results` to check checksums, match
all 87 selection files, join both sets of predictions to the dataset, and
recalculate the published pooled, daily, and attack-family summary. This checks
the archived results; `make reproduce` runs the experiments again.
