# Paper and results

`paper-completed-results.tex` is the full source supplied for the completed
four-method paper. `paper-results-updated.tex` and
`results-section-replacement.tex` are earlier drafts; use the completed source
for the current paper. `Final620-reference.pdf` is the matching PDF found in
Downloads, retained as a reference for comparison; its abstract and reported
results match the completed source. Byte-identical reconstruction of the
original PDF has not been established.

The original `.bib` and figure source were unavailable. `references.bib` was
reconstructed from the reference list in that PDF, and
`figures/chunk_attack_share.pdf` was cropped from the PDF's vector figure. They
are usable build inputs, not claimed to be the original files. Bibliographic
formatting and page layout may differ from the reference PDF.

With a LaTeX distribution containing IEEEtran, BibTeX, and latexmk installed,
build from the `report/` directory:

```sh
latexmk -pdf paper-completed-results.tex
```

Alternatively run `pdflatex paper-completed-results`, then
`bibtex paper-completed-results`, then `pdflatex paper-completed-results`
twice. The desktop LaTeX editor can also compile the source in place.

`data/fresh-retrain-evidence/` contains the original completed run's summary,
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

