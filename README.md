# MTH321 Project 3 — Tohoku tsunami wave models

Complete repository upload bundle, 3 December 2026. Based on repository commit
`95505d9`, with verified variable-depth propagation, bounded source calibration
and two station-transfer tests. Individual contribution statements are omitted.

## Structure

| Path | Contents |
| --- | --- |
| `code/src/` | Common integrators, observations, verification, calibration and export |
| `code/tests/` | Six structural regression tests |
| `code/data/` | Original NOAA DART records, ETOPO subset, provenance and DOI metadata |
| `data/` | Computed CSV/JSON evidence and fitted parameters |
| `generated/` | Generated LaTeX result tables and numeric macros |
| `figures/` | Scientific figures in PDF/PNG and university crest |
| `docs/` | Question memo, protocol, reference audit and validation record |
| `main.tex` | Single-file manuscript: all prose, proofs, tables and bibliography |
| `requirements.txt` | Pinned dependencies |

## Reproduce

Use Python 3.12, from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s code/tests -v
python code/run_all.py
```

After installing dependencies the computation is offline. Four input hashes are
checked, seed 20261203 is fixed, and the entry point sets BLAS/OpenMP threads to
one. Computation writes `code/results/` and exports result data, figures and
LaTeX tables to root `data/`, `figures/` and `generated/`. Timings vary by machine.

The manuscript uses the requested single-file layout: tables and numerical
macros are embedded in `main.tex`. Regeneration exports updated tables for
comparison; it does not automatically replace embedded manuscript blocks.
Figures are referenced directly from `figures/`.

## Compile

Upload `main.tex` and `figures/` to Overleaf, select `main.tex` and XeLaTeX,
and compile twice. Contents and numbered References are included; Abstract
and ICS are omitted. No `sections/` inputs or bibliography processor are needed.

## Results and provenance

Calibration uses only DART 21418, 06:08–06:27 UTC. The later block and stations
21401/21413 are evaluated without independent time shifts or amplitude factors.
The signed variable-depth fit reaches its negative-amplitude bound and transfers
poorly; failed extensions remain in the evidence. The original source is C1,
so smooth convergence rates are not asserted at its front.

`code/data/provenance.json` records input URLs, units, dates and SHA-256.
`docs/reference_audit.csv` lists 35 DOI-verified academic sources (27 journal
articles); two NOAA resources are additional bibliography entries.
`docs/question_memo.pdf` is a current formulation, not a reconstructed historical
submission. `docs/validation.json` records the earlier independent reproduction
of the numerical results; this upload bundle only reorganises outputs and export
paths. `SHA256SUMS.txt` inventories this bundle.

## Upload to the existing repository

Extract the ZIP and upload its internal files/folders at the repository root.
Do not upload only the ZIP itself. `main.tex` is the sole current report entry;
old split `sections/` sources and `report/tohoku_tsunami_report.tex` are obsolete.
Preserve your existing local `.git/` directory. No remote push was performed.
