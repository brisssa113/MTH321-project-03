# MTH321 Project 3 — Tohoku tsunami wave models

Numerical analysis of a one-dimensional wave model for the 2011 Tohoku tsunami.
The project compares leapfrog and classical RK4, verifies a conservative
variable-depth extension, and studies source inversion and station transfer
using archived NOAA DART observations and ETOPO bathymetry.

## Structure

| Path | Contents |
| --- | --- |
| `code/src/` | Shared solver, observations, verification, inversion and output generation |
| `code/tests/` | Structural and numerical regression tests |
| `code/data/` | Raw DART records, ETOPO subsets, input provenance and experiment protocol |
| `code/run_all.py` | Full offline experiment and figure-generation entry point |
| `data/` | Computed CSV/JSON evidence, fitted parameters and experiment metadata |
| `generated/` | Generated LaTeX tables and numerical macros |
| `figures/` | Scientific figures and PNG previews |
| `report/main.tex` | Manuscript source, including proofs, tables, bibliography and appendices |
| `report/main.pdf` | Compiled report |
| `report/figures/` | Figure assets used to compile the report |
| `docs/question_memo.pdf` | Problem formulation memo |
| `validation/` | Saved test, experiment and compilation records |
| `slides/` | Presentation material directory |
| `requirements.txt` | Pinned Python dependencies |

## Reproduce

Run commands from the repository root. The pinned reference environment uses
Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8.

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies, run tests and regenerate the reported experiments:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s code/tests -v
python code/run_all.py
```

After dependency installation, computation uses the archived inputs offline.
The full runner checks input SHA-256 hashes, fixes study-specific random seeds,
sets OpenBLAS/OpenMP threads to one, and generates results in `code/results/`.
It exports data, tables and figures to `data/`, `generated/`, `figures/` and
`report/figures/`. Runtime measurements depend on the machine and system load.

Individual follow-up studies can also be run from the repository root:

```bash
python code/run_plan_a.py
python code/run_source_sensitivity.py
python code/run_inverse_stability.py
python code/run_source_structure.py
python code/run_visualization.py
```

The visualization entry point regenerates the energy, dispersion and
cost–accuracy additions without rerunning the event inversions. The full
runner includes these additions. Study settings, seeds, grids and input hashes
are saved in the corresponding metadata/protocol JSON files.

Most manuscript tables and numerical values are embedded as checked snapshots.
The visualization code automatically refreshes its marked table and machine
description blocks; other embedded results require comparison with regenerated
outputs. Experiment commands do not compile the report PDF.

## Compile

For Overleaf, upload `report/main.tex` and `report/figures/` together so that
`figures/` is next to `main.tex`. Select `main.tex` and the XeLaTeX compiler.
Compile again when cross-references request it. The bibliography is included
in the source; no separate bibliography processor is required.

For a local build from the repository root:

```bash
cd report
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

The report includes individual contribution statements and AI claim audits.
Section 8 combines conclusions and limitations.

## Results and provenance

The numerical evidence includes separated spatial/time refinements,
high-mode stability tests, phase and energy diagnostics, interface checks,
and matched-accuracy cost comparisons. The extensions add independently
refined inversions, crossed source–depth tests, regularization and training
duration sensitivity, multistart and separable inversion, source-region
continuation controls, and known-truth model-discrepancy experiments.

Reference event calibration uses DART 21418 at 06:08–06:27 UTC. Additional
training endpoints and synthetic full-wave calibration are labelled separately
in their experiment protocols. Stations 21401 and 21413 are evaluated without
station-specific time shifts or amplitude rescaling. Numerical reliability of
the conditional inverse problem does not establish physical source recovery
or successful station transfer. The reduced model is a historical numerical
study, without an operational forecasting claim.

`code/data/provenance.json` records raw input URLs, units, processing,
access dates and checksums. The `plan_a_*`, `source_sensitivity_*`,
`inverse_stability_*` and `source_structure_*` records retain the declared
controls and fitted results. `data/visualization_environment.json` describes
the supplied visualization and cost-timing environment; earlier study metadata
also records its original execution environment. Saved validation records
describe the runs they accompany.

## Upload to the existing repository

Keep the existing directory layout and include the code, raw inputs and
reported result assets. Use `report/main.pdf` as the report PDF and the
commands above to reproduce the numerical work. The course submission also
requires a code archive with this README and a presentation PDF. Confirm the
final personal declarations and presentation materials before submission.
