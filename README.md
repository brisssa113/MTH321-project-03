# MTH321 Project 3 — Tohoku tsunami wave models

Numerical analysis of a one-dimensional wave model for the 2011 Tohoku tsunami.
The project compares leapfrog and classical RK4, verifies a conservative
variable-depth extension, and studies source inversion and station transfer
using archived NOAA DART observations and ETOPO bathymetry.

[Presentation slides](slides/GroupN_Slide.pdf) · [Beamer source](slides/GroupN_Project3.tex) · [Problem memo](docs/question_memo.pdf)

## Repository layout

| Path | Contents |
| --- | --- |
| [code/src/](code/src/) | Wave solvers, observation processing, verification, inversion and plotting routines |
| [code/tests/](code/tests/) | Structural and numerical regression tests |
| [code/data/](code/data/) | Archived DART records, ETOPO subsets, input checksums and experiment protocol |
| [code/run_all.py](code/run_all.py) | Entry point for the full offline numerical study |
| [code/results/](code/results/) | Working copies of numerical results, tables and figures, including saved outputs |
| [data/](data/) | Exported CSV and JSON files with diagnostics, fitted parameters and experiment metadata |
| [generated/](generated/) | LaTeX tables and numerical macros |
| [figures/](figures/) | PDF figures and available PNG previews |
| [docs/](docs/) | Problem formulation memo |
| [slides/](slides/) | Presentation PDF and editable LaTeX source |
| [validation/](validation/) | Saved checks and logs from earlier experiment, test and document builds |
| [requirements.txt](requirements.txt) | Pinned Python dependencies for the commands below |

## Reproduce the numerical experiments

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

Install the dependencies and run the regression tests.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s code/tests -v
```

Before the first full run, create the output directory used by the inverse
stability and source structure scripts. A fresh checkout omits this directory.
The following commands work in PowerShell and Bash.

```bash
python -c "from pathlib import Path; Path('report/figures').mkdir(parents=True, exist_ok=True)"
python code/run_all.py
```

The full run verifies the archived input files against their SHA-256 checksums
and runs offline after installation. It sets OpenBLAS and OpenMP to one thread
each. Runtime measurements vary with hardware and system load.

The scripts write to `code/results/` and refresh files in `data/`, `generated/`
and `figures/`. They also copy figure PDFs to `report/figures/`. Rerunning the
experiments can overwrite saved results. The report PDF and manuscript source
are outside this checkout. The numerical workflow does not require LaTeX.

### Run individual studies

The full run includes all five studies. To rerun one, use the same environment
and output directory setup as above.

| Command | Study |
| --- | --- |
| `python code/run_plan_a.py` | Inverse grid refinement, source and depth comparisons, and evaluation windows |
| `python code/run_source_sensitivity.py` | Sensitivity to regularization and training duration |
| `python code/run_inverse_stability.py` | Multistart fits, parameter constraints and stability diagnostics |
| `python code/run_source_structure.py` | Source region continuation and synthetic recovery tests |
| `python code/run_visualization.py` | Energy, dispersion and cost comparisons without rerunning the event inversions |

## Rebuild the slides (optional)

The Beamer source contains its own plot data. Regenerating numerical outputs
does not change the slides. With pdfLaTeX, Beamer and PGFPlots installed,
run the following commands from the repository root. The output is
`slides/GroupN_Project3.pdf`, leaving the [included slide deck](slides/GroupN_Slide.pdf) unchanged.

```bash
cd slides
pdflatex -halt-on-error GroupN_Project3.tex
pdflatex -halt-on-error GroupN_Project3.tex
cd ..
```

## Results and provenance

The numerical evidence includes separated spatial/time refinements,
high-mode stability tests, phase and energy diagnostics, interface checks,
and matched-accuracy cost comparisons. The extensions add independently
refined inversions, crossed source–depth tests, regularization and training
duration sensitivity, multistart and separable inversion, source-region
continuation controls, and known-truth model-discrepancy experiments.

[Reference event calibration](code/data/experiment_protocol.json) uses DART 21418 at 06:08–06:27 UTC. Additional
training endpoints and synthetic full-wave calibration are labelled separately
in their experiment protocols. Stations 21401 and 21413 are evaluated without
station-specific time shifts or amplitude rescaling. Numerical reliability of
the conditional inverse problem does not establish physical source recovery
or successful station transfer. The reduced model is a historical numerical
study, without an operational forecasting claim.

[Input provenance](code/data/provenance.json) records raw input URLs, units, processing,
access dates and checksums. The `plan_a_*`, `source_sensitivity_*`,
`inverse_stability_*` and `source_structure_*` records retain the declared
controls and fitted results. [Visualization environment](data/visualization_environment.json) describes
the supplied visualization and cost-timing environment; earlier study metadata
also records its original execution environment. Saved validation records
describe the runs they accompany.
