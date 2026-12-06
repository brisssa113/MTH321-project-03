# MTH321 Project 3 — numerical code

Run commands from the repository root, one level above this directory.
See [the project README](../README.md) for environment setup and report compilation.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s code/tests -v
python code/run_all.py
```

The pinned reference environment is Python 3.12 with the versions in
`requirements.txt`. Raw inputs and provenance are in `code/data/`.
The full runner checks their hashes and runs offline after installation.
It writes to `code/results/` and exports reported outputs to the repository's
`data/`, `generated/`, `figures/` and `report/figures/` directories.

Optional study entry points are `run_plan_a.py`, `run_source_sensitivity.py`,
`run_inverse_stability.py`, `run_source_structure.py` and `run_visualization.py`.
Run each as `python code/<entry-point>` from the repository root.
The full runner includes all of them. The visualization entry point refreshes
its marked manuscript tables and machine description; the PDF must be compiled
separately with XeLaTeX.
