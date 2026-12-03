# DART 21418 finite-source replay

Extract this entire archive. With Python 3.12 in the extracted directory, run

    python -m pip install -r requirements.txt
    python run_all.py

The computation is offline once the two libraries are installed. It creates
results/data (CSV evidence), results/generated (LaTeX tables), and results/figures
(PNG figures). Run the same command to regenerate all outputs. Copy generated/
and figures/ contents into their counterparts in the report project, preserving
the university crest. The median timings are measured on the executing machine.

## Inputs and conventions

The only bundled measurement is data/dart21418.txt from the [NOAA event
archive](https://www.ngdc.noaa.gov/hazard/dart/2011honshu_dart.html).
The SHA-256 is checked before using the station record. NOAA catalogue
coordinates and the bulletin-minute source have separate labels. Source
magnitude 9.0 comes from the [Melgar et al. historical early-data replay](https://doi.org/10.1002/grl.50590).
This program consumes that reported estimate. It does not run a GPS inversion.
All residuals use model minus observed. All times are UTC on 11 March 2011.

## Experiments

- src/wave_solver.py implements the shared propagation scheme and boundary operators.
- src/benchmarks.py computes independent refinements, a standing wave, cost,
  stability and 100-period phase/energy. It checks measured smooth orders and
  compares the unwrapped numerical phase against the discrete-frequency formula.
- src/arrival.py provides the analytical receiver, input integrity check and
  persistence detector. src/experiments.py runs source-to-arrival attribution,
  sampling phases, joint detector tests, depth/width grid, crest and waveform
  metrics, domain check, grid separation and wavelength diagnostics.
- src/output.py writes the computed tables, figures and numerical records.

The confidence of the event comparison is limited by one station, the revised
search window, the minute sampling cadence and source geometry. The parameter
grids are exploratory. No target arrival is used to solve for a shift.
