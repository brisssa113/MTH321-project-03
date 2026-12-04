"""Baseline scores, independently refitted grids and controlled depth exchange.

The existing source bounds, starts, release, regularisation and training data
are retained. All new station comparisons are exploratory analyses of records
already inspected. No parameter is selected using their evaluation scores.
"""
import json
import hashlib
import platform
import shutil
import sys

import numpy as np
import scipy

from event_extension import fit_source
from extended_models import Route, STATIONS, RELEASE, observed, protocol, source_field
from output import ROOT, OUT, csvfile, table, save, plt


MODELS = ('C+', 'D+', 'Cpm', 'Dpm')
FIT_GRIDS = (2000, 1000, 500)
EVALUATION_GRID = 250
SCALES = np.array([8., 8., 160., 160., 160.])
COLORS = {'B0': '#777777', 'C+': '#d28b1a', 'D+': '#2474a5',
          'Cpm': '#9c477c', 'Dpm': '#ba402e', 'Zero': '#111111'}
DISPLAY = {'Cpm': r'$C_{\pm}$', 'Dpm': r'$D_{\pm}$'}
FIGURE_STYLE = {'font.size': 13, 'axes.labelsize': 13, 'axes.titlesize': 13,
                'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 11}
SCORE_COLUMNS = ['N', 'RMSE_m', 'MAE_m', 'zero_RMSE_m', 'NRMSE', 'skill',
                 'crest_error_m', 'crest_time_error_s', 'trough_error_m',
                 'trough_time_error_s']
REGIONS = ((21418, 'train'), (21418, 'time holdout'),
           (21401, 'station holdout'), (21413, 'station holdout'))


def scores(t, y, prediction):
    """Extrema refer to the declared window, with earliest tied extrema used."""
    error = prediction - y
    mse = float(np.mean(error ** 2))
    zero_mse = float(np.mean(y ** 2))
    if zero_mse == 0:
        raise ValueError('Normalised scores require a nonzero observed RMS')
    return [len(t), np.sqrt(mse), float(np.mean(abs(error))), np.sqrt(zero_mse),
            np.sqrt(mse / zero_mse), 1 - mse / zero_mse,
            float(np.max(prediction) - np.max(y)),
            int(t[np.argmax(prediction)] - t[np.argmax(y)]),
            float(np.min(prediction) - np.min(y)),
            int(t[np.argmin(prediction)] - t[np.argmin(y)])]


def station_records(config):
    records = {}
    for station in STATIONS:
        t, y, background, noise = observed(station)
        route = Route(station, False, h=2000)
        centre = RELEASE + route.L / np.sqrt(9.81 * STATIONS[station][2])
        if station == 21418:
            start = config['training_window_UTC_seconds'][0]
            stop = config['temporal_holdout_UTC_seconds'][1]
        else:
            start = 60 * int(np.ceil((centre - 35 * 60) / 60))
            stop = 60 * int(np.floor((centre + 35 * 60) / 60))
        selected = (t >= start) & (t <= stop) & (t % 60 == 0) & np.isfinite(y)
        times, values = t[selected], y[selected]
        if len(times) == 0:
            raise ValueError(f'No valid minute observations at {station}')
        records[station] = dict(t=times, y=values, centre=centre,
                                background=background, noise=noise)
    return records


def region_mask(station, region, record, config, half_window=25):
    if station == 21418:
        key = 'training_window_UTC_seconds' if region == 'train' else 'temporal_holdout_UTC_seconds'
        start, stop = config[key]
    else:
        start = 60 * int(np.ceil((record['centre'] - half_window * 60) / 60))
        stop = 60 * int(np.floor((record['centre'] + half_window * 60) / 60))
    return (record['t'] >= start) & (record['t'] <= stop)


def refit_grids(records, config):
    record = records[21418]
    mask = region_mask(21418, 'train', record, config)
    t, y = record['t'][mask], record['y'][mask]
    fits = {}
    for h in FIT_GRIDS:
        fits[h] = {}
        for variable in (False, True):
            route = Route(21418, variable, h=h)
            receiver = route.receiver_map(t)
            for signed in (False, True):
                name = ('D' if variable else 'C') + ('pm' if signed else '+')
                print(f'Plan A fit {name}, h={h} m', flush=True)
                theta, diagnostics = fit_source(route, t, y, signed, receiver_matrix=receiver)
                if not diagnostics['success']:
                    raise RuntimeError(f'Fit failed for {name} at {h} m')
                data_sse = float(np.sum((receiver @ source_field(route.x[1:-1], theta) - y) ** 2))
                diagnostics['data_SSE_m2'] = data_sse
                diagnostics['penalty_m2'] = 2 * diagnostics['cost'] - data_sse
                fits[h][name] = dict(theta=theta.tolist(), diagnostics=diagnostics)
            del receiver
    (OUT / 'data/plan_a_inverse_fits.json').write_text(json.dumps(fits, indent=2), encoding='utf-8')
    rows = []
    for name in MODELS:
        reference = np.array(fits[500][name]['theta'])
        for h in FIT_GRIDS:
            fit = fits[h][name]
            theta = np.array(fit['theta'])
            diagnostic = fit['diagnostics']
            drift = float(np.max(abs(theta - reference) / SCALES))
            rows.append([name, h, *theta, drift, diagnostic['data_SSE_m2'],
                         diagnostic['penalty_m2'], diagnostic['cost'],
                         diagnostic['nfev'], diagnostic['success'],
                         any(diagnostic['at_bounds'])])
    csvfile('plan_a_inverse_parameters',
            ['model', 'fit_h_m', 'Aplus_m', 'Aminus_m', 'd_km', 'wplus_km',
             'wminus_km', 'max_scaled_parameter_change_from_500', 'data_SSE_m2',
             'penalty_m2', 'objective_half', 'nfev', 'success', 'bound_active'], rows)
    return fits, rows


def forward_predictions(records, fits):
    predictions = {}
    rows = []
    for station in STATIONS:
        record = records[station]
        t = record['t']
        for variable in (False, True):
            route = Route(station, variable, h=EVALUATION_GRID)
            depth = 'variable' if variable else 'constant'
            print(f'Plan A common-grid predictions {station}, {depth}', flush=True)
            for h in FIT_GRIDS:
                for name in MODELS:
                    # Off-diagonal cases are needed for the h=1000 source exchange.
                    if h != 1000 and variable != name.startswith('D'):
                        continue
                    theta = fits[h][name]['theta']
                    prediction, dt, steps = route.simulate(t, theta)
                    predictions[station, variable, h, name] = prediction
                    rows.extend([station, depth, h, name, EVALUATION_GRID, int(stamp),
                                 float(value), dt, steps]
                                for stamp, value in zip(t, prediction))
        original, dt, steps = Route(station, False, h=500).simulate(t, original=True)
        predictions[station, False, 1000, 'B0'] = original
        for name in MODELS:
            prediction, dt, steps = Route(station, name.startswith('D'), h=500).simulate(
                t, fits[1000][name]['theta'])
            predictions[station, 'primary', 1000, name] = prediction
    csvfile('plan_a_common_predictions', ['station', 'depth', 'fit_h_m', 'source_model',
            'evaluation_h_m', 'UTC_s', 'prediction_m', 'dt_s', 'steps'], rows)
    return predictions


def baseline_scores(records, predictions, config):
    rows, window_rows = [], []
    for station, region in REGIONS:
        record = records[station]
        mask = region_mask(station, region, record, config)
        for name in ('Zero', 'B0', *MODELS):
            if name == 'Zero':
                prediction = np.zeros_like(record['y'])
            elif name == 'B0':
                prediction = predictions[station, False, 1000, 'B0']
            else:
                prediction = predictions[station, 'primary', 1000, name]
            rows.append([station, region, name, 500,
                         *scores(record['t'][mask], record['y'][mask], prediction[mask])])
        if station != 21418:
            for half_window in (15, 25, 35):
                mask = region_mask(station, region, record, config, half_window)
                for name in ('Zero', 'B0', *MODELS):
                    if name == 'Zero':
                        prediction = np.zeros_like(record['y'])
                    elif name == 'B0':
                        prediction = predictions[station, False, 1000, 'B0']
                    else:
                        prediction = predictions[station, 'primary', 1000, name]
                    window_rows.append([station, half_window, name,
                                        *scores(record['t'][mask], record['y'][mask], prediction[mask])])
    csvfile('plan_a_metrics', ['station', 'region', 'model', 'evaluation_h_m', *SCORE_COLUMNS], rows)
    csvfile('plan_a_window_sensitivity', ['station', 'half_window_min', 'model', *SCORE_COLUMNS], window_rows)
    table('plan_a_skill', ['Station', 'Region', 'Model', 'RMSE (m)', 'NRMSE', 'Skill'],
          [[r[0], r[1], r[2], f'{r[5]:.4f}', f'{r[8]:.3f}', f'{r[9]:+.3f}'] for r in rows])
    plot_baseline_scores(rows, window_rows)
    return rows


def plot_baseline_scores(rows, window_rows):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), constrained_layout=True)
    for ax, (station, region) in zip(axes, REGIONS[1:]):
        selected = [r for r in rows if r[0] == station and r[1] == region and r[2] != 'Zero']
        ax.barh(np.arange(5), [r[9] for r in selected], color=[COLORS[r[2]] for r in selected])
        ax.set_yticks(np.arange(5), [DISPLAY.get(r[2], r[2]) for r in selected])
        ax.invert_yaxis()
        ax.set_xscale('symlog', linthresh=.1)
        ax.set_xlim(-60, .05)
        ax.axvline(0, color='black', lw=.8)
        for j, result in enumerate(selected):
            label = f'{result[9]:.3f}' if abs(result[9]) >= .001 else f'{result[9]:.1e}'
            inside = result[9] < -10
            ax.annotate(label, (result[9], j), xytext=(4 if inside else -4, 0),
                        textcoords='offset points', ha='left' if inside else 'right',
                        color='white' if inside else 'black', va='center', fontsize=12)
        ax.set(title=f'{station}: {region}', xlabel='Skill (symmetric-log scale)')
        ax.grid(axis='x', alpha=.2)
    save(fig, 'plan_a_skill')
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    for ax, station in zip(axes, (21401, 21413)):
        for name in ('Zero', 'B0', *MODELS):
            selected = [r for r in window_rows if r[0] == station and r[2] == name]
            ax.plot([2*r[1] for r in selected], [r[4] for r in selected], 'o-',
                    color=COLORS[name], label=DISPLAY.get(name, name))
        ax.set(title=f'DART {station}', xlabel='Nominal evaluation duration (min)', ylabel='RMSE (m)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=11, ncol=2)
    save(fig, 'plan_a_window_sensitivity')


def inverse_scores(records, predictions, parameter_rows, config):
    rows = []
    for name in MODELS:
        variable = name.startswith('D')
        for h in FIT_GRIDS:
            for station, region in REGIONS:
                record = records[station]
                mask = region_mask(station, region, record, config)
                prediction = predictions[station, variable, h, name]
                reference = predictions[station, variable, 500, name]
                change = float(np.max(abs(prediction[mask] - reference[mask])))
                rows.append([station, region, name, h, EVALUATION_GRID, change,
                             *scores(record['t'][mask], record['y'][mask], prediction[mask])])
    csvfile('plan_a_inverse_scores', ['station', 'region', 'model', 'fit_h_m',
            'evaluation_h_m', 'max_prediction_change_from_fit500_m', *SCORE_COLUMNS], rows)
    summary = []
    for name in MODELS:
        for h in FIT_GRIDS:
            p = next(r for r in parameter_rows if r[0] == name and r[1] == h)
            selected = [r for r in rows if r[2] == name and r[3] == h]
            one = next(r for r in selected if r[0] == 21401)
            two = next(r for r in selected if r[0] == 21413)
            summary.append([name, h, f'{p[7]:.3e}', f'{max(r[5] for r in selected):.3e}',
                            f'{one[7]:.4f}', f'{two[7]:.4f}', 'yes' if p[-1] else 'no'])
    table('plan_a_inverse_grid', ['Model', 'Fit $h$ (m)', 'Scaled parameter change',
          'Max prediction change (m)', '21401 RMSE', '21413 RMSE', 'Bound active'], summary)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for name in MODELS:
        selected = [r for r in parameter_rows if r[0] == name]
        axes[0, 0].plot([r[1] for r in selected], [r[7] for r in selected], 'o-',
                        color=COLORS[name], label=DISPLAY.get(name, name))
        axes[0, 1].plot([r[1] for r in selected], [r[8] for r in selected], 'o-',
                        color=COLORS[name], label=DISPLAY.get(name, name))
        for ax, station in zip(axes[1], (21401, 21413)):
            selected = [r for r in rows if r[2] == name and r[0] == station]
            ax.plot([r[3] for r in selected], [r[7] for r in selected], 'o-',
                    color=COLORS[name], label=DISPLAY.get(name, name))
            ax.set(title=f'{station}: common 250 m evaluation', ylabel='Station RMSE (m)')
    axes[0, 0].set(title='Parameter change from the 500 m fit', ylabel=r'$\max_j|\Delta\theta_j|/D_j$')
    axes[0, 1].set(title='Training residual on each fitting grid', ylabel='Data SSE (m²)')
    for ax in axes.flat:
        ax.set_xlabel('Fitting grid spacing (m)')
        ax.set_xscale('log', base=2)
        ax.set_xticks([500, 1000, 2000], ['500', '1000', '2000'])
        ax.grid(alpha=.2)
        ax.legend(fontsize=11)
    save(fig, 'plan_a_inverse_grid')
    return rows


def cross_scores(records, predictions, config):
    rows, decomposition = [], []
    for signed in (False, True):
        family = 'signed' if signed else 'positive'
        names = ('Cpm', 'Dpm') if signed else ('C+', 'D+')
        for station, region in REGIONS:
            record = records[station]
            mask = region_mask(station, region, record, config)
            errors = {}
            for variable in (False, True):
                depth = 'variable' if variable else 'constant'
                for name in names:
                    prediction = predictions[station, variable, 1000, name]
                    result = scores(record['t'][mask], record['y'][mask], prediction[mask])
                    rows.append([station, region, family, depth, name, EVALUATION_GRID, *result])
                    errors[variable, name] = result[1]
            cc, cd = errors[False, names[0]], errors[False, names[1]]
            dc, dd = errors[True, names[0]], errors[True, names[1]]
            decomposition.append([station, region, family, cc, cd, dc, dd,
                                  dc-cc, dd-dc, dd-cc, dd-cd,
                                  (dd-cd)-(dc-cc)])
    csvfile('plan_a_cross_scores', ['station', 'region', 'source_family', 'propagation',
            'source_fit_model', 'evaluation_h_m', *SCORE_COLUMNS], rows)
    csvfile('plan_a_cross_decomposition', ['station', 'region', 'source_family',
            'C_thetaC_RMSE_m', 'C_thetaD_RMSE_m', 'D_thetaC_RMSE_m', 'D_thetaD_RMSE_m',
            'depth_change_at_thetaC_m', 'refit_change_under_D_m', 'total_change_m',
            'depth_change_at_thetaD_m', 'interaction_m'], decomposition)
    table('plan_a_cross', ['Station', 'Region', 'Family', r'$C(\theta_C)$',
          r'$C(\theta_D)$', r'$D(\theta_C)$', r'$D(\theta_D)$'],
          [[*r[:3], *[f'{value:.4f}' for value in r[3:7]]] for r in decomposition])
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.2), constrained_layout=True)
    maximum = max(max(r[3:7]) for r in decomposition if r[1] != 'train')
    for row, family in enumerate(('positive', 'signed')):
        for col, (station, region) in enumerate(REGIONS[1:]):
            result = next(r for r in decomposition if r[:3] == [station, region, family])
            matrix = np.array(result[3:7]).reshape(2, 2)
            ax = axes[row, col]
            im = ax.imshow(matrix, vmin=0, vmax=maximum, cmap='YlOrRd')
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f'{matrix[i, j]:.3f}', ha='center', va='center',
                            color='white' if matrix[i, j] > maximum*.6 else 'black', fontsize=14)
            ax.set_xticks([0, 1], ['Constant fit', 'Variable fit'])
            ax.set_yticks([0, 1], ['Constant', 'Variable'])
            ax.set(title=f'{station}: {family} source', xlabel='Source parameters', ylabel='Propagation')
    fig.colorbar(im, ax=axes, shrink=.8, label='Unshifted RMSE (m)')
    save(fig, 'plan_a_cross')
    return decomposition


def export_results():
    repo = ROOT.parent
    for folder in ('data', 'generated', 'figures'):
        destination = repo / folder
        if destination.is_dir():
            for path in (OUT / folder).glob('plan_a_*'):
                shutil.copy2(path, destination / path.name)
    report_figures = repo / 'report/figures'
    if report_figures.is_dir():
        for path in (OUT / 'figures').glob('plan_a_*.pdf'):
            shutil.copy2(path, report_figures / path.name)


def run():
    config = protocol()
    records = station_records(config)
    fits, parameter_rows = refit_grids(records, config)
    predictions = forward_predictions(records, fits)
    with plt.rc_context(FIGURE_STYLE):
        metrics = baseline_scores(records, predictions, config)
        inverse = inverse_scores(records, predictions, parameter_rows, config)
        cross = cross_scores(records, predictions, config)
    metadata = dict(fit_grids_m=list(FIT_GRIDS), common_evaluation_grid_m=EVALUATION_GRID,
                    primary_score_grid_m=500, station_half_windows_min=[15, 25, 35],
                    training_station=config['training_station'],
                    training_window_UTC_seconds=config['training_window_UTC_seconds'],
                    parameter_scales=SCALES.tolist(), python=sys.version,
                    protocol_sha256=hashlib.sha256((ROOT/'data/experiment_protocol.json').read_bytes()).hexdigest(),
                    fitting_regularization=config['fitting_regularization'],
                    numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
                    interpretation='Exploratory follow-up using previously inspected records',
                    extrema='Largest and smallest values in each declared evaluation window',
                    zero_baseline='Zero anomaly relative to each station pre-event background',
                    tied_extrema='Earliest sample in the declared window')
    (OUT / 'data/plan_a_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    assert len(metrics) == 24 and len(inverse) == 48 and len(cross) == 8
    assert all(np.isfinite(r[5]) for r in metrics)
    export_results()
    print('Plan A complete. New files use the plan_a_ prefix.', flush=True)


if __name__ == '__main__':
    from output import setup
    setup()
    run()
