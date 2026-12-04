"""Exploratory source regularisation and record-length sensitivity.

Only the declared regularisation strength or training endpoint varies within
each experiment. Fits share their original starts, bounds and source family.
The duration experiment scores every fit on the same later block.
"""
import hashlib
import json
import platform
import shutil
import sys

import numpy as np
import scipy

from event_extension import fit_source
from extended_models import Route, STATIONS, protocol, source_field
from plan_a import (MODELS, SCALES, COLORS, DISPLAY, FIGURE_STYLE, SCORE_COLUMNS,
                    scores, station_records, region_mask)
from output import ROOT, OUT, csvfile, table, save, plt


REGULARIZATIONS = (0., 1e-4, 1e-3, 1e-2, 1e-1, 1.)
TRAINING_ENDS = (22860, 23040, 23220, 23400)
COMMON_TIME_WINDOW = (23460, 24600)
FIT_GRID = 500
EVALUATION_GRID = 250
PARAMETER_COLUMNS = ['case', 'experiment', 'model', 'regularization', 'train_end_UTC_s',
                     'training_N', 'Aplus_m', 'Aminus_m', 'd_km', 'wplus_km', 'wminus_km',
                     'training_RMSE_m', 'data_SSE_m2', 'penalty_m2', 'penalty_fraction',
                     'scaled_prior_distance', 'scaled_smax', 'scaled_smin', 'effective_rank',
                     'active_parameter_count', 'bound_active', 'negative_amplitude_upper_bound',
                     'nfev', 'optimality', 'success', 'retry_max_evaluations']


def evaluation_mask(station, record, time_window, config):
    if station == 21418:
        return (record['t'] >= time_window[0]) & (record['t'] <= time_window[1])
    return region_mask(station, 'station holdout', record, config)


def experiment_cases(config):
    cases = []
    original_end = config['training_window_UTC_seconds'][1]
    for lam in REGULARIZATIONS:
        for model in MODELS:
            cases.append(dict(experiment='regularization', model=model,
                              regularization=lam, train_end=original_end,
                              time_window=config['temporal_holdout_UTC_seconds']))
    for train_end in TRAINING_ENDS:
        for model in MODELS:
            cases.append(dict(experiment='duration', model=model,
                              regularization=config['fitting_regularization'],
                              train_end=train_end, time_window=list(COMMON_TIME_WINDOW)))
    for index, case in enumerate(cases):
        case['case'] = index
        if case['train_end'] >= case['time_window'][0]:
            raise ValueError('Training and temporal evaluation must be disjoint')
    return cases


def fit_cases(cases, records, config):
    record = records[21418]
    maximum_training = ((record['t'] >= config['training_window_UTC_seconds'][0]) &
                        (record['t'] <= max(TRAINING_ENDS)))
    times, values = record['t'][maximum_training], record['y'][maximum_training]
    fits = {}
    for variable in (False, True):
        route = Route(21418, variable, h=FIT_GRID)
        receiver = route.receiver_map(times)
        for case in cases:
            if case['model'].startswith('D') != variable:
                continue
            key = (case['model'], case['regularization'], case['train_end'])
            if key in fits:
                continue
            selected = times <= case['train_end']
            t, y, matrix = times[selected], values[selected], receiver[selected]
            signed = case['model'].endswith('pm')
            print(f"Source sensitivity fit {case['model']}, lambda={case['regularization']:g}, "
                  f"end={case['train_end']}, N={len(t)}", flush=True)
            theta, diagnostic = fit_source(route, t, y, signed, receiver_matrix=matrix,
                                           regularization=case['regularization'])
            retry_budget = 250
            if not diagnostic['success']:
                retry_budget = 1000
                theta, diagnostic = fit_source(route, t, y, signed, receiver_matrix=matrix,
                                               regularization=case['regularization'],
                                               max_evaluations=retry_budget)
            if not diagnostic['success']:
                raise RuntimeError(f'Unconverged sensitivity fit {key}: {diagnostic}')
            residual = matrix @ source_field(route.x[1:-1], theta) - y
            active = diagnostic['active_indices']
            reference = np.array(config['fitting_reference'])
            distance = float(np.linalg.norm((theta[active] - reference[active]) / SCALES[active]))
            data_sse = float(np.dot(residual, residual))
            penalty = float(case['regularization'] * distance ** 2)
            singular = np.array(diagnostic['scaled_data_singular_values'])
            rank = int(np.sum(singular > singular[0] * 1e-6))
            negative_bound = signed and diagnostic['at_bounds'][1] == 1
            fits[key] = dict(theta=theta.tolist(), diagnostics=diagnostic,
                             training_N=len(t), training_RMSE_m=float(np.sqrt(data_sse / len(t))),
                             data_SSE_m2=data_sse, penalty_m2=penalty,
                             penalty_fraction=penalty / (data_sse + penalty),
                             scaled_prior_distance=distance, effective_rank=rank,
                             negative_amplitude_upper_bound=bool(negative_bound),
                             retry_max_evaluations=retry_budget)
    rows = []
    archived = []
    for case in cases:
        fit = fits[case['model'], case['regularization'], case['train_end']]
        diagnostic = fit['diagnostics']
        singular = diagnostic['scaled_data_singular_values']
        rows.append([case['case'], case['experiment'], case['model'], case['regularization'],
                     case['train_end'], fit['training_N'], *fit['theta'], fit['training_RMSE_m'],
                     fit['data_SSE_m2'], fit['penalty_m2'], fit['penalty_fraction'],
                     fit['scaled_prior_distance'], singular[0], singular[-1], fit['effective_rank'],
                     len(diagnostic['active_indices']), any(diagnostic['at_bounds']),
                     fit['negative_amplitude_upper_bound'], diagnostic['nfev'],
                     diagnostic['optimality'], diagnostic['success'], fit['retry_max_evaluations']])
        archived.append(dict(**case, **fit))
    csvfile('source_sensitivity_parameters', PARAMETER_COLUMNS, rows)
    (OUT/'data/source_sensitivity_fits.json').write_text(json.dumps(archived, indent=2), encoding='utf-8')
    return fits, rows


def evaluate_cases(cases, records, fits, config):
    predictions = {}
    score_rows, trace_rows = [], []
    for station in STATIONS:
        record = records[station]
        for variable in (False, True):
            route = Route(station, variable, h=EVALUATION_GRID)
            print(f'Source sensitivity predictions {station}, variable={variable}', flush=True)
            for case in cases:
                if case['model'].startswith('D') != variable:
                    continue
                key = (case['model'], case['regularization'], case['train_end'])
                prediction_key = (station, *key)
                if prediction_key not in predictions:
                    prediction, _, _ = route.simulate(record['t'], fits[key]['theta'])
                    predictions[prediction_key] = prediction
                else:
                    prediction = predictions[prediction_key]
                mask = evaluation_mask(station, record, case['time_window'], config)
                if not np.any(mask):
                    raise ValueError(f'Empty evaluation window at station {station}')
                score_rows.append([case['case'], case['experiment'], case['model'],
                                   case['regularization'], case['train_end'], station,
                                   int(record['t'][mask][0]), int(record['t'][mask][-1]),
                                   *scores(record['t'][mask], record['y'][mask], prediction[mask])])
                trace_rows.extend([case['case'], station, int(t), float(y), float(p)]
                                  for t, y, p in zip(record['t'], record['y'], prediction))
    csvfile('source_sensitivity_scores', ['case', 'experiment', 'model', 'regularization',
            'train_end_UTC_s', 'station', 'evaluation_start_UTC_s', 'evaluation_end_UTC_s',
            *SCORE_COLUMNS], score_rows)
    csvfile('source_sensitivity_predictions', ['case', 'station', 'UTC_s', 'observed_m', 'prediction_m'], trace_rows)
    return predictions, score_rows


def draw_sensitivity(parameter_rows, score_rows, experiment, key, xlabel):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for model in MODELS:
        parameters = [r for r in parameter_rows if r[1] == experiment and r[2] == model]
        x = [r[3] if experiment == 'regularization' else (r[4] - 21600) / 60 for r in parameters]
        if model.endswith('pm'):
            axes[0, 0].plot(x, [r[7] for r in parameters], 'o-', color=COLORS[model], label=DISPLAY[model])
        for ax, station in zip((axes[0, 1], axes[1, 0], axes[1, 1]), STATIONS):
            selected = [r for r in score_rows if r[1] == experiment and r[2] == model and r[5] == station]
            values = [r[3] if experiment == 'regularization' else (r[4] - 21600) / 60 for r in selected]
            ax.plot(values, [r[9] for r in selected], 'o-', color=COLORS[model], label=DISPLAY.get(model, model))
            zero = selected[0][11]
            if model == MODELS[0]:
                ax.axhline(zero, color='black', ls=':', lw=.8)
            ax.set(title=f'{station}: fixed evaluation block', ylabel='RMSE (m)')
    axes[0, 0].axhline(8, color='gray', ls='--', lw=.9, label='Upper bound')
    axes[0, 0].set(title='Negative source amplitude', ylabel=r'$A_-$ (m)')
    for ax in axes.flat:
        ax.set_xlabel(xlabel)
        if experiment == 'regularization':
            ax.set_xscale('symlog', linthresh=1e-4)
            ax.set_xticks(REGULARIZATIONS, ['0', r'$10^{-4}$', r'$10^{-3}$', r'$10^{-2}$', r'$10^{-1}$', '1'])
            ax.set_xlim(-1e-5, 1.5)
        else:
            ax.set_xticks([21, 24, 27, 30], ['06:21', '06:24', '06:27', '06:30'])
        ax.grid(alpha=.2)
        ax.legend(fontsize=11)
    save(fig, key)


def draw_waveforms(records, predictions):
    selections = [(r'$\lambda=10^{-3}$, end 06:27', 'Dpm', .001, 23220, '#ba402e'),
                  (r'$\lambda=1$, end 06:27', 'Dpm', 1., 23220, '#2474a5'),
                  (r'$\lambda=10^{-3}$, end 06:30', 'Dpm', .001, 23400, '#477a31')]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    for ax, station in zip(axes, (21418, 21413)):
        record = records[station]
        origin = 21600 if station == 21418 else 25200
        x = (record['t'] - origin) / 60
        ax.plot(x, record['y'], 'k.-', label='Observed', ms=4)
        for label, model, lam, end, color in selections:
            ax.plot(x, predictions[station, model, lam, end], label=label, color=color)
        if station == 21418:
            ax.axvline(31, color='gray', ls='--', lw=1, label='Common evaluation starts')
        ax.set(title=f'DART {station}', xlabel=f'Minutes after {"06:00" if station == 21418 else "07:00"} UTC', ylabel='Anomaly (m)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=11, ncol=2)
    save(fig, 'source_sensitivity_waveforms')


def export_results():
    repo = ROOT.parent
    for folder in ('data', 'generated', 'figures'):
        destination = repo / folder
        if destination.is_dir():
            for path in (OUT/folder).glob('source_sensitivity_*'):
                shutil.copy2(path, destination/path.name)
    if (repo/'report/figures').is_dir():
        for path in (OUT/'figures').glob('source_sensitivity_*.pdf'):
            shutil.copy2(path, repo/'report/figures'/path.name)


def run():
    config = protocol()
    cases = experiment_cases(config)
    records = station_records(config)
    fits, parameters = fit_cases(cases, records, config)
    predictions, evaluations = evaluate_cases(cases, records, fits, config)
    for experiment, title in [('regularization', 'Regularisation strength'), ('duration', 'Training end (UTC)')]:
        rows = []
        for case in cases:
            if case['experiment'] != experiment or case['model'] not in ('Cpm', 'Dpm'):
                continue
            fit = fits[case['model'], case['regularization'], case['train_end']]
            selected = [r for r in evaluations if r[0] == case['case']]
            errors = [next(r[9] for r in selected if r[5] == station) for station in STATIONS]
            setting = f"{case['regularization']:g}" if experiment == 'regularization' else f"06:{(case['train_end']-21600)//60:02}"
            rows.append([case['model'], setting, f"{fit['theta'][1]:.3f}", f"{fit['training_RMSE_m']:.3f}",
                         *[f'{e:.3f}' for e in errors], f"{fit['effective_rank']}/5",
                         'yes' if fit['negative_amplitude_upper_bound'] else 'no'])
        table('source_sensitivity_'+experiment, ['Model', title, '$A_-$ (m)', 'Train RMSE',
              '21418 RMSE', '21401 RMSE', '21413 RMSE', 'Data rank', 'Upper bound'], rows)
    with plt.rc_context(FIGURE_STYLE):
        draw_sensitivity(parameters, evaluations, 'regularization', 'source_sensitivity_regularization', r'Regularisation $\lambda$ (m²)')
        draw_sensitivity(parameters, evaluations, 'duration', 'source_sensitivity_duration', 'Training end (UTC)')
        draw_waveforms(records, predictions)
    metadata = dict(regularization_values=list(REGULARIZATIONS), training_end_UTC_seconds=list(TRAINING_ENDS),
                    common_time_holdout_UTC_seconds=list(COMMON_TIME_WINDOW),
                    regularization_training_window_UTC_seconds=config['training_window_UTC_seconds'],
                    regularization_time_holdout_UTC_seconds=config['temporal_holdout_UTC_seconds'],
                    duration_regularization=config['fitting_regularization'],
                    fit_h_m=FIT_GRID, evaluation_h_m=EVALUATION_GRID, total_cases=len(cases),
                    unique_fits=len(fits), rank_relative_tolerance=1e-6,
                    objective='Sum of squared residuals plus lambda times scaled prior distance squared',
                    interpretation='Exploratory follow-up of previously inspected observations; all settings reported',
                    duration_comparison='Fixed lambda and summed loss; adding samples changes the relative penalty weight',
                    protocol_sha256=hashlib.sha256((ROOT/'data/experiment_protocol.json').read_bytes()).hexdigest(),
                    python=sys.version, numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform())
    (OUT/'data/source_sensitivity_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    assert len(cases) == 40 and len(fits) == 36 and len(evaluations) == 120
    export_results()
    print('Source sensitivity complete. Results use the source_sensitivity_ prefix.', flush=True)
