"""Reproducible audit separating optimisation, constraints and input stability.

Every declared case and every start is retained. The training objective alone
selects a fit; temporal and station scores are computed only afterwards.
"""
import csv
import hashlib
import json
import platform
import shutil
import sys
import time

import numpy as np
import scipy
from scipy.stats import qmc

from extended_models import Route, protocol, source_field
from inverse_solver import SourceInverse, PRIOR, SCALE, LOWER, UPPER
from output import ROOT, OUT, csvfile, table, save, plt
from plan_a import MODELS, DISPLAY, COLORS, FIGURE_STYLE, station_records, scores, region_mask

SEED=20261204
ENDS=(22860,23040,23220,23400)
COMMON=(23460,24600)
NSTART=24
PROFILE_AMPLITUDES=(0.,.5,1.,2.,3.,4.,6.,7.,8.)
PERTURBATIONS=(.005,.02)
PROTOCOL=dict(seed=SEED,fit_h_m=500,evaluation_h_m=250,multistart_count=NSTART,
              secondary_start_count=12,perturbation_start_count=4,
              algorithms=['joint_analytic','bounded_variable_projection','differential_evolution_then_projection'],
              reference_endpoints=[23220,23400],duration_endpoints=list(ENDS),
              fully_audited_groups=['reference','duration_raw'],
              regularization=.001,negative_upper_bounds=[6.,8.,12.,16.],
              negative_priors=[0.,2.,4.],prior_weights=[.001,.1],
              profile_amplitudes=list(PROFILE_AMPLITUDES),
              perturbation_RMS_m=list(PERTURBATIONS),perturbation_directions=6,
              common_time_window=list(COMMON),near_optimal_relative_tolerance=.001,
              comparison_tolerance=1e-6,rank_relative_tolerances=[1e-4,1e-6,1e-8],
              selection='Lowest converged training objective only; no evaluation-score selection',
              interpretation='Exploratory retrospective numerical audit; stress directions are not confidence intervals',
              global_search_budget=dict(popsize=10,maxiter=100),
              constraints='Only the stated negative amplitude bound or prior changes; all scales stay fixed',
              duration_normalization='lambda_N = .001*N/20; raw summed-loss controls also retained')


def starts(count=NSTART):
    values=qmc.LatinHypercube(5,seed=SEED).random(count-2)
    return [PRIOR.copy(),np.array([4.,1.,100.,100.,70.]),
            *[LOWER+row*(UPPER-LOWER) for row in values]]


def make_cases():
    cases=[]
    def add(group,model,end,lam=.001,upper=8.,prior=2.,fixed=None,tag=''):
        case=dict(id=len(cases),group=group,model=model,end=end,lam=lam,
                  upper=upper,prior=prior,fixed=fixed,tag=tag)
        cases.append(case)
        return case
    for end in (23220,23400):
        for model in MODELS:add('reference',model,end)
    for end in ENDS:
        for model in MODELS:
            if end not in (23220,23400):add('duration_raw',model,end)
            if end!=23220:add('duration_normalized',model,end,lam=.001*((end-22080)//60+1)/20)
    for end in (23220,23400):
        for model in ('Cpm','Dpm'):
            for upper in (6.,12.,16.):add('bound',model,end,upper=upper)
            for lam in (.001,.1):
                for prior in (0.,2.,4.):
                    if lam==.001 and prior==2.:continue
                    add('prior',model,end,lam=lam,prior=prior)
            for amplitude in PROFILE_AMPLITUDES:
                add('profile',model,end,fixed=amplitude)
    return cases


def run():
    started=time.perf_counter()
    config=protocol();records=station_records(config)
    source_checksum=hashlib.sha256((ROOT/'data/experiment_protocol.json').read_bytes()).hexdigest()
    declared=dict(**PROTOCOL,original_protocol_sha256=source_checksum,
                  python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform())
    # Write the declared design before any audit fits or transfer evaluations.
    (OUT/'data/inverse_stability_protocol.json').write_text(json.dumps(declared,indent=2),encoding='utf-8')
    cases=make_cases();all_starts=starts();trials=[];selected={};problems={};maps={};routes={}
    t=records[21418]['t'];y=records[21418]['y']
    for variable in (False,True):
        route=Route(21418,variable,h=500)
        routes[variable]=route
        print(f'Inverse stability receiver map: variable={variable}',flush=True)
        maps[variable]=route.receiver_map(t)

    def solve_case(case,observations=None,start_count=None):
        variable=case['model'].startswith('D');signed=case['model'].endswith('pm')
        mask=t<=case['end'];prior=PRIOR.copy();prior[1]=case['prior']
        problem=SourceInverse(routes[variable].x[1:-1],maps[variable][mask],
                              y[mask] if observations is None else observations,signed,
                              lam=case['lam'],prior=prior,negative_upper=case['upper'],
                              fixed_negative=case['fixed'])
        reference=next((c for c in cases if c['group']=='reference' and c['model']==case['model'] and c['end']==case['end']),None)
        audited=case['group'] in ('reference','duration_raw')
        seeds=all_starts[:NSTART if audited else 12]
        if start_count is not None:seeds=all_starts[:start_count]
        if reference and reference['id'] in selected and case['group']!='reference':
            seeds=[np.array(selected[reference['id']]['theta']),*seeds[1:]]
        if case['group']=='duration_normalized':
            raw=next((c for c in cases if c['group'] in ('reference','duration_raw') and c['model']==case['model'] and c['end']==case['end']),None)
            if raw and raw['id'] in selected:
                seeds=[np.array(selected[raw['id']]['theta']),*seeds[1:]]
        methods=('joint','projected') if audited else ('projected',)
        candidates=[]
        for method in methods:
            for i,start in enumerate(seeds):
                answer=problem.solve(start,method)
                answer.update(case=case['id'],start=i)
                trials.append(answer);candidates.append(answer)
        if audited:
            answer=problem.global_search(SEED+case['id'])
            answer.update(case=case['id'],start=-1)
            trials.append(answer);candidates.append(answer)
        converged=[a for a in candidates if a['success']]
        if not converged:raise RuntimeError(f'No converged fit: {case}')
        best=min(converged,key=lambda a:a['objective'])
        if any(a['objective']<best['objective']-1e-6*max(1.,best['objective']) for a in candidates if not a['success']):
            raise RuntimeError(f'An unconverged candidate improves the selected fit: {case}')
        return best,problem

    for case in cases:
        print(f"Inverse stability {case['id']+1}/{len(cases)} {case['group']} {case['model']} end={case['end']}",flush=True)
        selected[case['id']],problems[case['id']]=solve_case(case)

    perturbations=[];perturbation_rows=[]
    for case in [c for c in cases if c['group']=='reference']:
        mask=t<=case['end'];base_y=y[mask]
        rng=np.random.default_rng(SEED+1000+case['id'])
        directions=rng.normal(size=(6,len(base_y)))
        directions/=np.sqrt(np.mean(directions**2,axis=1))[:,None]
        for epsilon in PERTURBATIONS:
            for draw,direction in enumerate(directions):
                stress=dict(case,id=len(cases)+len(perturbations),group='perturbation',
                            parent=case['id'],epsilon=epsilon,draw=draw)
                perturbed=base_y+epsilon*direction
                answer,problem=solve_case(stress,perturbed,start_count=4)
                selected[stress['id']]=answer;problems[stress['id']]=problem
                perturbations.append(stress)
                perturbation_rows.extend([stress['id'],int(tt),float(yy),float(ee),float(pp)]
                                         for tt,yy,ee,pp in zip(t[mask],base_y,epsilon*direction,perturbed))
        print(f"Input stress complete: {case['model']} end={case['end']}",flush=True)
    cases.extend(perturbations)
    csvfile('inverse_stability_perturbations',['case','UTC_s','original_m','perturbation_m','perturbed_m'],perturbation_rows)

    parameter_rows=[];jacobian_rows=[];method_rows=[]
    for case in cases:
        answer=selected[case['id']];problem=problems[case['id']];theta=np.array(answer['theta'])
        jac=problem.data_jacobian(theta);singular=np.linalg.svd(jac,compute_uv=False)
        active=problem.active
        bound=bool(np.any(np.isclose(theta[active],problem.lower[active],atol=1e-5)) or
                   np.any(np.isclose(theta[active],problem.upper[active],atol=1e-5)))
        parameter_rows.append([case['id'],case['group'],case['model'],case['end'],len(problem.y),
                               case['lam'],case['upper'],case['prior'],case.get('fixed'),
                               *theta,answer['objective'],answer['data_SSE'],
                               np.sqrt(answer['data_SSE']/len(problem.y)),
                               answer['objective']-answer['data_SSE'],bound,
                               *[int(np.sum(singular>tol*singular[0])) for tol in (1e-4,1e-6,1e-8)],
                               singular[0],singular[-1],answer['success'],answer['method'],
                               case.get('parent'),case.get('epsilon'),case.get('draw')])
        if case['group'] in ('reference','duration_raw'):
            q=theta[active]/SCALE[active]
            for step in (1e-5,1e-6):
                finite=[]
                for j in range(len(active)):
                    delta=np.zeros_like(q);delta[j]=step
                    plus=problem.residual(problem.expand(q+delta))[:len(problem.y)]
                    minus=problem.residual(problem.expand(q-delta))[:len(problem.y)]
                    finite.append((plus-minus)/(2*step))
                finite=np.column_stack(finite)
                sv=np.linalg.svd(finite,compute_uv=False)
                jacobian_rows.append([case['id'],case['model'],case['end'],step,
                                      np.linalg.norm(jac-finite)/max(np.linalg.norm(jac),1e-15),
                                      np.linalg.norm(singular-sv)/max(np.linalg.norm(singular),1e-15),
                                      int(np.sum(sv>1e-6*sv[0]))])
            local=[a for a in trials if a['case']==case['id']]
            for method in ('joint','projected','global_projected'):
                candidates=[a for a in local if a['method']==method]
                good=[a for a in candidates if a['success']]
                best=min(good,key=lambda a:a['objective'])
                hit=sum(a['success'] and a['objective']<=answer['objective']+1e-6*max(1.,answer['objective']) for a in candidates)
                method_rows.append([case['id'],case['model'],case['end'],method,len(candidates),len(good),hit,
                                    best['objective'],(best['objective']-answer['objective'])/max(1.,answer['objective']),
                                    sum(a['elapsed_s'] for a in candidates)])
    csvfile('inverse_stability_parameters', ['case','group','model','train_end_UTC_s','training_N','lambda_m2',
            'negative_upper_m','negative_prior_m','fixed_negative_m','Aplus_m','Aminus_m','d_km','wplus_km','wminus_km',
            'objective_m2','data_SSE_m2','training_RMSE_m','penalty_m2','any_bound_active',
            'rank_1e-4','rank_1e-6','rank_1e-8','scaled_smax','scaled_smin','success','selected_method',
            'parent','perturbation_RMS_m','draw'],parameter_rows)
    csvfile('inverse_stability_methods',['case','model','train_end_UTC_s','method','attempts','converged',
            'near_best_hits','best_objective_m2','relative_objective_gap','total_seconds'],method_rows)
    csvfile('inverse_stability_jacobians',['case','model','train_end_UTC_s','centered_step',
            'relative_jacobian_error','relative_spectrum_error','finite_difference_rank'],jacobian_rows)
    trial_rows=[[a['case'],a['method'],a['start'],a['objective'],a['data_SSE'],a['success'],
                 a['status'],a['nfev'],a['optimality'],a['elapsed_s'],*a['theta'],
                 a.get('global_evaluations'),a.get('global_budget_converged')] for a in trials]
    csvfile('inverse_stability_trials',['case','method','start','objective_m2','data_SSE_m2','success','status',
            'nfev','optimality','seconds','Aplus_m','Aminus_m','d_km','wplus_km','wminus_km',
            'global_evaluations','global_budget_converged'],trial_rows)
    (OUT/'data/inverse_stability_fits.json').write_text(json.dumps([
        dict(**case,fit=selected[case['id']]) for case in cases],indent=2),encoding='utf-8')
    evaluate(cases,selected,trials,records,config,routes,maps)
    figures(cases,selected,trials,method_rows)
    report_tables()
    summary=dict(total_cases=len(cases),reference_cases=8,fully_audited_cases=16,perturbation_cases=len(perturbations),
                 total_optimizations=len(trials),converged_optimizations=sum(a['success'] for a in trials),
                 elapsed_seconds=time.perf_counter()-started)
    (OUT/'data/inverse_stability_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    export()
    print(json.dumps(summary),flush=True)


def evaluate(cases,selected,trials,records,config,routes,maps):
    score_rows=[];prediction_rows=[];stress_rows=[];near_rows=[]
    for station,record in records.items():
        for variable in (False,True):
            route=routes[variable] if station==21418 else Route(station,variable,h=500)
            matrix=maps[variable] if station==21418 else route.receiver_map(record['t'])
            predictions={}
            relevant=[c for c in cases if c['model'].startswith('D')==variable]
            fields=np.column_stack([source_field(route.x[1:-1],selected[c['id']]['theta']) for c in relevant])
            values=matrix@fields
            for index,case in enumerate(relevant):
                prediction=values[:,index];predictions[case['id']]=prediction
                mask=((record['t']>=COMMON[0])&(record['t']<=COMMON[1])) if station==21418 else region_mask(station,'station holdout',record,config)
                score_rows.append([case['id'],station,500,*scores(record['t'][mask],record['y'][mask],prediction[mask])])
                if case['group']=='reference':
                    prediction_rows.extend([case['id'],station,500,int(tt),float(yy),float(pp)]
                                           for tt,yy,pp in zip(record['t'],record['y'],prediction))
                if case['group']=='perturbation':
                    parent=case['parent'];base=np.array(selected[parent]['theta']);theta=np.array(selected[case['id']]['theta'])
                    delta=prediction[mask]-predictions[parent][mask]
                    stress_rows.append([case['id'],parent,station,case['epsilon'],case['draw'],
                                        np.linalg.norm((theta-base)/SCALE),float(np.max(np.abs((theta-base)/SCALE))),
                                        np.sqrt(np.mean(delta**2)),np.max(np.abs(delta))])
            for case in [c for c in relevant if c['group']=='reference']:
                cutoff=selected[case['id']]['objective']*(1+PROTOCOL['near_optimal_relative_tolerance'])
                near=[a for a in trials if a['case']==case['id'] and a['success'] and a['objective']<=cutoff]
                fitted=matrix@np.column_stack([source_field(route.x[1:-1],a['theta']) for a in near])
                mask=((record['t']>=COMMON[0])&(record['t']<=COMMON[1])) if station==21418 else region_mask(station,'station holdout',record,config)
                spread=np.max(fitted[mask],axis=1)-np.min(fitted[mask],axis=1)
                theta=np.array([a['theta'] for a in near])
                near_rows.append([case['id'],station,len(near),np.max(np.ptp(theta/SCALE,axis=0)),
                                  np.sqrt(np.mean(spread**2)),np.max(spread)])
    csvfile('inverse_stability_scores',['case','station','h_m','N','RMSE_m','MAE_m','zero_RMSE_m','NRMSE','skill',
            'crest_error_m','crest_time_error_s','trough_error_m','trough_time_error_s'],score_rows)
    csvfile('inverse_stability_predictions',['case','station','h_m','UTC_s','observed_m','prediction_m'],prediction_rows)
    csvfile('inverse_stability_perturbation_response',['case','parent','station','input_RMS_m','draw',
            'scaled_parameter_l2_change','max_scaled_parameter_change','prediction_RMS_change_m','prediction_max_change_m'],stress_rows)
    csvfile('inverse_stability_near_optima',['case','station','near_optimal_count','max_scaled_parameter_range',
            'prediction_envelope_RMS_width_m','prediction_envelope_max_width_m'],near_rows)
    # Independent fine-grid time stepping checks every reference source, not
    # just a selected favourable model. Other sensitivity comparisons use the
    # exact 500 m semidiscrete receiver maps and are labelled accordingly.
    fine=[]
    for station,record in records.items():
        mask=((record['t']>=COMMON[0])&(record['t']<=COMMON[1])) if station==21418 else region_mask(station,'station holdout',record,config)
        for variable in (False,True):
            route=Route(station,variable,h=250)
            for case in [c for c in cases if c['group']=='reference' and c['model'].startswith('D')==variable]:
                p,dt,steps=route.simulate(record['t'],selected[case['id']]['theta'])
                fine.append([case['id'],station,250,*scores(record['t'][mask],record['y'][mask],p[mask]),dt,steps])
        print(f'Inverse stability fine-grid evaluation {station}',flush=True)
    csvfile('inverse_stability_fine_scores',['case','station','h_m','N','RMSE_m','MAE_m','zero_RMSE_m','NRMSE','skill',
            'crest_error_m','crest_time_error_s','trough_error_m','trough_time_error_s','dt_s','steps'],fine)


def figures(cases,selected,trials,method_rows):
    with plt.rc_context(FIGURE_STYLE):
        fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
        for ax,model in zip(axes.flat,MODELS):
            for end,ls in ((23220,'-'),(23400,'--')):
                case=next(c for c in cases if c['group']=='reference' and c['model']==model and c['end']==end)
                best=selected[case['id']]['objective']
                for method,color in (('joint','#2474a5'),('projected','#ba402e')):
                    values=sorted(max((a['objective']-best)/max(1.,best),1e-12) for a in trials if a['case']==case['id'] and a['method']==method)
                    ax.semilogy(range(1,len(values)+1),values,ls,color=color,label=f'{method}, 06:{(end-21600)//60:02}')
            ax.axhline(1e-6,color='black',ls=':',lw=.8)
            ax.set(title=DISPLAY.get(model,model),xlabel='Starts sorted by objective',ylabel='Relative objective gap')
            ax.legend(fontsize=9);ax.grid(alpha=.2)
        save(fig,'inverse_stability_multistart')

        fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
        for col,model in enumerate(('Cpm','Dpm')):
            for end,ls in ((23220,'-'),(23400,'--')):
                baseline=next(c for c in cases if c['group']=='reference' and c['model']==model and c['end']==end)
                bound=[baseline]+[c for c in cases if c['group']=='bound' and c['model']==model and c['end']==end]
                bound.sort(key=lambda c:c['upper'])
                axes[0,col].plot([c['upper'] for c in bound],[selected[c['id']]['theta'][1] for c in bound],ls+'o',color=COLORS[model],label=f'end 06:{(end-21600)//60:02}')
                for lam,color in ((.001,'#2474a5'),(.1,'#ba402e')):
                    prior=[c for c in cases if c['group']=='prior' and c['model']==model and c['end']==end and c['lam']==lam]
                    if lam==.001:prior.append(baseline)
                    prior.sort(key=lambda c:c['prior'])
                    axes[1,col].plot([c['prior'] for c in prior],[selected[c['id']]['theta'][1] for c in prior],ls+'o',color=color,label=rf'$\lambda={lam:g}$, end {(end-21600)//60:02}')
            axes[0,col].plot([6,16],[6,16],':',color='gray',label='Fitted amplitude = bound')
            axes[0,col].set(title=DISPLAY[model]+': bound sensitivity',xlabel=r'Upper bound on $A_-$ (m)',ylabel=r'Fitted $A_-$ (m)')
            axes[1,col].set(title=DISPLAY[model]+': prior sensitivity',xlabel=r'Prior centre for $A_-$ (m)',ylabel=r'Fitted $A_-$ (m)')
        for ax in axes.flat:ax.grid(alpha=.2);ax.legend(fontsize=10)
        save(fig,'inverse_stability_constraints')

        fig,axes=plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
        for ax,model in zip(axes,('Cpm','Dpm')):
            for end,ls in ((23220,'-'),(23400,'--')):
                base=next(c for c in cases if c['group']=='reference' and c['model']==model and c['end']==end)
                prof=[c for c in cases if c['group']=='profile' and c['model']==model and c['end']==end]
                best=selected[base['id']]['objective'];n=(end-22080)//60+1
                points=sorted([(c['fixed'],(selected[c['id']]['objective']-best)/n) for c in prof]+
                              [(selected[base['id']]['theta'][1],0.)])
                ax.plot([p[0] for p in points],[p[1] for p in points],ls+'o',color=COLORS[model],label=f'end 06:{(end-21600)//60:02}')
                ax.axvline(selected[base['id']]['theta'][1],color=COLORS[model],ls=ls,alpha=.25)
            ax.set(title=DISPLAY[model],xlabel=r'Fixed negative amplitude $A_-$ (m)',ylabel=r'Profile excess objective / $N$ (m$^2$)')
            ax.grid(alpha=.2);ax.legend()
        save(fig,'inverse_stability_profiles')

        metrics=np.genfromtxt(OUT/'data/inverse_stability_scores.csv',delimiter=',',names=True)
        fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
        for col,model in enumerate(('Cpm','Dpm')):
            for normalized,color,ls in ((False,COLORS[model],'-'),(True,'#2474a5','--')):
                chosen=[]
                for end in ENDS:
                    group='reference' if end==23220 or (end==23400 and not normalized) else ('duration_normalized' if normalized else 'duration_raw')
                    chosen.append(next(c for c in cases if c['group']==group and c['model']==model and c['end']==end))
                x=[(end-21600)/60 for end in ENDS]
                label='Fixed mean-loss weight' if normalized else 'Fixed summed-loss weight'
                axes[0,col].plot(x,[selected[c['id']]['theta'][1] for c in chosen],ls+'o',color=color,label=label)
                values=[float(metrics[(metrics['case']==c['id'])&(metrics['station']==21418)]['RMSE_m'][0]) for c in chosen]
                axes[1,col].plot(x,values,ls+'o',color=color,label=label)
            axes[0,col].axhline(8,color='gray',ls=':',lw=.8)
            axes[0,col].set(title=DISPLAY[model]+': negative amplitude',ylabel=r'$A_-$ (m)')
            zero=float(metrics[(metrics['case']==0)&(metrics['station']==21418)]['zero_RMSE_m'][0])
            axes[1,col].axhline(zero,color='black',ls=':',lw=.8,label='Zero anomaly')
            axes[1,col].set(title=DISPLAY[model]+': common later block',ylabel='RMSE (m)')
        for ax in axes.flat:
            ax.set_xticks([21,24,27,30],['06:21','06:24','06:27','06:30'])
            ax.set_xlabel('Training end (UTC)');ax.grid(alpha=.2);ax.legend(fontsize=10)
        save(fig,'inverse_stability_duration')

        response=np.genfromtxt(OUT/'data/inverse_stability_perturbation_response.csv',delimiter=',',names=True)
        refs=[c for c in cases if c['group']=='reference']
        fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
        labels=[DISPLAY.get(c['model'],c['model'])+'\n'+f"06:{(c['end']-21600)//60:02}" for c in refs]
        for col,epsilon in enumerate(PERTURBATIONS):
            part=response[(response['station']==21418)&np.isclose(response['input_RMS_m'],epsilon)]
            for row,key in ((0,'scaled_parameter_l2_change'),(1,'prediction_RMS_change_m')):
                heights=[max(part[part['parent']==c['id']][key]) for c in refs]
                axes[row,col].bar(range(len(refs)),heights,color=[COLORS[c['model']] for c in refs])
                axes[row,col].set_xticks(range(len(refs)),labels,fontsize=10)
                axes[row,col].set(title=f'Input RMS perturbation {epsilon:g} m',ylabel='Maximum scaled parameter change' if row==0 else 'Maximum later-trace RMS change (m)')
                axes[row,col].grid(axis='y',alpha=.2)
        save(fig,'inverse_stability_perturbations')
    table('inverse_stability_methods',['Model','End','Method','Converged','Near-best','Objective'],
          [[DISPLAY.get(r[1],r[1]),f'06:{(r[2]-21600)//60:02}',r[3],f'{r[5]}/{r[4]}',r[6],f'{r[7]:.7f}'] for r in method_rows])


def report_tables():
    """Generate the compact manuscript tables from the complete audit records."""
    def read(name):
        with (OUT/'data'/f'inverse_stability_{name}.csv').open(newline='',encoding='utf-8') as stream:
            return list(csv.DictReader(stream))
    parameters=read('parameters');metrics=read('scores');methods=read('methods');responses=read('perturbation_response')
    labels={'C+':r'\Cp','D+':r'\Dp','Cpm':r'\Cs','Dpm':r'\Ds'}
    def utc(end):return f'06:{(int(end)-21600)//60:02}'
    def score(case,station='21418'):
        return float(next(x for x in metrics if x['case']==case['case'] and x['station']==station)['RMSE_m'])
    def number(value):
        if abs(value)>=.0001:return f'{value:.5f}'
        mantissa,exponent=f'{value:.2e}'.split('e')
        return rf'${mantissa}\times10^{{{int(exponent)}}}$'
    refs=[p for p in parameters if p['group']=='reference']
    rows=[]
    for p in refs:
        chosen=[m for m in methods if m['case']==p['case']]
        joint=next(m for m in chosen if m['method']=='joint')
        vp=next(m for m in chosen if m['method']=='projected')
        gap=max(float(m['relative_objective_gap']) for m in chosen)
        rows.append([labels[p['model']],utc(p['train_end_UTC_s']),f"{float(p['objective_m2']):.7f}",
                     joint['near_best_hits']+'/24',vp['near_best_hits']+'/24',number(gap)])
    table('inverse_stability_solver_summary',['Model','End',r'$J_\star$', 'Joint hits','VP hits','Method gap'],rows)
    rows=[]
    for p in refs:
        if not p['model'].endswith('pm'):continue
        chosen=[p]+[v for v in parameters if v['group']=='bound' and v['model']==p['model'] and v['train_end_UTC_s']==p['train_end_UTC_s']]
        chosen.sort(key=lambda v:float(v['negative_upper_m']))
        rows.append([labels[p['model']],utc(p['train_end_UTC_s']),*[f"{float(v['Aminus_m']):.4f}" for v in chosen]])
    table('inverse_stability_bounds',['Model','End','6 m','8 m','12 m','16 m'],rows)
    rows=[]
    for p in refs:
        values=[]
        for key in ('scaled_parameter_l2_change','prediction_RMS_change_m'):
            for epsilon in PERTURBATIONS:
                group=[r for r in responses if r['parent']==p['case'] and r['station']=='21418' and float(r['input_RMS_m'])==epsilon]
                values.append(number(max(float(r[key]) for r in group)))
        rows.append([labels[p['model']],utc(p['train_end_UTC_s']),*values])
    table('inverse_stability_input_summary',['Model','End',r'$\Delta z$, 5 mm',r'$\Delta z$, 20 mm',r'$\Delta p$, 5 mm',r'$\Delta p$, 20 mm'],rows)
    rows=[]
    for model in ('Cpm','Dpm'):
        for end in ENDS:
            raw=next(p for p in parameters if p['model']==model and int(p['train_end_UTC_s'])==end and p['group'] in ('reference','duration_raw'))
            normalized=next(p for p in parameters if p['model']==model and int(p['train_end_UTC_s'])==end and p['group']==('reference' if end==23220 else 'duration_normalized'))
            rows.append([labels[model],utc(end),raw['training_N'],f"{float(raw['Aminus_m']):.3f}",f"{float(raw['training_RMSE_m']):.3f}",
                         f'{score(raw):.4f}',f'{score(normalized):.4f}',raw['rank_1e-6']+'/5'])
    table('inverse_stability_duration',['Model','End','$N$','$A_-$','Train','Later raw','Later norm.','Rank'],rows)


def export():
    repo=ROOT.parent
    for folder in ('data','generated','figures'):
        for path in (OUT/folder).glob('inverse_stability_*'):
            shutil.copy2(path,repo/folder/path.name)
    for path in (OUT/'figures').glob('inverse_stability_*.pdf'):
        shutil.copy2(path,repo/'report/figures'/path.name)
