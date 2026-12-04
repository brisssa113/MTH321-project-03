"""Declared source-continuation and known-truth model-discrepancy controls."""
import hashlib
import json
import shutil
import sys
import platform
import numpy as np
import scipy
from scipy.interpolate import RegularGridInterpolator
from arrival import EARLY
from extended_models import Route, STATIONS, RELEASE, source_field, protocol
from inverse_solver import SourceInverse, SCALE
from inverse_stability import starts
from plan_a import station_records, region_mask, FIGURE_STYLE
from output import ROOT, OUT, csvfile, table, save, plt

FACTORS=(.25,1.,2.)
ENDS=(23220,23400)
TRUTH=np.array([4.,1.8,60.,55.,45.])
SEED=20261205

def coordinates(station,x):
    def xyz(point):
        a,b=np.deg2rad(point)
        return np.array([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)])
    p=xyz(EARLY);q=xyz(STATIONS[station][:2]);angle=np.arccos(np.clip(p@q,-1,1))
    tangent=(q-np.cos(angle)*p)/np.sin(angle)
    x=np.asarray(x)/6371000
    r=np.cos(x[:,None])*p+np.sin(x[:,None])*tangent
    return np.rad2deg(np.arctan2(r[:,2],np.hypot(r[:,0],r[:,1]))),np.rad2deg(np.arctan2(r[:,1],r[:,0]))

def fit(route,matrix,y,signed,tag,trials):
    problem=SourceInverse(route.x[1:-1],matrix,y,signed)
    candidates=[]
    for method in ('joint','projected'):
        for index,start in enumerate(starts()):
            answer=problem.solve(start,method);answer.update(case=tag,start=index)
            candidates.append(answer);trials.append(answer)
    answer=problem.global_search(SEED+tag);answer.update(case=tag,start=-1)
    candidates.append(answer);trials.append(answer)
    good=[a for a in candidates if a['success']]
    if not good:raise RuntimeError(f'No converged source fit {tag}')
    best=min(good,key=lambda a:a['objective'])
    if any(a['objective']<best['objective']-1e-6 for a in candidates if not a['success']):
        raise RuntimeError('Unconverged improving candidate')
    return best

def masks(station,record,config):
    if station==21418:return (record['t']>=23460)&(record['t']<=24600)
    return region_mask(station,'station holdout',record,config)

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))

def run():
    config=protocol();records=station_records(config);trials=[]
    design=dict(seed=SEED,source_factors=list(FACTORS),transition_m=100000,
                endpoints_UTC_s=list(ENDS),fit_h_m=500,event_evaluation_h_m=500,
                fine_check_h_m=250,starts_per_local_method=24,regularization=.001,
                population_search=dict(maxiter=100,popsize=10),
                synthetic_truth=TRUTH.tolist(),synthetic_truth_models=['C','D'],
                synthetic_noise_sd_m=[0.,.01],synthetic_train_UTC_s=[22080,24300],
                synthetic_generator='C: analytic dAlembert; D: RK4 125 m, checked against 250 m',
                synthetic_station_evaluation='Original 50-point station windows; full-wave calibration at 21418',
                selection='Training objective only; every declared control is retained',
                interpretation='Positive coefficient scenarios, not reconstructed coastal bathymetry; synthetic truth is conditional, not the event truth',
                python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
                inputs={p:hashlib.sha256((ROOT/'data'/p).read_bytes()).hexdigest() for p in ('etopo_region.csv','etopo_source_region.csv','experiment_protocol.json')})
    (OUT/'data/source_structure_protocol.json').write_text(json.dumps(design,indent=2),encoding='utf-8')
    t=records[21418]['t'];y=records[21418]['y'];fits=[];maps={};routes={}
    for factor in FACTORS:
        route=Route(21418,True,h=500,left_depth_factor=factor)
        matrix=route.receiver_map(t);maps[factor]=matrix;routes[factor]=route
        for end in ENDS:
            for signed in (False,True):
                case=dict(id=len(fits),factor=factor,end=end,model='Dpm' if signed else 'D+')
                m=t<=end
                case['fit']=fit(route,matrix[m],y[m],signed,case['id'],trials)
                fits.append(case)
        print('Source continuation fitted',factor,flush=True)
    parameter_rows=[[c['id'],c['factor'],c['end'],c['model'],*c['fit']['theta'],c['fit']['objective'],c['fit']['data_SSE'],
                     np.sqrt(c['fit']['data_SSE']/np.sum(t<=c['end']))] for c in fits]
    csvfile('source_structure_parameters',['case','factor','end_UTC_s','model','Aplus_m','Aminus_m','d_km','wplus_km','wminus_km','objective_m2','SSE_m2','train_RMSE_m'],parameter_rows)
    event_rows=[];trace_rows=[];fine_rows=[]
    for station,record in records.items():
        m=masks(station,record,config)
        for factor in FACTORS:
            route=routes[factor] if station==21418 else Route(station,True,h=500,left_depth_factor=factor)
            matrix=maps[factor] if station==21418 else route.receiver_map(record['t'])
            fine=Route(station,True,h=250,left_depth_factor=factor)
            for case in [c for c in fits if c['factor']==factor]:
                base=next(c for c in fits if c['factor']==1 and c['model']==case['model'] and c['end']==case['end'])
                for kind,theta in [('fixed',base['fit']['theta']),('refit',case['fit']['theta'])]:
                    prediction=matrix@source_field(route.x[1:-1],theta)
                    event_rows.append([case['id'],station,kind,500,rmse(prediction[m],record['y'][m])])
                    trace_rows.extend([case['id'],station,kind,int(tt),float(yy),float(pp)] for tt,yy,pp in zip(record['t'],record['y'],prediction))
                    if kind=='refit':
                        z,_,_=fine.simulate(record['t'],theta)
                        fine_rows.append([case['id'],station,rmse(z[m],record['y'][m]),np.max(np.abs(z[m]-prediction[m]))])
        print('Source continuation evaluated',station,flush=True)
    csvfile('source_structure_scores',['case','station','source_mode','h_m','RMSE_m'],event_rows)
    csvfile('source_structure_predictions',['case','station','source_mode','UTC_s','observed_m','prediction_m'],trace_rows)
    csvfile('source_structure_fine_checks',['case','station','fine_RMSE_m','max_trace_difference_m'],fine_rows)
    geographic(fits)
    synthetic(records,config,trials)
    csvfile('source_structure_trials',['case','method','start','objective_m2','SSE_m2','success','nfev','optimality','Aplus_m','Aminus_m','d_km','wplus_km','wminus_km'],
            [[a['case'],a['method'],a['start'],a['objective'],a['data_SSE'],a['success'],a['nfev'],a['optimality'],*a['theta']] for a in trials])
    (OUT/'data/source_structure_fits.json').write_text(json.dumps(fits,indent=2),encoding='utf-8')
    rows=[]
    for c in fits:
        if c['model']!='Dpm':continue
        errors=[next(r[4] for r in event_rows if r[0]==c['id'] and r[1]==st and r[2]=='refit') for st in STATIONS]
        fixed=next(r[4] for r in event_rows if r[0]==c['id'] and r[1]==21418 and r[2]=='fixed')
        rows.append([f"{c['factor']:g}",f"06:{(c['end']-21600)//60:02}",f"{c['fit']['theta'][1]:.3f}",f'{fixed:.3f}',*[f'{v:.3f}' for v in errors]])
    table('source_structure_event',['Factor','End','$A_-$','21418 fixed','21418 refit','21401 refit','21413 refit'],rows)
    with plt.rc_context(FIGURE_STYLE):
        fig,axes=plt.subplots(1,3,figsize=(12,3.7),constrained_layout=True)
        for factor,color in zip(FACTORS,('#2474a5','#333333','#ba402e')):
            route=routes[factor];keep=(route.x>=-250000)&(route.x<=150000)
            axes[0].plot(route.x[keep]/1000,route.H[keep],color=color,label=f'factor {factor:g}')
            c=next(c for c in fits if c['factor']==factor and c['model']=='Dpm' and c['end']==23220)
            for ax,st in zip(axes[1:],(21418,21413)):
                data=[r for r in trace_rows if r[0]==c['id'] and r[1]==st and r[2]=='refit']
                origin=21600 if st==21418 else 25200
                ax.plot([(r[3]-origin)/60 for r in data],[r[5] for r in data],color=color,label=f'factor {factor:g}')
        axes[0].set(xlabel='Source coordinate (km)',ylabel='Depth (m)',title='21418: coefficient scenarios')
        for ax,st in zip(axes[1:],(21418,21413)):
            record=records[st];origin=21600 if st==21418 else 25200
            ax.plot((record['t']-origin)/60,record['y'],'k.',ms=3,label='Observed')
            ax.set(xlabel=f'Minutes after {"06:00" if st==21418 else "07:00"}',ylabel='Anomaly (m)',title=f'{st}: refitted signed source')
        for ax in axes:ax.legend(fontsize=9);ax.grid(alpha=.2)
        save(fig,'source_structure_continuation')
    summary=dict(event_cases=len(fits),synthetic_cases=8,optimizations=len(trials),converged=sum(a['success'] for a in trials))
    (OUT/'data/source_structure_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for folder in ('data','generated','figures'):
        for path in (OUT/folder).glob('source_structure_*'):shutil.copy2(path,ROOT.parent/folder/path.name)
    for path in (OUT/'figures').glob('source_structure_*.pdf'):shutil.copy2(path,ROOT.parent/'report/figures'/path.name)
    print('Source structure complete',json.dumps(summary),flush=True)

def geographic(fits):
    raw=np.loadtxt(ROOT/'data/etopo_source_region.csv',delimiter=',',skiprows=2)
    lat,lon=np.unique(raw[:,0]),np.unique(raw[:,1])
    grid=RegularGridInterpolator((lat,lon),raw[:,2].reshape(len(lat),len(lon)),bounds_error=True)
    x=-np.arange(0,340001,1000.);rows=[];traces=[]
    for station in STATIONS:
        la,lo=coordinates(station,x);depth=-grid(np.c_[la,lo]);indices=np.flatnonzero(depth<=0)
        first=float(-x[indices[0]]/1000) if len(indices) else None
        rows.append([station,first,*np.interp([-100000,-50000,0],x[::-1],depth[::-1])])
        traces.extend([station,float(xx),float(a),float(b),float(h)] for xx,a,b,h in zip(x,la,lo,depth))
    csvfile('source_structure_geography',['station','first_nonpositive_distance_km','H_minus100km_m','H_minus50km_m','H0_m'],rows)
    csvfile('source_structure_backward_transects',['station','x_m','latitude','longitude','depth_m'],traces)

def synthetic(records,config,trials):
    times={st:r['t'] for st,r in records.items()};train=times[21418]<=24300
    truth={};generation_rows=[];input_rows=[];noise={}
    for station,record in records.items():
        t=record['t'];rng=np.random.default_rng(SEED+station);noise[station]=rng.normal(size=len(t))
        c=Route(station,False,h=500);elapsed=t-RELEASE;speed=np.sqrt(9.81*STATIONS[station][2])
        truth['C',station]=.5*(source_field(c.L-speed*elapsed,TRUTH)+source_field(c.L+speed*elapsed,TRUTH))
        fine=Route(station,True,h=125);truth['D',station],_,_=fine.simulate(t,TRUTH,method='RK4')
        coarse=Route(station,True,h=250);comparison,_,_=coarse.simulate(t,TRUTH,method='RK4')
        generation_rows.append([station,125,250,float(np.max(np.abs(comparison-truth['D',station])))])
        for kind in ('C','D'):
            input_rows.extend([kind,station,int(tt),float(yy),float(nn)] for tt,yy,nn in zip(t,truth[kind,station],noise[station]))
        print('Synthetic generator',station,flush=True)
    csvfile('source_structure_generator_checks',['station','generator_h_m','comparison_h_m','max_trace_difference_m'],generation_rows)
    csvfile('source_structure_synthetic_inputs',['truth_model','station','UTC_s','truth_m','standard_noise'],input_rows)
    routes={k:Route(21418,k=='D',h=500) for k in ('C','D')}
    matrices={k:r.receiver_map(times[21418]) for k,r in routes.items()}
    fits=[];parameters=[]
    for kind in ('C','D'):
        for sigma in (0.,.01):
            y=truth[kind,21418]+sigma*noise[21418]
            for assumed in ('C','D'):
                case=dict(id=100+len(fits),truth_model=kind,assumed_model=assumed,sigma=sigma)
                answer=fit(routes[assumed],matrices[assumed][train],y[train],True,case['id'],trials)
                case['fit']=answer;fits.append(case);theta=np.array(answer['theta'])
                prediction=matrices[assumed][train]@source_field(routes[assumed].x[1:-1],theta)
                parameters.append([case['id'],kind,assumed,sigma,*theta,np.linalg.norm((theta-TRUTH)/SCALE),rmse(prediction,y[train]),rmse(prediction,truth[kind,21418][train])])
    scores=[];traces=[]
    for station,record in records.items():
        m=train if station==21418 else region_mask(station,'station holdout',record,config)
        for assumed in ('C','D'):
            route=Route(station,assumed=='D',h=250)
            for case in [c for c in fits if c['assumed_model']==assumed]:
                prediction,_,_=route.simulate(record['t'],case['fit']['theta'])
                y=truth[case['truth_model'],station]
                scores.append([case['id'],station,rmse(prediction[m],y[m]),rmse(prediction[m],(y+case['sigma']*noise[station])[m])])
                traces.extend([case['id'],station,int(tt),float(yy),float(pp)] for tt,yy,pp in zip(record['t'],y,prediction))
    csvfile('source_structure_synthetic_parameters',['case','truth_model','assumed_model','noise_sd_m','Aplus_m','Aminus_m','d_km','wplus_km','wminus_km','scaled_parameter_bias','train_observed_RMSE_m','train_truth_RMSE_m'],parameters)
    csvfile('source_structure_synthetic_scores',['case','station','truth_RMSE_m','noisy_RMSE_m'],scores)
    csvfile('source_structure_synthetic_predictions',['case','station','UTC_s','truth_m','prediction_m'],traces)
    (OUT/'data/source_structure_synthetic_fits.json').write_text(json.dumps(fits,indent=2),encoding='utf-8')
    rows=[]
    for c,p in zip(fits,parameters):
        errors=[next(r[2] for r in scores if r[0]==c['id'] and r[1]==st) for st in (21401,21413)]
        rows.append([c['truth_model'],c['assumed_model'],f"{c['sigma']:.2f}",f'{p[9]:.4f}',f'{p[10]:.4f}',*[f'{e:.4f}' for e in errors]])
    table('source_structure_synthetic',['Truth','Fit',r'$\sigma$','Scaled bias','Train obs.','21401 truth','21413 truth'],rows)
    with plt.rc_context(FIGURE_STYLE):
        fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
        for row,kind in enumerate(('C','D')):
            for col,st in enumerate((21418,21413)):
                ax=axes[row,col];record=records[st];origin=21600 if st==21418 else 25200
                ax.plot((record['t']-origin)/60,truth[kind,st],'k-',label='Known truth',lw=1.5)
                for assumed,color in (('C','#2474a5'),('D','#ba402e')):
                    c=next(c for c in fits if c['truth_model']==kind and c['assumed_model']==assumed and c['sigma']==.01)
                    data=[r for r in traces if r[0]==c['id'] and r[1]==st]
                    ax.plot([(r[2]-origin)/60 for r in data],[r[4] for r in data],color=color,label=f'Fit {assumed}')
                ax.set(title=f'Truth {kind}, receiver {st}',xlabel=f'Minutes after {"06:00" if st==21418 else "07:00"}',ylabel='Anomaly (m)')
                ax.legend(fontsize=10);ax.grid(alpha=.2)
        save(fig,'source_structure_synthetic')
