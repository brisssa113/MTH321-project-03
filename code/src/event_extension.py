"""Frozen two-start reference ablation and two-station transfer experiment.

The completed independent multistart audit lives in inverse_stability.py;
these reference controls are retained to reproduce the original comparisons.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from arrival import Source, detect, utc
from extended_models import Route, STATIONS, RELEASE, observed, source_field, protocol
from output import ROOT, OUT, csvfile, table, save, plt

NAMES=['B0','C+','D+','Cpm','Dpm']
LABELS={'B0':'B0: prescribed, constant depth','C+':'C+: fitted positive, constant',
        'D+':'D+: fitted positive, bathymetry','Cpm':'C±: fitted signed, constant',
        'Dpm':'D±: fitted signed, bathymetry'}

def fit_source(route,t,y,signed,receiver_matrix=None,regularization=None,max_evaluations=250):
    lam=protocol()['fitting_regularization'] if regularization is None else regularization
    if not np.isfinite(lam) or lam<0:
        raise ValueError('Regularization must be finite and nonnegative')
    K=route.receiver_map(t) if receiver_matrix is None else receiver_matrix
    active=[0,1,2,3,4] if signed else [0,2,3]
    low=np.array([.05,0,0,20,20]);high=np.array([8,8,160,180,180])
    prior=np.array([4.,2.,60.,60.,60.]);scales=np.array([8,8,160,160,160])
    starts=[prior,np.array([4.,1.,100.,100.,70.])]
    def expand(z):
        th=prior.copy();th[active]=z
        if not signed:th[1]=0
        return th
    def residual(z):
        th=expand(z)
        return np.r_[K@source_field(route.x[1:-1],th)-y,
                     np.sqrt(lam)*(th[active]-prior[active])/scales[active]]
    trials=[]
    for start in starts:
        ans=least_squares(residual,start[active],bounds=(low[active],high[active]),
                          xtol=1e-10,ftol=1e-10,gtol=1e-8,max_nfev=max_evaluations,
                          x_scale=scales[active])
        trials.append(ans)
    ans=min(trials,key=lambda a:np.dot(a.fun,a.fun))
    th=expand(ans.x)
    # Data-only, dimensionless parameter sensitivity; regularisation rows excluded.
    J=ans.jac[:len(t)]*scales[active]
    sv=np.linalg.svd(J,compute_uv=False)
    return th,{'active_indices':active,'cost':float(ans.cost),'success':bool(ans.success),
               'optimality':float(ans.optimality),'nfev':int(ans.nfev),
               'scaled_data_singular_values':sv.tolist(),
               'start_costs':[float(a.cost) for a in trials],
               'at_bounds':ans.active_mask.tolist(),
               'regularization':float(lam),'status':int(ans.status),
               'message':str(ans.message),
               'scaled_data_column_norms':np.linalg.norm(J,axis=0).tolist(),
               'start_successes':[bool(a.success) for a in trials]}

def metric(t,y,p,level):
    onset,confirmation=detect(t,p,level)
    err=p-y
    return [float(np.sqrt(np.mean(err**2))),float(np.mean(abs(err))),
            utc(t[np.argmax(p)]),float(max(p)),float(min(p)),utc(onset),utc(confirmation)]

def run():
    conf=protocol();t,y,b,scale=observed(21418)
    mask=(t>=conf['training_window_UTC_seconds'][0])&(t<=conf['training_window_UTC_seconds'][1])&(t%60==0)&np.isfinite(y)
    tf,yf=t[mask],y[mask]
    params={};fits={}
    for name,variable,signed in [('C+',False,False),('D+',True,False),('Cpm',False,True),('Dpm',True,True)]:
        print('Fitting',name,flush=True)
        params[name],fits[name]=fit_source(Route(21418,variable,h=1000),tf,yf,signed)
    (OUT/'data/fitted_parameters.json').write_text(json.dumps({'parameters':{k:v.tolist() for k,v in params.items()},'diagnostics':fits},indent=2))
    table('source_parameters',['Model','$A_+$ (m)','$A_-$ (m)','$d$ (km)','$w_+$ (km)','$w_-$ (km)'],
          [[k,*[f'{x:.3f}' for x in v]] for k,v in params.items()])
    scores=[];refinement=[];metadata=[]
    fig,axes=plt.subplots(3,1,figsize=(10,9),constrained_layout=True)
    fig2,axx=plt.subplots(1,2,figsize=(10,3.5),constrained_layout=True)
    for panel,station in enumerate(STATIONS):
        t,y,b,scale=observed(station)
        route=Route(station,False,h=500)
        if station==21418:start,stop=22080,24600
        else:
            centre=RELEASE+route.L/np.sqrt(9.81*STATIONS[station][2])
            start=60*int(np.ceil((centre-1500)/60));stop=60*int(np.floor((centre+1500)/60))
        mask=(t>=start)&(t<=stop)&(t%60==0)&np.isfinite(y)
        tt,yy=t[mask],y[mask]
        if not len(tt):raise ValueError('No evaluation samples')
        predictions={}
        for name in NAMES:
            variable=name.startswith('D')
            rt=Route(station,variable,h=500)
            p,dt,steps=rt.simulate(tt,params.get(name),method='Leapfrog',original=name=='B0')
            predictions[name]=p
            if station==21418:
                for region,a,z in [('train',22080,23220),('time holdout',23280,24600),('legacy window',22080,24000)]:
                    m=(tt>=a)&(tt<=z)
                    scores.append([station,name,region,int(m.sum()),*metric(tt[m],yy[m],p[m],5*scale)])
            else:scores.append([station,name,'station holdout',len(tt),*metric(tt,yy,p,5*scale)])
            if name in NAMES:
                for meth in ('Leapfrog','RK4'):
                    pred,dtr,ns=rt.simulate(tt,params.get(name),method=meth,original=name=='B0')
                    refinement.append([station,name,500,meth,dtr,float(max(abs(pred-p)))])
                for grid in (1000,250):
                    fine=Route(station,variable,h=grid)
                    pred,dtr,ns=fine.simulate(tt,params.get(name),method='Leapfrog',original=name=='B0')
                    refinement.append([station,name,grid,'Leapfrog',dtr,float(max(abs(pred-p)))])
        csvfile(f'transfer_{station}',['UTC_s','observed_m']+NAMES,
                zip(tt,yy,*[predictions[k] for k in NAMES]))
        observed_onset,observed_confirmation=detect(tt,yy,5*scale)
        metadata.append({'station':station,'window':[int(tt[0]),int(tt[-1])],'n':len(tt),
                         'background_m':b,'MAD_scale_m':scale,'distance_m':route.L,
                         'observed_onset':observed_onset,'observed_confirmation':observed_confirmation,
                         'max_gap_seconds':int(max(np.diff(tt)))})
        ax=axes[panel];origin=21600 if station==21418 else 25200
        ax.plot((tt-origin)/60,yy,color='black',lw=1.4,label='Observed')
        for key,color,ls in [('B0','#8c8c8c','--'),('D+','#2474a5','-')]:
            ax.plot((tt-origin)/60,predictions[key],color=color,ls=ls,lw=1.5,label=LABELS[key])
        if station==21418:
            ax.axvspan((22080-origin)/60,(23220-origin)/60,color='#e9d49c',alpha=.35,label='Calibration interval')
            ax.axvline((23220-origin)/60,color='0.4',ls=':',lw=.9)
            title='(a) DART 21418: calibration and subsequent time holdout'
        else:title=f'({chr(97+panel)}) DART {station}: no parameters fitted here'
        ax.set(title=title,xlabel=f'Minutes after {utc(origin)[:5]} UTC',ylabel='Detided anomaly (m)')
        ax.axhline(0,color='0.7',lw=.6);ax.grid(alpha=.15)
        if panel==0:ax.legend(fontsize=8,ncol=2,loc='upper right')
        if station==21418:
            axx[0].plot(tt/60,yy,'k.-',label='Observed')
            for key in ['C+','D+','Cpm','Dpm']:axx[0].plot(tt/60,predictions[key],label=key)
            axx[0].axvspan(22080/60,23220/60,color='#e9d49c',alpha=.3)
    save(fig,'model_comparison')
    xx=np.linspace(-350000,350000,1001)
    axx[1].plot(xx/1000,2*Source().profile(xx),'--',color='gray',label='B0')
    for key in ['C+','D+','Cpm','Dpm']:axx[1].plot(xx/1000,source_field(xx,params[key]),label=key)
    axx[0].set(xlabel='UTC minutes after midnight',ylabel='Anomaly (m)',title='(a) Equal-training-window ablation')
    axx[1].set(xlabel='Source coordinate (km)',ylabel='Initial elevation (m)',title='(b) Source profiles')
    for ax in axx:ax.grid(alpha=.15);ax.legend(fontsize=8,ncol=2)
    save(fig2,'source_ablation')
    headers=['Station','Model','Region','N','RMSE_m','MAE_m','Crest_UTC','Crest_m','Min_m','Onset_UTC','Confirm_UTC']
    csvfile('event_scores',headers,scores)
    table('event_scores',['Station','Model','Region','RMSE (m)','MAE (m)','Min (m)'],
          [[r[0],r[1],r[2],f'{r[4]:.3f}',f'{r[5]:.3f}',f'{r[8]:.3f}'] for r in scores if r[2]!='legacy window'])
    table('arrival_transfer',['Station','Observed start','Observed confirmation']+
          ['B0','C$\\pm$','D$\\pm$'],
          [[m['station'],utc(m['observed_onset']),utc(m['observed_confirmation'])]+[
              next(r[9] for r in scores if r[0]==m['station'] and r[1]==k and r[2] in ('legacy window','station holdout'))
              for k in ['B0','Cpm','Dpm']] for m in metadata])
    csvfile('event_integrators',['station','model','h','method','dt','max_difference_from_LF_m'],refinement)
    (OUT/'data/station_processing.json').write_text(json.dumps(metadata,indent=2))
    # A parameter profile with the other parameters reoptimised, using TRAINING ONLY.
    signed_route=Route(21418,True,h=1000);K=signed_route.receiver_map(tf);base=params['Dpm']
    profile=[]
    for dval in np.linspace(10,150,29):
        idx=[0,1,3,4]
        def residual(z):
            th=base.copy();th[2]=dval;th[idx]=z
            return np.r_[K@source_field(signed_route.x[1:-1],th)-yf,
                         np.sqrt(.001)*(th-np.array([4,2,60,60,60]))/np.array([8,8,160,160,160])]
        ans=least_squares(residual,base[idx],bounds=([.05,0,20,20],[8,8,180,180]),max_nfev=120)
        profile.append([dval,float(np.sum(ans.fun[:len(tf)]**2)),float(np.sum(ans.fun**2))])
    csvfile('source_profile',['d_km','training_SSE','penalised_objective'],profile)
    fig,ax=plt.subplots(figsize=(6.4,3.2));ax.plot(np.array(profile)[:,0],np.array(profile)[:,1],'o-',ms=3)
    ax.axvline(base[2],color='gray',ls='--');ax.set(xlabel='Fixed source separation d (km)',ylabel='Profile training SSE (m²)',title='Other source parameters reoptimised; DART 21418 only');ax.grid(alpha=.2)
    save(fig,'source_profile')
    return params
