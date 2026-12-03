"""Export computed evidence to the sibling Overleaf report, without network."""
import csv,json,shutil
from pathlib import Path
from output import ROOT,OUT,table

def run():
    repo=ROOT.parent
    # Generate every summary in code-only mode too; copy only if a report exists.
    with (OUT/'data/event_scores.csv').open() as f:rows=list(csv.DictReader(f))
    def score(station,model,region):
        return next(float(r['RMSE_m']) for r in rows if r['Station']==str(station) and r['Model']==model and r['Region']==region)
    commands={
        'TrainBase':score(21418,'B0','train'),'TrainSigned':score(21418,'Cpm','train'),
        'TestBase':score(21418,'B0','time holdout'),'TestPositive':score(21418,'C+','time holdout'),
        'TestSigned':score(21418,'Cpm','time holdout'),'TestDepthSigned':score(21418,'Dpm','time holdout'),
        'TransferOneBase':score(21401,'B0','station holdout'),'TransferOneDepthPositive':score(21401,'D+','station holdout'),
        'TransferTwoBase':score(21413,'B0','station holdout'),'TransferTwoDepthPositive':score(21413,'D+','station holdout'),
        'TransferOneDepthSigned':score(21401,'Dpm','station holdout'),'TransferTwoDepthSigned':score(21413,'Dpm','station holdout')}
    bs=chr(92)
    (OUT/'generated/values.tex').write_text('\n'.join(bs+'newcommand{'+bs+k+'}{'+format(v,'.3f')+'}' for k,v in commands.items())+'\n')
    def read(name):
        with (OUT/'data'/(name+'.csv')).open() as f:return list(csv.DictReader(f))
    conv=read('convergence');summary=[]
    for method in ['Leapfrog','RK4']:
        for kind in ['space','time']:
            r=[r for r in conv if r['method']==method and r['study']==kind][-1]
            summary.append([method,kind,f"{float(r['error']):.3e}",f"{float(r['order']):.4f}"])
    table('convergence_summary',['Method','Refinement','Finest error','Observed order'],summary)
    table('variable_energy',['Method','Steps','Max relative change','Final relative change'],
          [[r['method'],r['steps'],f"{float(r['max_relative_change']):.3e}",f"{float(r['final_relative_change']):.3e}"] for r in read('variable_energy')])
    integ=read('event_integrators');summary=[]
    for station in [21418,21401,21413]:
        for model in ['B0','C+','D+','Cpm','Dpm']:
            r=[r for r in integ if r['station']==str(station) and r['model']==model]
            rk=next(float(z['max_difference_from_LF_m']) for z in r if z['method']=='RK4')
            fine=next(float(z['max_difference_from_LF_m']) for z in r if z['h']=='250')
            summary.append([station,model,f'{rk:.3e}',f'{fine:.3e}'])
    table('event_resolution',['Station','Model','LF--RK4, 500 m','LF 500--250 m'],summary)
    fits=json.loads((OUT/'data/fitted_parameters.json').read_text())['diagnostics']
    table('fit_diagnostics',['Model','Function eval.','Scaled $s_{max}$','Scaled $s_{min}$','Condition ratio','Bound active'],
          [[k,v['nfev'],f"{v['scaled_data_singular_values'][0]:.3f}",f"{v['scaled_data_singular_values'][-1]:.3f}",
            f"{v['scaled_data_singular_values'][0]/v['scaled_data_singular_values'][-1]:.1f}",'yes' if any(v['at_bounds']) else 'no'] for k,v in fits.items()])
    if (repo/'main.tex').exists():
        for name in ['generated','figures','data']:
            (repo/name).mkdir(exist_ok=True)
            for p in (OUT/name).iterdir():
                if p.is_file():shutil.copy2(p,repo/name/p.name)
