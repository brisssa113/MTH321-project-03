"""Wave fidelity diagnostics; all added tests are deterministic and nondimensional."""
import json, platform, os, shutil
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy
from wave_solver import evolve, METHODS
from output import ROOT, OUT, setup, csvfile, table, save, plt


def energy_gap():
    rows=[]
    for n in (20,40,80,160):
        h=1/n;dt=.5*h;x=np.linspace(0,1,n+1)
        u=np.sin(np.pi*x);u[[0,-1]]=0
        z,v=evolve('Leapfrog',u,np.zeros_like(u),h,dt,1)
        lf=.5*h*np.sum(v*v)+.5*h*np.sum(np.diff(z)*np.diff(u)/h**2)
        rk=.5*h*np.sum((np.diff(u)/h)**2)
        lam=4/h**2*np.sin(np.pi*h/2)**2
        np.testing.assert_allclose([lf,rk],[lam/4*(1-dt**2*lam/4),lam/4],rtol=1e-12)
        exact=np.pi**2/4;gl=abs(lf-exact);gr=abs(rk-exact)
        pl=pr=None
        if rows:pl=np.log2(rows[-1][5]/gl);pr=np.log2(rows[-1][7]/gr)
        rows.append([n,h,dt,lf,rk,gl,pl,gr,pr])
    assert abs(rows[-1][6]-2)<.01 and abs(rows[-1][8]-2)<.01
    csvfile('energy_continuum_gap',['N','h','dt','LF_Ehalf','RK4_E0','LF_gap','LF_order','RK4_gap','RK4_order'],rows)
    table('energy_continuum_gap',['$N$','$h$','$\\tau$','LF gap','Order','RK4 gap','Order'],
          [[n,f'{h:.5f}',f'{dt:.6f}',f'{gl:.5e}','--' if pl is None else f'{pl:.4f}',f'{gr:.5e}','--' if pr is None else f'{pr:.4f}'] for n,h,dt,lf,rk,gl,pl,gr,pr in rows])
    fig,ax=plt.subplots(figsize=(7,3.3))
    ax.loglog([r[1] for r in rows],[r[5] for r in rows],'o-',label=r'Leapfrog $|E_h^{1/2}-E_{cont}|$')
    ax.loglog([r[1] for r in rows],[r[7] for r in rows],'s--',label=r'RK4 $|E_h^0-E_{cont}|$')
    ax.set(xlabel=r'$h$ [1]',ylabel='Absolute energy gap [1]',title='Discrete-to-continuous energy gaps decrease at order two')
    ax.grid(alpha=.25);ax.legend();save(fig,'energy_continuum_gap')
    print('PASS energy-gap orders:',rows[-1][6],rows[-1][8],flush=True)


def energy_panels():
    rows=[];summary=[];fig,axs=plt.subplots(1,2,figsize=(10,3.5))
    for method in METHODS:
        for n in (20,40):
            h=1/n;dt=h/2;k=2*np.pi;omega=2/h*np.sin(k*h/2)
            theta=2*np.arcsin(dt*omega/2)
            freq=np.sin(theta)/dt if method=='Leapfrog' else omega
            x=np.arange(n)/n;u=np.cos(k*x);v=freq*np.sin(k*x);energies=[]
            def record(j,z,w,previous):
                grad=(np.roll(z,-1)-z)/h
                if method=='Leapfrog': e=.5*np.mean(w*w+grad*(np.roll(previous,-1)-previous)/h)
                else:e=.5*np.mean(w*w+grad*grad)
                energies.append(e)
            evolve(method,u,v,h,dt,200*n,periodic=True,observe=record)
            initial=energies[0] if method=='Leapfrog' else .5*np.mean(v*v+((np.roll(u,-1)-u)/h)**2)
            t=dt*(np.arange(1,200*n+1)-(.5 if method=='Leapfrog' else 0));ratio=np.asarray(energies)/initial
            assert np.all(ratio>0)
            drift=float(max(abs(ratio-1)))
            if method=='Leapfrog':assert drift<1e-10
            else:assert max(np.diff(ratio))<1e-12
            summary.append([method,n,dt,100.,drift,float(ratio[-1]-1)])
            rows.extend([method,n,float(a),float(b)] for a,b in zip(t,ratio))
            for ax in axs:ax.plot(t,ratio,'-' if n==20 else '--',color='tab:blue' if method=='Leapfrog' else 'tab:orange',label=f'{method}, {n} ppw')
    for ax in axs:
        ax.set(xlabel='Physical periods [1]',ylabel=r'$E_h(t)/E_{h,ref}$ [1]')
        ax.ticklabel_format(axis='y',style='plain',useOffset=False);ax.grid(alpha=.25);ax.legend(fontsize=8)
    axs[0].set_title('Leapfrog preserves energy; RK4 dissipates energy')
    axs[1].set_yscale('log');axs[1].set_title('Positive energy ratios on a logarithmic axis')
    from matplotlib.ticker import ScalarFormatter, NullLocator
    axs[1].set_yticks([.9992,.9996,1.]);axs[1].yaxis.set_major_formatter(ScalarFormatter(useOffset=False));axs[1].yaxis.set_minor_locator(NullLocator())
    save(fig,'energy_ratio_panels')
    csvfile('energy_ratio_history',['method','N','time_periods','energy_ratio'],rows)
    csvfile('energy_ratio_summary',['method','N','dt','T','max_relative_drift','final_relative_change'],summary)
    print('PASS energy histories: LF drift < 1e-10; RK4 energy nonincreasing',flush=True)


def dispersion():
    # nu=.5 keeps the RK4 phase on its principal, continuous branch (0 <= y <= 1).
    nu=.5;kh=np.linspace(1e-5,np.pi,401);y=2*nu*np.sin(kh/2)
    z=1j*y;R=1+z+z*z/2+z**3/6+z**4/24
    lf=2*np.arcsin(y/2)/(nu*kh);rk=np.unwrap(np.angle(R))/(nu*kh)
    fig,axs=plt.subplots(1,2,figsize=(10,3.5))
    axs[0].plot(kh/np.pi,lf,label='Leapfrog',color='tab:blue');axs[0].plot(kh/np.pi,rk,'--',label='RK4',color='tab:orange');axs[0].axhline(1,color='black',ls=':',label='Continuum')
    axs[1].plot(kh/np.pi,2*np.pi*(1-lf),label='Leapfrog',color='tab:blue');axs[1].plot(kh/np.pi,2*np.pi*(1-rk),'--',label='RK4',color='tab:orange')
    for ax in axs:ax.set_xlabel(r'$kh/\pi$ [1]');ax.grid(alpha=.25);ax.legend()
    axs[0].set(ylabel=r'$\omega_h/(ck)$ [1]',title='Both phase speeds lag across resolved wavenumbers')
    axs[1].set(ylabel='Phase lag per physical period [rad]',title='Phase lag grows towards the grid scale')
    save(fig,'dispersion_sweep')
    csvfile('dispersion_sweep',['kh','kh_over_pi','LF_speed_ratio','RK4_speed_ratio','LF_lag_rad','RK4_lag_rad'],zip(kh,kh/np.pi,lf,rk,2*np.pi*(1-lf),2*np.pi*(1-rk)))
    rows=[]
    for f in (.1,.3,.6,.9):
        a=f*np.pi;b=2*nu*np.sin(a/2);z=1j*b
        p=2*np.arcsin(b/2)/(nu*a);q=np.angle(1+z+z*z/2+z**3/6+z**4/24)/(nu*a)
        # Check the formula against one actual grid update of each integrator.
        n=200;j=np.arange(n);mode=np.cos(a*j);oh=2*n*np.sin(a/2);dt=nu/n
        for method,ratio in [('Leapfrog',p),('RK4',q)]:
            angle=ratio*a*nu;freq=np.sin(angle)/dt if method=='Leapfrog' else oh
            u,_=evolve(method,mode,freq*np.sin(a*j),1/n,dt,1,periodic=True)
            measured=np.angle(np.dot(u,np.exp(-1j*a*j)))
            assert abs(measured+angle)<1e-11
        rows.append([f,p,q,2*np.pi*(1-p),2*np.pi*(1-q)])
    table('dispersion_samples',['$kh/\\pi$','LF speed ratio','RK4 speed ratio','LF lag (rad)','RK4 lag (rad)'],[[f'{v:.5f}' for v in r] for r in rows])
    print('PASS four-wavenumber dispersion formula versus full-grid one-step phase',flush=True)


def cost_plot():
    import csv
    with (OUT/'data/cost_search.csv').open() as f:rows=list(csv.DictReader(f))
    fig,axs=plt.subplots(1,2,figsize=(10,3.5))
    for method,marker,color in [('Leapfrog','o','tab:blue'),('RK4','s','tab:orange')]:
        r=[z for z in rows if z['method']==method];cost=np.array([float(z['median_ms']) for z in r]);error=np.array([float(z['L2_error']) for z in r])
        frontier=[];best=float('inf')
        for i in np.argsort(cost):
            if error[i]<best:frontier.append(i);best=error[i]
        for ax in axs:
            ax.scatter(cost,error,s=22,marker=marker,color=color,alpha=.35)
            ax.plot(cost[frontier],error[frontier],'-' if method=='Leapfrog' else '--',color=color,label=method)
    for ax in axs:ax.set(xlabel='Median solve runtime [ms]',ylabel=r'Achieved $L_h^2$ error [1]');ax.grid(alpha=.25);ax.legend()
    axs[0].set_title('Common accuracy targets compare measured work')
    axs[1].set_yscale('log');axs[1].set_title('Log error reveals the accuracy range')
    save(fig,'cost_frontier')


def run():
    setup();energy_gap();energy_panels();dispersion();cost_plot()
    cpu=platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),cpu)
    meta=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),cpu=cpu,logical_cpus=os.cpu_count(),OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS'),OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'),randomness='No random numbers in added energy and dispersion tests; five repeated solve-only cost timings')
    (OUT/'data/visualization_environment.json').write_text(json.dumps(meta,indent=2))
    for folder in ('data','generated','figures'):
        target=ROOT.parent/folder;target.mkdir(exist_ok=True)
        for p in (OUT/folder).iterdir():
            if p.is_file():shutil.copy2(p,target/p.name)
    target=ROOT.parent/'report/figures';target.mkdir(parents=True,exist_ok=True)
    for p in (OUT/'figures').glob('*.pdf'):shutil.copy2(p,target/p.name)
    sync_report()
    print('PASS visualization diagnostics and report figure export',flush=True)


def sync_report():
    """Update only the marked visualization tables in the supplied single-file report."""
    import re
    report=ROOT.parent/'report/main.tex'
    if not report.exists():return
    text=report.read_text()
    for name in ('energy_continuum_gap','dispersion_samples','cost_frontier'):
        path=OUT/'generated'/f'{name}.tex'
        pattern=r'(% VIS_TABLE_BEGIN '+name+r'\n).*?(% VIS_TABLE_END '+name+r')'
        text=re.sub(pattern,lambda m:m[1]+path.read_text()+m[2],text,flags=re.S)
    meta=json.loads((OUT/'data/visualization_environment.json').read_text())
    def esc(value):
        return str(value).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('#',r'\#')
    machine=('The supplied run uses Python '+esc(meta['python'])+', NumPy '+esc(meta['numpy'])+
             ' and SciPy '+esc(meta['scipy'])+' on '+esc(meta['platform'])+
             ' with '+esc(meta['cpu'])+'. OpenBLAS and OpenMP threads are each set to one; '
             'the CPU is shared and runtimes remain load-dependent.\n')
    text=re.sub(r'(% VIS_MACHINE_BEGIN\n).*?(% VIS_MACHINE_END)',lambda m:m[1]+machine+m[2],text,flags=re.S)
    report.write_text(text)
