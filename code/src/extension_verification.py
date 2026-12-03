"""Verification of the extension, ablations of numerical order, and cost."""
from time import perf_counter
import json
import numpy as np
from scipy.linalg import eigh_tridiagonal
from wave_solver import evolve, METHODS
from output import OUT, csvfile, table, save, plt
from extended_models import Route, STATIONS, RELEASE, source_field, observed
from arrival import Source

def variable_mms():
    rows=[]
    for method in METHODS:
        for kind in ['space','time']:
            old=None
            for count in ((40,80,160,320) if kind=='space' else (80,160,320,640)):
                n=count if kind=='space' else 40
                x=np.arange(n)/n;h=1/n;omega=2.3
                qedge=1+.35*np.cos(2*np.pi*(x+h/2))
                q=1+.35*np.cos(2*np.pi*x);qp=-.7*np.pi*np.sin(2*np.pi*x)
                z=np.sin(2*np.pi*x)
                Lz=(qedge*(np.roll(z,-1)-z)-np.roll(qedge*(np.roll(z,-1)-z),1))/h**2
                contL=-4*np.pi**2*q*z+2*np.pi*qp*np.cos(2*np.pi*x)
                amp=-omega**2*z-(contL if kind=='space' else Lz)
                force=lambda t:amp*np.cos(omega*t)
                T=.7;dt_req=.025*h if kind=='space' else 1/count
                steps=int(np.ceil(T/dt_req));dt=T/steps
                assert dt*np.sqrt(max(qedge))/h < (1 if method=='Leapfrog' else np.sqrt(2))
                u,v=evolve(method,z,np.zeros(n),h,dt,steps,periodic=True,edge_q=qedge,forcing=force)
                e=np.sqrt(np.mean((u-z*np.cos(omega*T))**2));p=None if old is None else np.log2(old/e)
                rows.append([method,kind,n,dt,e,p]);old=e
            expected=4 if method=='RK4' and kind=='time' else 2
            assert abs(p-expected)<.12,(method,kind,p)
    csvfile('variable_mms',['method','study','N','dt','L2_error','order'],rows)
    table('variable_mms',['Method','Study','$N$','$\\tau$','$L_h^2$ error','Order'],
          [[m,k,n,f'{dt:.3g}',f'{e:.3e}','--' if p is None else f'{p:.3f}'] for m,k,n,dt,e,p in rows])
    fig,axs=plt.subplots(1,2,figsize=(9,3.2))
    for k,ax in zip(['space','time'],axs):
        for m in METHODS:
            r=[z for z in rows if z[0]==m and z[1]==k]
            ax.loglog([1/z[2] if k=='space' else z[3] for z in r],[z[4] for z in r],'o-',label=m)
        ax.set(xlabel='h' if k=='space' else 'Time step',ylabel='Discrete L² error',title=k.capitalize()+' refinement');ax.legend();ax.grid(alpha=.2)
    save(fig,'variable_convergence')

def variable_stability_energy():
    n=80;h=1/n;x=np.linspace(0,1,n+1);q=1+.35*np.cos(2*np.pi*(x[:-1]+h/2))
    diag=(q[:-1]+q[1:])/h**2;off=-q[1:-1]/h**2
    lam,Q=eigh_tridiagonal(diag,off);u=np.r_[0,Q[:,-1],0]
    rows=[];hist=[]
    for method in METHODS:
        limit=2 if method=='Leapfrog' else 2*np.sqrt(2)
        for ratio in [.99,1.01]:
            dt=ratio*limit/np.sqrt(lam[-1]);norm0=np.linalg.norm(u)
            def record(j,z,v,prev):
                a=np.linalg.norm(z)/norm0 if method=='Leapfrog' else np.sqrt((np.linalg.norm(z)**2+np.linalg.norm(v)**2/lam[-1]))/norm0
                hist.append([method,ratio,j,a])
            uf,vf=evolve(method,u,np.zeros_like(u),h,dt,199,edge_q=q,observe=record)
            final=hist[-1][-1];rows.append([method,ratio,dt,lam[-1],final])
            assert final<2 if ratio<1 else final>1e4
    csvfile('variable_stability',['method','limit_ratio','dt','lambda_max','amplitude'],rows)
    table('variable_stability',['Method','Limit ratio','$\\tau$','$\\lambda_{max}$','Amplitude'],
          [[m,f'{r:.2f}',f'{dt:.5g}',f'{lam:.5g}',f'{a:.3e}'] for m,r,dt,lam,a in rows])
    fig,axs=plt.subplots(1,2,figsize=(9,3.1))
    for ax,method in zip(axs,METHODS):
        for ratio in [.99,1.01]:
            r=np.array([[z[2],z[3]] for z in hist if z[0]==method and z[1]==ratio]);ax.semilogy(r[:,0],np.maximum(r[:,1],1e-16),label=f'{ratio:.2f} × spectral limit')
        ax.set(xlabel='Step',ylabel='Mode amplitude',title=method);ax.legend(fontsize=8);ax.grid(alpha=.2)
    save(fig,'variable_stability')
    # Unforced multiscale Dirichlet data; measured energy matches each integrator.
    energy_rows=[];fig,ax=plt.subplots(figsize=(6.4,3.2))
    u=np.sin(np.pi*x)+.2*np.sin(7*np.pi*x);u[[0,-1]]=0
    dt=.45*h/np.sqrt(max(q));steps=3500
    for method in METHODS:
        values=[]
        if method=='RK4':e0=.5*h*np.sum(q*(np.diff(u)/h)**2)
        def record(j,z,v,prev):
            if method=='Leapfrog':e=.5*h*np.sum(((z-prev)/dt)**2)+.5*h*np.sum(q*np.diff(z)*np.diff(prev)/h**2)
            else:e=.5*h*np.sum(v**2)+.5*h*np.sum(q*(np.diff(z)/h)**2)
            values.append(e)
        evolve(method,u,np.zeros_like(u),h,dt,steps,edge_q=q,observe=record)
        initial=values[0] if method=='Leapfrog' else e0
        rel=np.array(values)/initial-1
        energy_rows.append([method,dt,steps,float(max(abs(rel))),float(rel[-1])]);ax.plot(dt*np.arange(1,steps+1),rel,label=method)
    csvfile('variable_energy',['method','dt','steps','max_relative_change','final_relative_change'],energy_rows)
    ax.set(xlabel='Time',ylabel='Relative discrete energy change',title='Variable-coefficient unforced energy');ax.legend();ax.grid(alpha=.2);save(fig,'variable_energy')

def interface_benchmark():
    rows=[];fig,ax=plt.subplots(figsize=(7,3.3))
    def bump(s):
        out=np.zeros_like(s);m=abs(s)<1;out[m]=np.exp(1-1/(1-s[m]**2));return out
    def derivative(s):
        out=np.zeros_like(s);m=abs(s)<1;out[m]=bump(s[m])*(-2*s[m]/(1-s[m]**2)**2);return out
    c1,c2=1.,.5;R=(c1-c2)/(c1+c2);Tr=2*c1/(c1+c2);T=4.
    for method in METHODS:
        for h in [.08,.04,.02,.01]:
            n=int(round(16/h));x=-8+(np.arange(n)+.5)*h
            H=np.where(x<0,1.,.25)
            q=2*H[:-1]*H[1:]/(H[:-1]+H[1:])
            u=bump((x+2)/.6);v=-derivative((x+2)/.6)/.6;u[[0,-1]]=v[[0,-1]]=0
            steps=int(np.ceil(T/(.45*h)));dt=T/steps
            uf,_=evolve(method,u,v,h,dt,steps,edge_q=q)
            exact=np.where(x<0,R*bump((-x-T+2)/.6),Tr*bump((x/c2-T+2)/.6))
            r=max(uf[x<0]);tr=max(uf[x>0]);err=np.sqrt(h*np.sum((uf-exact)**2))
            rows.append([method,h,r,tr,r*r+c2/c1*tr*tr,err])
            if h==.01:ax.plot(x,uf,label=method,lw=1.1)
    ax.plot(x,exact,'k--',label='Exact',lw=1);ax.set(xlim=(-3,2),xlabel='x',ylabel='Elevation',title='Depth step: reflected and transmitted pulses');ax.legend();ax.grid(alpha=.2);save(fig,'interface')
    csvfile('interface',['method','h','R_peak','T_peak','flux_ratio_from_peaks','L2_error'],rows)
    table('interface',['Method','$h$','$R_h$','$T_h$','Peak ratio','$L_h^2$ error'],
          [[m,f'{h:.3f}',f'{r:.4f}',f'{tr:.4f}',f'{f:.4f}',f'{e:.3e}'] for m,h,r,tr,f,e in rows])
    assert abs(rows[-1][2]-R)<.01 and abs(rows[-1][3]-Tr)<.01

def routes():
    rows=[];fig,axs=plt.subplots(1,2,figsize=(10,3.6),constrained_layout=True)
    for station in STATIONS:
        r=Route(station,True);mean=np.trapezoid(r.depth,r.path)/r.L
        tray=np.trapezoid(1/np.sqrt(9.81*r.depth),r.path)
        eff=(r.L/tray)**2/9.81
        rows.append([station,r.L/1000,min(r.depth),max(r.depth),mean,eff,tray,r.L/np.sqrt(9.81*STATIONS[station][2])])
        csvfile(f'route_{station}',['x_m','lat','lon','H_m'],zip(r.path,r.lat,r.lon,r.depth))
        axs[0].plot(r.lon,r.lat,label=str(station));axs[0].plot(r.lon[-1],r.lat[-1],'o',ms=4)
        axs[1].plot(r.path/1000,r.depth,label=str(station))
    axs[0].plot(142.9,38,'k*',ms=9,label='Source');axs[0].set(xlabel='Longitude (°E)',ylabel='Latitude (°N)',title='(a) Prescribed great-circle transects')
    axs[1].invert_yaxis();axs[1].set(xlabel='Distance from source (km)',ylabel='Depth (m)',title='(b) Independent ETOPO profiles')
    for ax in axs:ax.legend(fontsize=8);ax.grid(alpha=.2)
    save(fig,'bathymetry')
    csvfile('route_metrics',['station','L_km','Hmin','Hmax','Hmean','Heff','ray_seconds','stationdepth_seconds'],rows)
    table('route_metrics',['Station','$L$ (km)','$H_{min}$','$\\bar H$','$H_{eff}$','$T_{ray}$ (s)'],
          [[s,f'{L:.1f}',f'{mn:.0f}',f'{mean:.0f}',f'{eff:.0f}',f'{tr:.1f}'] for s,L,mn,mx,mean,eff,tr,tc in rows])

def matched_cost():
    rows=[];T=.37
    for method in METHODS:
        for n in [24,48,96,192]:
            x=np.arange(n)/n
            u=np.sin(2*np.pi*x)+.3*np.cos(6*np.pi*x)
            v=-2*np.pi*np.cos(2*np.pi*x)+1.8*np.pi*np.sin(6*np.pi*x)
            exact=np.sin(2*np.pi*(x-T))+.3*np.cos(6*np.pi*(x-T))
            for nu in ([.25,.5,.8,.95] if method=='Leapfrog' else [.25,.5,.9,1.2,1.35]):
                steps=int(np.ceil(T*n/nu));dt=T/steps
                timings=[]
                for _ in range(5):
                    start=perf_counter();uf,_=evolve(method,u,v,1/n,dt,steps,periodic=True);timings.append(perf_counter()-start)
                error=float(np.sqrt(np.mean((uf-exact)**2)))
                rows.append([method,n,dt,dt*n,steps,steps*(1 if method=='Leapfrog' else 4),error,float(np.median(timings)*1000)])
    csvfile('cost_search',['method','N','dt','actual_nu','steps','RHS','L2_error','median_ms'],rows)
    best=[]
    for method in METHODS:
        for tol in [.01,.003,.001]:
            eligible=[r for r in rows if r[0]==method and r[6]<=tol]
            if eligible:best.append([tol,*min(eligible,key=lambda r:r[7])])
    csvfile('cost_frontier',['target','method','N','dt','nu','steps','RHS','error','median_ms'],best)
    table('cost_frontier',['Target','Method','$N$','$\\nu$','RHS','Error','Median ms'],
          [[f'{tol:.3g}',m,n,f'{nu:.3f}',rhs,f'{err:.3e}',f'{ms:.3f}'] for tol,m,n,dt,nu,steps,rhs,err,ms in best])
    fig,ax=plt.subplots(figsize=(6.5,3.4))
    for m in METHODS:
        r=np.array([[z[6],z[7]] for z in rows if z[0]==m]);ax.loglog(r[:,0],r[:,1],'o',ms=4,label=m,alpha=.7)
    ax.set(xlabel='Multimode L² error',ylabel='Median runtime (ms)',title='Independent stable configuration search');ax.legend();ax.grid(alpha=.2);save(fig,'cost_frontier')

def synthetic_recovery():
    from event_extension import fit_source
    r=Route(21418,False,h=1000);t=np.arange(22080,23221,60)
    truth=np.array([4.,1.8,60.,55.,45.]);rng=np.random.default_rng(20261203)
    # Continuum analytic generator, hence no same-grid inverse crime.
    exact=.5*source_field(r.L-np.sqrt(9.81*5500)*(t-RELEASE),truth)
    noise=.01*rng.standard_normal(len(t));theta,diag=fit_source(r,t,exact+noise,True)
    csvfile('synthetic_recovery',['parameter','truth','recovered','relative_error'],
            [[k,float(a),float(b),float((b-a)/a)] for k,a,b in zip(['Aplus','Aminus','d','wplus','wminus'],truth,theta)])
    table('synthetic_recovery',['Parameter','Truth','Recovered','Relative error'],
          [[k,f'{a:.3f}',f'{b:.3f}',f'{(b-a)/a:+.2%}'.replace('%',r'\%')] for k,a,b in zip(['$A_+$','$A_-$','$d$','$w_+$','$w_-$'],truth,theta)])
    (OUT/'data/synthetic_diagnostics.json').write_text(json.dumps(diag,indent=2))

def run():
    variable_mms();variable_stability_energy();interface_benchmark();routes();matched_cost();synthetic_recovery()
