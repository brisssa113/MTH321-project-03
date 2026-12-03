"""Periodic modes, a Dirichlet standing wave and reproducible timing protocol."""
from time import perf_counter
import numpy as np
from wave_solver import evolve, METHODS
from output import table,csvfile,plt,save

def mode(method,n,step,T,semi=False):
    steps=int(np.ceil(T/step))
    dt=T/steps
    x=np.arange(n)/n
    w=2*n*np.sin(np.pi/n) if semi else 2*np.pi
    u,_=evolve(method,np.cos(2*np.pi*x),w*np.sin(2*np.pi*x),1/n,dt,steps,periodic=True)
    return np.sqrt(np.mean((u-np.cos(2*np.pi*x-w*T))**2))

def run():
    conv=[]; cost=[]; standing=[]; phases=[]; stable=[]
    fig,axes=plt.subplots(1,2,figsize=(8,3))
    phasefig,phaseaxes=plt.subplots(1,2,figsize=(9,3.2))
    for m in METHODS:
        for kind,ax in zip(("space","time"),axes):
            previous=None
            series=[]
            for n in ((20,40,80,160) if kind=="space" else (80,160,320,640)):
                if kind=="space":
                    error=mode(m,n,.05/n,.37)
                    half=mode(m,n,.025/n,.37)
                else:
                    error=mode(m,40,1/n,1,True)
                    half=None
                order=None if previous is None else np.log2(previous/error)
                conv.append((m,kind,n,error,order,half))
                series.append(error)
                previous=error
            ax.loglog([1/n for n in ((20,40,80,160) if kind=="space" else (80,160,320,640))],series,'o-',label=m)
            assert abs(order-(4 if m=="RK4" and kind=="time" else 2))<0.05
        previous=None
        for n in (20,40,80,160):
            x=np.linspace(0,1,n+1); u=np.sin(np.pi*x); u[[0,-1]]=0
            final,_=evolve(m,u,np.zeros_like(x),1/n,.37/(2*n),2*n)
            error=max(abs(final-u*np.cos(.37*np.pi)))
            standing.append([m,n,error,None if previous is None else np.log2(previous/error)])
            previous=error
        for tol in (.01,.003,.001):
            for n in (20,40,80,160,320):
                err=mode(m,n,.5/n,.37)
                if err<=tol:
                    timings=[]
                    for _ in range(5):
                        start=perf_counter(); mode(m,n,.5/n,.37); timings.append(perf_counter()-start)
                    cost.append([m,tol,n,err,1000*np.median(timings)])
                    break
        for n in (20,40):
            x=np.arange(n)/n; dx=1/n; dt=dx/2; k=2*np.pi
            oh=2/dx*np.sin(k*dx/2)
            theta=2*np.arcsin(dt*oh/2)
            u0=np.cos(k*x)
            # Taylor start with this velocity puts LF on the discrete travelling branch.
            freq=np.sin(theta)/dt if m=="Leapfrog" else oh
            angles=[0.]; energy=[]
            probe=np.exp(-1j*k*x)
            def diagnostics(j,u,v,prev):
                angles.append(np.angle(np.dot(u,probe)))
                grad=(np.roll(u,-1)-u)/dx
                if m=="Leapfrog":
                    e=np.mean(((u-prev)/dt)**2 + grad*(np.roll(prev,-1)-prev)/dx)/2
                else:
                    e=np.mean(v**2+grad**2)/2
                energy.append(e)
            evolve(m,u0,freq*np.sin(k*x),dx,dt,200*n,periodic=True,observe=diagnostics)
            e0=energy[0] if m=="Leapfrog" else oh**2/4+np.mean(((np.roll(u0,-1)-u0)/dx)**2)/2
            lag=np.unwrap(angles)[-1]+200*np.pi
            times=dt*np.arange(200*n+1)
            line='-' if n==20 else '--'
            color='#2474a5' if m=='Leapfrog' else '#c04a26'
            phaseaxes[0].plot(times,np.unwrap(angles)+2*np.pi*times,line,color=color,label=f'{m}, {n} ppw')
            phaseaxes[1].plot(times[1:],np.asarray(energy)/e0-1,line,color=color,label=f'{m}, {n} ppw')
            z=-1j*dt*oh
            advance=theta if m=="Leapfrog" else -np.angle(1+z+z*z/2+z**3/6+z**4/24)
            assert abs(lag-(200*np.pi-200*n*advance))<1e-8
            phases.append([m,n,lag,energy[-1]/e0-1])
        n=40; u=(-1.)**np.arange(n)
        for mult in (.99,1.01):
            nu=mult*(1 if m=="Leapfrog" else np.sqrt(2))
            final,v=evolve(m,u,np.zeros(n),1/n,nu/n,199,periodic=True)
            ampl=abs(final[0]) if m=="Leapfrog" else np.hypot(final[0],v[0]/(2*n))
            stable.append([m,nu,ampl])
            assert ampl<2 if mult<1 else ampl>1e4
    for ax,label in zip(axes,("Grid spacing","Time step")):
        ax.set_xlabel(label); ax.set_ylabel("RMS error"); ax.legend()
    save(fig,"convergence")
    for ax,ylabel in zip(phaseaxes,['Phase lag (rad)','Relative discrete energy change']):
        ax.set(xlabel='Physical periods',ylabel=ylabel);ax.legend(fontsize=7);ax.grid(alpha=.2)
    save(phasefig,'phase_energy')
    csvfile("convergence",["method","study","N or inverse dt","error","order","half dt error"],conv)
    table("convergence",["Method","Study","$N$ or $1/\\tau$","RMS","Order","Half-step RMS"],
          [[m,k,n,f"{e:.4e}","--" if p is None else f"{p:.3f}","--" if h is None else f"{h:.4e}"] for m,k,n,e,p,h in conv])
    for name,head,rows in [
        ("timing",["Method","Target","$N$","RMS","Median (ms)"],cost),
        ("standing",["Method","$N$","Max error","Order"],standing),
        ("phase",["Method","Points/wavelength","Lag (rad)","Relative energy change"],phases),
        ("stability",["Method","Courant number","Final amplitude"],stable)]:
        csvfile(name,head,rows)
        table(name,head,[["--" if v is None else f"{v:.5g}" if isinstance(v,float) else v for v in row] for row in rows])
