"""Check the local crossing theorem on the original finite source."""
import numpy as np
from arrival import Source,distance
from wave_solver import evolve,METHODS
from output import csvfile,table,save,plt
from extended_models import Route,RELEASE

def run():
    s=Source();delta=.00600453;star=s.crossing(delta);a=10.
    def deriv(t):
        z=distance(s.location)-s.c*(t-RELEASE)
        return s.peak*np.pi*s.c/(2*s.width)*np.sin(np.pi*z/s.width)
    m=min(deriv(star-a),deriv(star+a))
    curvature=s.peak*np.pi**2*s.c**2/(2*s.width**2)
    rows=[]
    for method in METHODS:
        for h in (4000,2000,1000,500):
            r=Route(21418,False,h=h);T=star+a+20-RELEASE
            steps=int(np.ceil(T/(.5*h/s.c)));dt=T/steps
            u=2*s.profile(r.x);u[[0,-1]]=0;trace=[u[r.receiver]]
            def record(j,z,v,prev):trace.append(z[r.receiver])
            evolve(method,u,np.zeros_like(u),h,dt,steps,edge_q=r.edge,observe=record)
            t=RELEASE+dt*np.arange(steps+1);z=np.asarray(trace);i=np.flatnonzero(z>delta)[0]
            crossing=np.interp(delta,z[i-1:i+1],t[i-1:i+1])
            mask=(t>=star-a-dt)&(t<=star+a+dt)
            eps=max(abs(z[mask]-s.trace(t[mask])))+curvature*dt**2/8
            bound=eps/m;valid=eps<m*a
            rows.append([method,h,dt,crossing-star,eps,m,bound,valid])
            if valid:assert abs(crossing-star)<=bound+1e-8
    csvfile('goal_bound',['method','h','dt','crossing_error_s','epsilon_m','slope_lower_bound','bound_s','hypothesis_satisfied'],rows)
    table('goal_bound',['Method','$h$ (m)','Error (s)','Bound (s)','Applicable'],
          [[m,h,f'{e:+.3f}',f'{b:.3f}','yes' if ok else 'no'] for m,h,dt,e,eps,sl,b,ok in rows])
    fig,ax=plt.subplots(figsize=(6.5,3.2))
    for method in METHODS:
        rr=[r for r in rows if r[0]==method]
        ax.loglog([r[1] for r in rr],[abs(r[3]) for r in rr],'o-',label=method)
        ax.loglog([r[1] for r in rr if r[-1]],[r[6] for r in rr if r[-1]],'--',label=method+' bound')
    ax.set(xlabel='Grid spacing (m)',ylabel='Continuous crossing error / bound (s)',title='Local goal error: only applicable bounds shown');ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,'goal_bound')
