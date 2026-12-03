from dataclasses import replace
from itertools import product
import numpy as np
from arrival import Source,CAT,SEARCH,raw,distance,detect,utc
from output import csvfile,table,save,plt
from wave_solver import METHODS,evolve

def scenarios():
    t,y,scale=raw()
    tsel=(t>=20783)&(t<=25200)&(t%60==0)
    t,y=t[tsel],y[tsel]
    d=5*scale; nominal=Source()
    onset,confirm=detect(t,y,d)
    assert (onset,confirm)==(22320,22440)
    rows=[]
    for label,changes in [
        ("Nominal",{}),("Catalogue position",dict(location=CAT)),("Origin +23 s",dict(origin=20783)),
        ("Catalogue position and origin",dict(location=CAT,origin=20783)),
        ("Immediate release",dict(delay_factor=0)),("Double delay",dict(delay_factor=2)),
        ("Half-width factor 0.8",dict(width_factor=.8)),("Half-width factor 1.2",dict(width_factor=1.2)),
        ("Double peak",dict(amplitude_factor=2)),("Half peak",dict(amplitude_factor=.5)),
        ("Stress drop 2 MPa",dict(stress=2e6)),("Stress drop 8 MPa",dict(stress=8e6))]:
        source=replace(nominal,**changes)
        a,b=detect(t,source.trace(t),d)
        rows.append([label,source.crossing(d),a,b,(a-onset)/60])
    csvfile("assumptions",["setting","cross_s","start_s","confirm_s","error_min"],rows)
    table("assumptions",["Setting","Crossing","Start","Confirm","Error (min)"],
          [[s,utc(x),utc(a),utc(b),f"{r:+.0f}"] for s,x,a,b,r in rows])
    phases=[]
    for k in (1,2,3,5):
        for phase in range(k):
            tt=t[(t//60)%k==phase]; yy=y[(t//60)%k==phase]
            o,oc=detect(tt,yy,d,cadence=k*60)
            a,b=detect(tt,nominal.trace(tt),d,cadence=k*60)
            phases.append([k,phase,utc(o),utc(oc),utc(a),utc(b),(a-o)//60])
    csvfile("phases",["step_min","offset_min","obs","confirmation","model","confirmation","residual_min"],phases)
    table("sampling",["Step (min)","Phase","Obs.","Confirmed","Model","Confirmed","$R$ (min)"],phases)
    rules=[]
    for start,mul,hold in product((0,10,20),(4,5,6),(60,120,180)):
        args=dict(start=20783+start*60,persist=hold)
        o,_=detect(t,y,mul*scale,**args); a,_=detect(t,nominal.trace(t),mul*scale,**args)
        rules.append([start,mul,hold,utc(o),utc(a),(a-o)/60])
    csvfile("rules",["start_min","threshold_scales","hold_s","obs","model","error_min"],rules)
    summary=[]
    for start in (0,10,20):
        errs=[r[-1] for r in rules if r[0]==start]
        summary.append([start,min(errs),max(errs),sum(abs(e)<=2 for e in errs),len(errs)])
    table("rules",["Search start (min)","Min $R$","Max $R$","Within 2 min","Cases"],summary)
    widths=np.linspace(.6,1.5,91); depths=np.linspace(4500,6500,51)
    rr=np.zeros((len(depths),len(widths))); elapsed=np.zeros_like(rr)
    mesh=[]
    for j,h in enumerate(depths):
        for i,w in enumerate(widths):
            s=replace(nominal,depth=h,width_factor=w)
            a,_=detect(t,s.trace(t),d)
            rr[j,i]=(a-onset)/60
            elapsed[j,i]=(s.crossing(d)-onset)/60
            mesh.append([w,h,rr[j,i],elapsed[j,i]])
    csvfile("joint",["width_factor","H_m","sampled_residual_min","continuous_minus_observed_min"],mesh)
    fig,ax=plt.subplots(figsize=(7,4))
    im=ax.pcolormesh(widths,depths,rr,cmap="RdBu_r",shading="nearest",vmin=-7,vmax=7)
    ax.contour(widths,depths,(abs(rr)<=2).astype(float),levels=[.5],colors="black",linewidths=2)
    cs=ax.contour(widths,depths,elapsed,levels=[-2,0,2],colors="0.28",linestyles="dashed",linewidths=.8)
    ax.clabel(cs,fmt="%g min"); ax.plot(1,5500,"*",ms=14,color="gold",mec="black")
    ax.set(xlabel="Directional width / nominal radius",ylabel="Effective depth (m)")
    fig.colorbar(im,ax=ax,label="Sampled arrival residual (min)");save(fig,"joint")
    valid=widths[abs(rr[25])<=2]
    table("slice",["Depth","Smallest passing factor","Largest passing factor","Grid increment"],
          [["5500 m",f"{valid.min():.2f}",f"{valid.max():.2f}","0.01"]])
    catalogue_center=20783+distance(CAT)/nominal.c
    early_center=20783+distance(nominal.location)/nominal.c
    immediate=replace(nominal,delay_factor=0)
    stages=[("Catalogue point centre",catalogue_center),("Early coordinates",early_center),
            ("Minute origin",early_center-23),("Finite rising crossing",immediate.crossing(d)),
            ("Effective release",nominal.crossing(d)),("UTC sampled start",rows[0][2])]
    table("attribution",["Step","Time UTC","Increment (s)","Increment (min)"],
          [[name,utc(value),"--" if i==0 else f"{value-stages[i-1][1]:+.2f}",
            "--" if i==0 else f"{(value-stages[i-1][1])/60:+.2f}"] for i,(name,value) in enumerate(stages)])
    return nominal,d

def simulate(s,h,dt,method,pad=900000):
    L=distance(s.location)
    x=L+h*np.arange(-int(np.ceil((L+pad)/h)),int(np.ceil(pad/h))+1)
    j=np.argmin(abs(x-L))
    u=2*s.profile(x); trace=[u[j]]
    release=s.origin+s.delay
    steps=int(np.ceil((24000-release)/dt))
    def record(step,field,v,prev):trace.append(field[j])
    evolve(method,u,np.zeros_like(x),h,dt,steps,speed=s.c,observe=record)
    return release+dt*np.arange(steps+1),np.array(trace)

def physical(s,d):
    tt=np.arange(22080,24001,60)
    exact=s.trace(tt); ref=s.crossing(d)
    rows=[]; representative=None
    for method in METHODS:
        studies=[("Joint",h,.5*h/s.c) for h in (4000,2000,1000,500)]
        studies += [("Time",2000,dt) for dt in (6,3,1.5,.75)]
        studies += [("Space",h,.75) for h in (4000,2000,1000,500)]
        for study,h,dt in studies:
            t,trace=simulate(s,h,dt,method)
            i=np.flatnonzero(trace>d)[0]; cross=np.interp(d,trace[i-1:i+1],t[i-1:i+1])
            sampled=np.interp(tt,t,trace)
            a,b=detect(tt,sampled,d)
            rows.append([method,study,h,dt,np.max(abs(sampled-exact)),cross-ref,utc(a),utc(b)])
            if study=="Joint" and h==500 and method=="RK4":representative=sampled
    # An enlarged domain and the same receiver-aligned grid give the same trace.
    for method in METHODS:
        t1,u1=simulate(s,2000,3,method)
        t2,u2=simulate(s,2000,3,method,pad=1200000)
        assert np.array_equal(t1,t2) and np.max(abs(u1-u2))<1e-10
    csvfile("grids",["method","study","h_m","dt_s","max_trace_error_m","crossing_error_s","start","confirm"],rows)
    for study in ("Joint","Space","Time"):
        table("grid"+study,["Method","$h$ (m)","$\\tau$ (s)","Max error (m)","Crossing error (s)","Start UTC"],
              [[m,h,f"{dt:.3f}",f"{err:.2e}",f"{cr:+.3f}",a] for m,k,h,dt,err,cr,a,b in rows if k==study])
    # UTC-minute comparison to the archived observation without gap interpolation.
    tobs,y,scale=raw()
    yy=np.array([y[tobs==t][0] for t in tt]); assert np.isfinite(yy).all()
    obs_peak=np.argmax(yy[(tt>=22320)&(tt<=23100)])
    peakmask=(tt>=22320)&(tt<=23100)
    rows=[]
    for name,values in [("NOAA",yy),("Analytic",exact),("RK4 500 m",representative)]:
        j=np.argmax(values[peakmask])
        rows.append([name,utc(tt[peakmask][j]),max(values[peakmask]),min(values),values[tt==23100][0],np.sqrt(np.mean((values-yy)**2))])
    csvfile("wave_metrics",["series","crest_utc","crest_m","min_m","at_0625_m","RMSE_m"],rows)
    table("wave_metrics",["Series","Crest UTC","Crest (m)","Min (m)","06:25 (m)","RMSE (m)"],
          [[n,t,*[f"{v:.3f}" for v in vals]] for n,t,*vals in rows])
    csvfile("waveforms",["UTC_s","observed_m","analytic_m","RK4_m"],zip(tt,yy,exact,representative))
    fig,axes=plt.subplots(2,1,figsize=(8,6))
    for ax,mask in zip(axes,[tt<=24000,tt<=22560]):
        minutes=(tt[mask]-21600)/60
        ax.plot(minutes,yy[mask],"o-",ms=3,label="NOAA")
        ax.plot(minutes,exact[mask],label="Exact",color="#c25016")
        ax.plot(minutes,representative[mask],"x",label="RK4, 500 m",ms=4)
        ax.axhline(d,color="0.3",ls=":",label="Threshold")
        ax.set(xlabel="Minutes after 06:00 UTC",ylabel="Anomaly (m)");ax.legend(fontsize=8,ncol=4)
    save(fig,"waveform")
    dispersion=[]
    for h in (4000,500):
        dt=.5*h/s.c
        for wavelength in (2*s.width,s.width/2):
            k=2*np.pi/wavelength
            oh=2*s.c*np.sin(k*h/2)/h
            z=1j*oh*dt
            for m,w in zip(METHODS,(2*np.arcsin(oh*dt/2)/dt,np.angle(1+z+z**2/2+z**3/6+z**4/24)/dt)):
                delay=distance(s.location)*(1/(w/k)-1/s.c)
                dispersion.append([m,h,wavelength/1000,delay])
    csvfile("route_dispersion",["method","h_m","wavelength_km","phase_delay_s"],dispersion)
    table("route_dispersion",["Method","$h$ (m)","Wavelength (km)","Phase delay (s)"],
          [[m,h,f"{lam:.1f}",f"{delay:.4f}"] for m,h,lam,delay in dispersion])
