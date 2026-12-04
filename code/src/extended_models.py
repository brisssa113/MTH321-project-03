"""Independent bathymetry, common source family, and exact semidiscrete receiver.

SI units except source parameter d and widths, which are in km. Inverse solves
use only station 21418 and the predeclared training window. Eigensolutions are
fixed-grid references; the reported event traces also run LF and RK4.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import eigh_tridiagonal
from arrival import Source, EARLY
from output import ROOT
from wave_solver import evolve

G=9.81
STATIONS={21418:(38.718,148.698,5500.),
          21401:(42.617,152.583,5264.),21413:(30.528,152.123,5874.)}
RELEASE=Source().origin+Source().delay

def great_circle(start,end,count=401):
    def xyz(p):
        a,b=np.deg2rad(p)
        return np.array([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)])
    p,q=xyz(start),xyz(end); angle=np.arccos(np.clip(p@q,-1,1))
    s=np.linspace(0,1,count)
    r=(np.sin((1-s)*angle)[:,None]*p+np.sin(s*angle)[:,None]*q)/np.sin(angle)
    lat=np.rad2deg(np.arctan2(r[:,2],np.hypot(r[:,0],r[:,1])))
    lon=np.rad2deg(np.arctan2(r[:,1],r[:,0]))
    return s*6371000*angle,lat,lon

def bathymetry(station):
    a=np.loadtxt(ROOT/'data/etopo_region.csv',delimiter=',',skiprows=2)
    lat,lon=np.unique(a[:,0]),np.unique(a[:,1])
    z=a[:,2].reshape(len(lat),len(lon))
    grid=RegularGridInterpolator((lat,lon),z,bounds_error=True)
    x,la,lo=great_circle(EARLY,STATIONS[station][:2])
    depth=-grid(np.column_stack([la,lo]))
    if np.min(depth)<=0:raise ValueError('Prescribed ray intersects land')
    return x,depth,la,lo

def observed(station):
    a=np.loadtxt(ROOT/f'data/dart{station}.txt')
    a=a[np.all(a[:,1:4]==[2011,3,11],axis=1)]
    t=(a[:,4:7]@[3600,60,1]).astype(int)
    y=np.where((a[:,7]==9999)|(a[:,9]==9999),np.nan,a[:,9])
    bg=y[(t>=18000)&(t<=20400)]
    b=np.nanmedian(bg); scale=1.4826*np.nanmedian(abs(bg-b))
    return t,y-b,float(b),float(scale)

def cosine_bump(s):
    return np.where(abs(s)<1,np.cos(np.pi*s/2)**2,0.)

def source_field(x,theta):
    ap,an,d,wp,wn=np.asarray(theta,float)
    return ap*cosine_bump((x-d*1000)/(wp*1000))-an*cosine_bump((x+d*1000)/(wn*1000))

def left_extension_multiplier(x,factor,transition=100000.):
    """Positive coefficient scenario, equal to one on the measured x>=0 path."""
    if not np.isfinite(factor) or factor<=0 or not np.isfinite(transition) or transition<=0:
        raise ValueError('Continuation factor and transition must be positive and finite')
    u=np.clip(-np.asarray(x)/transition,0.,1.)
    return 1+(factor-1)*(3*u**2-2*u**3)

@dataclass
class Route:
    station:int
    variable:bool
    h:float=2000.
    pad:float=1500000.
    left_pad:float=500000.
    left_depth_factor:float=1.

    def __post_init__(self):
        self.path,self.depth,self.lat,self.lon=bathymetry(self.station)
        self.L=self.path[-1]
        self.x=self.L+self.h*np.arange(-int(np.ceil((self.L+self.left_pad)/self.h)),int(np.ceil(self.pad/self.h))+1)
        self.receiver=int(np.argmin(abs(self.x-self.L)))
        # Measured transect on [0,L], constant continuation beyond either endpoint.
        # This is a disclosed source-region/padding approximation, not measured land.
        self.H=np.interp(self.x,self.path,self.depth) if self.variable else np.full_like(self.x,STATIONS[self.station][2])
        multiplier=left_extension_multiplier(self.x,self.left_depth_factor)
        if not self.variable and self.left_depth_factor!=1:
            raise ValueError('Source-region depth scenarios apply only to variable-depth routes')
        if self.left_depth_factor!=1:
            self.H=self.H*multiplier
        self.edge=G*(self.H[:-1]+self.H[1:])/2
        self.diag=(self.edge[:-1]+self.edge[1:])/self.h**2
        self.off=-self.edge[1:-1]/self.h**2

    def receiver_map(self,times):
        """Exact homogeneous Dirichlet semidiscrete U(t)=cos(sqrt(A)t)U0."""
        lam,Q=eigh_tridiagonal(self.diag,self.off)
        assert np.min(lam)>0
        elapsed=np.maximum(0,np.asarray(times)-RELEASE)
        K=(np.cos(elapsed[:,None]*np.sqrt(lam))*Q[self.receiver-1][None,:])@Q.T
        return K

    def predict(self,times,theta,K=None):
        if K is None:K=self.receiver_map(times)
        return K@source_field(self.x[1:-1],theta)

    def simulate(self,times,theta=None,method='Leapfrog',original=False,nu=.5):
        elapsed=np.asarray(times)-RELEASE
        target=float(max(elapsed.max(),1.))
        dt_req=nu*self.h/np.sqrt(max(self.edge))
        steps=int(np.ceil(target/dt_req));dt=target/steps
        field=2*Source().profile(self.x) if original else source_field(self.x,theta)
        field[[0,-1]]=0
        trace=[float(field[self.receiver])]
        def record(j,u,v,prev):trace.append(float(u[self.receiver]))
        evolve(method,field,np.zeros_like(field),self.h,dt,steps,edge_q=self.edge,observe=record)
        result=np.interp(np.maximum(elapsed,0),dt*np.arange(steps+1),trace)
        return result,dt,steps

def protocol():
    return json.loads((ROOT/'data/experiment_protocol.json').read_text(encoding='utf-8'))
