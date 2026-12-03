"""Physical inputs are SI. All absolute times are UTC seconds on 11 March."""
from dataclasses import dataclass
import hashlib
import numpy as np
from output import ROOT

CAT=(38.322,142.369)
EARLY=(38.,142.9)
SITE=(38.718,148.698)
ORIGIN=20760
SEARCH=20783+1200

def distance(point):
    p,q=np.deg2rad([point[0],SITE[0]])
    a=np.sin((q-p)/2)**2+np.cos(p)*np.cos(q)*np.sin(np.deg2rad(SITE[1]-point[1])/2)**2
    return 12742000*np.arcsin(np.sqrt(a))

@dataclass(frozen=True)
class Source:
    location:tuple=EARLY
    origin:int=ORIGIN
    width_factor:float=1.
    amplitude_factor:float=1.
    delay_factor:float=1.
    depth:float=5500.
    stress:float=4e6
    @property
    def radius(self):return (7*10**22.6/(16*self.stress))**(1/3)
    @property
    def width(self):return self.radius*self.width_factor
    @property
    def peak(self):return self.amplitude_factor*10**22.6*np.sin(np.deg2rad(15))/(2*30e9*np.pi*self.radius**2)
    @property
    def delay(self):return self.delay_factor*self.radius/2500
    @property
    def c(self):return np.sqrt(9.81*self.depth)
    def profile(self,x):
        return np.where(abs(x)<self.width,self.peak*np.cos(np.pi*x/(2*self.width))**2,0.)
    def trace(self,t):
        return self.profile(distance(self.location)-self.c*(t-self.origin-self.delay))
    def crossing(self,threshold):
        if not 0 < threshold < self.peak:
            raise ValueError('A rising transverse crossing requires 0 < threshold < peak')
        offset=2*self.width/np.pi*np.arccos(np.sqrt(threshold/self.peak))
        return self.origin+self.delay+(distance(self.location)-offset)/self.c

def raw():
    path=ROOT/"data"/"dart21418.txt"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="137061048c0d92b459f9e4ce865193bddf063309841e1876070a63bf3a269333"
    a=np.loadtxt(path)
    a=a[np.all(a[:,1:4]==[2011,3,11],axis=1)]
    t=(a[:,4:7]@[3600,60,1]).astype(int)
    y=np.where((a[:,7]==9999)|(a[:,9]==9999),np.nan,a[:,9])
    bg=y[(t>=18000)&(t<=20400)]
    centre=np.nanmedian(bg)
    return t,y-centre,1.4826*np.nanmedian(abs(bg-centre))

def detect(t,y,level,start=SEARCH,persist=120,cadence=60):
    if len(t)!=len(y) or np.any(np.diff(t)<=0):
        raise ValueError('Detector requires equal-length arrays and strictly increasing timestamps')
    first=None; prev=None
    for stamp,val in zip(t,y):
        if stamp<start: continue
        if not np.isfinite(val) or val<=level:
            first=None
        elif first is None or stamp-prev>cadence:
            first=stamp
        if first is not None and stamp-first>=persist:return int(first),int(stamp)
        prev=stamp
    return None,None

def utc(t):
    if t is None:return "--"
    h,r=divmod(int(round(t)),3600)
    m,s=divmod(r,60)
    return f"{h:02}:{m:02}:{s:02}"
