"""Independent domain truncation comparison at unchanged mesh spacing."""
import json
import numpy as np
from extended_models import Route,STATIONS
from output import OUT,csvfile

def run():
    params=json.loads((OUT/'data/fitted_parameters.json').read_text())['parameters']
    rows=[]
    for station in STATIONS:
        a=np.loadtxt(OUT/f'data/transfer_{station}.csv',delimiter=',',skiprows=1)
        t=a[:,0]
        for key in ['B0','Cpm','Dpm']:
            variable=key=='Dpm'
            r=Route(station,variable,h=1000)
            large=Route(station,variable,h=1000,pad=2000000,left_pad=1000000)
            p,_,_=r.simulate(t,params.get(key),original=key=='B0')
            z,_,_=large.simulate(t,params.get(key),original=key=='B0')
            err=float(max(abs(p-z)));rows.append([station,key,1000,err])
            assert err<1e-9,(station,key,err)
    csvfile('padding_checks',['station','model','h','max_difference_m'],rows)
