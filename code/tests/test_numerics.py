"""Small structural regressions. Full convergence tests live in run_all.py."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from wave_solver import evolve
from arrival import detect,Source
from extended_models import Route,source_field,RELEASE

class StructureTests(unittest.TestCase):
    def test_periodic_flux_sbp(self):
        rng=np.random.default_rng(7);u=rng.normal(size=31);v=rng.normal(size=31)
        q=1+rng.random(31);h=.1
        flux=q*(np.roll(v,-1)-v)/h
        Lv=(flux-np.roll(flux,1))/h
        left=h*np.dot(u,Lv)
        right=-h*np.sum(q*(np.roll(u,-1)-u)*(np.roll(v,-1)-v)/h**2)
        self.assertAlmostEqual(left,right,places=11)

    def test_dirichlet_stage_constraints(self):
        u=np.sin(np.pi*np.linspace(0,1,41));u[[0,-1]]=0
        for method in ['Leapfrog','RK4']:
            z,v=evolve(method,u,np.zeros_like(u),.025,.01,20)
            self.assertEqual(z[0],0);self.assertEqual(z[-1],0)
            self.assertEqual(v[0],0);self.assertEqual(v[-1],0)

    def test_lf_returns_halfstep_velocity(self):
        z,v=evolve('Leapfrog',np.ones(10),np.full(10,2.),.1,.02,5,periodic=True)
        np.testing.assert_allclose(z,1.2,atol=1e-13)
        np.testing.assert_allclose(v,2.,atol=1e-13)

    def test_detector_missing_breaks_persistence(self):
        t=np.arange(0,361,60);y=np.array([2,2,np.nan,2,2,2,2.])
        self.assertEqual(detect(t,y,1,start=0),(180,300))
        self.assertEqual(detect(t,np.zeros(7),1,start=0),(None,None))

    def test_detector_gap_breaks_persistence(self):
        self.assertEqual(detect(np.array([0,60,240,300,360]),np.ones(5)*2,1,start=0),(240,360))

    def test_original_half_amplitude(self):
        s=Source();r=Route(21418,False,h=2000)
        tt=np.arange(22200,24000,60)
        pred,_,_=r.simulate(tt,original=True)
        self.assertLess(max(abs(pred-s.trace(tt))),.006)

if __name__=='__main__':unittest.main()
