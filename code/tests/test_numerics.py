"""Small structural regressions. Full convergence tests live in run_all.py."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from wave_solver import evolve
from arrival import detect,Source
from extended_models import Route,source_field,RELEASE,protocol,left_extension_multiplier,great_circle
from source_structure import coordinates
from plan_a import scores
from event_extension import fit_source
from source_sensitivity import experiment_cases
from types import SimpleNamespace
from inverse_solver import SourceInverse, box_linear, source_jacobian, SCALE

class StructureTests(unittest.TestCase):
    def test_continuation_preserves_measured_path_and_positivity(self):
        x=np.linspace(-200000,200000,101)
        for factor in (.25,1.,2.):
            multiplier=left_extension_multiplier(x,factor)
            self.assertTrue(np.all(multiplier>0))
            np.testing.assert_array_equal(multiplier[x>=0],np.ones(np.sum(x>=0)))
            self.assertAlmostEqual(multiplier[0],factor)
        for invalid in (0.,-1.,float('nan')):
            with self.assertRaises(ValueError):left_extension_multiplier(x,invalid)

    def test_backward_coordinate_extension_matches_forward_transect(self):
        from arrival import EARLY
        from extended_models import STATIONS
        x,lat,lon=great_circle(EARLY,STATIONS[21418][:2])
        a,b=coordinates(21418,x)
        np.testing.assert_allclose(a,lat,atol=1e-10)
        np.testing.assert_allclose(b,lon,atol=1e-10)

    def test_source_derivative_matches_centered_difference(self):
        x=np.linspace(-240000,240000,301)
        theta=np.array([4.,1.8,61.3,55.1,47.2])
        analytic=source_jacobian(x,theta)*SCALE
        for j in range(5):
            step=np.zeros(5);step[j]=SCALE[j]*1e-6
            finite=(source_field(x,theta+step)-source_field(x,theta-step))/(2e-6)
            np.testing.assert_allclose(analytic[:,j],finite,atol=2e-6,rtol=2e-5)

    def test_box_amplitudes_match_independent_solver(self):
        from scipy.optimize import lsq_linear
        rng=np.random.default_rng(217)
        matrix=rng.normal(size=(20,2));target=matrix@np.array([3.,-2.])+rng.normal(size=20)
        expected=lsq_linear(matrix,target,bounds=([.05,0],[8,8])).x
        np.testing.assert_allclose(box_linear(matrix,target,np.array([.05,0]),np.array([8.,8.])),expected,atol=1e-7)
        fixed=box_linear(matrix,target,np.array([.05,2.]),np.array([8.,2.]))
        self.assertEqual(fixed[1],2.)

    def test_regularized_box_amplitude_perturbation_bound(self):
        rng=np.random.default_rng(819)
        matrix=rng.normal(size=(12,2));lam=.3
        target=rng.normal(size=12);change=rng.normal(size=12)*.02
        augmented=np.vstack((matrix,np.sqrt(lam)*np.eye(2)))
        a=box_linear(augmented,np.r_[target,[0.,0.]],np.zeros(2),np.ones(2))
        b=box_linear(augmented,np.r_[target+change,[0.,0.]],np.zeros(2),np.ones(2))
        self.assertLessEqual(np.linalg.norm(b-a),np.linalg.norm(change)/(2*np.sqrt(lam))+1e-12)

    def test_variable_projection_derivative(self):
        x=np.linspace(-200000,200000,121)
        y=source_field(x,[4.,1.8,61.3,55.1,47.2])
        q=np.array([59.5,58.4,50.7])/SCALE[[2,3,4]]
        for options in ({},{'negative_upper':.2},{'fixed_negative':.9}):
            problem=SourceInverse(x,np.eye(len(x)),y,True,lam=.1,**options)
            analytic=problem.projected(q)[2]
            for j in range(3):
                step=np.zeros(3);step[j]=1e-6
                finite=(problem.projected(q+step)[1]-problem.projected(q-step)[1])/(2e-6)
                np.testing.assert_allclose(analytic[:,j],finite,rtol=2e-4,atol=2e-5)

    def test_joint_and_projected_synthetic_inverse_agree(self):
        x=np.linspace(-200000,200000,121)
        truth=np.array([4.,1.8,61.3,55.1,47.2])
        problem=SourceInverse(x,np.eye(len(x)),source_field(x,truth),True)
        a=problem.solve(np.array([4.,2.,60.,60.,60.]),'joint')
        b=problem.solve(np.array([4.,2.,60.,60.,60.]),'projected')
        self.assertTrue(a['success'] and b['success'])
        self.assertAlmostEqual(a['objective'],b['objective'],places=9)
        np.testing.assert_allclose(a['theta'],b['theta'],atol=1e-4)

    def test_regularization_rejects_invalid_strength(self):
        for value in (-1.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                fit_source(None,None,None,False,regularization=value)

    def test_regularization_changes_the_fitted_source(self):
        route=SimpleNamespace(x=np.linspace(-200000,200000,101))
        matrix=np.eye(99)
        truth=np.array([7.,0.,60.,60.,60.])
        y=source_field(route.x[1:-1],truth)
        t=np.arange(len(y))
        free,free_info=fit_source(route,t,y,False,receiver_matrix=matrix,regularization=0.)
        penalized,penalized_info=fit_source(route,t,y,False,receiver_matrix=matrix,regularization=1000.)
        idx=[0,2,3];prior=np.array([4.,2.,60.,60.,60.]);scale=np.array([8.,8.,160.,160.,160.])
        self.assertLess(np.linalg.norm((penalized[idx]-prior[idx])/scale[idx]),
                        np.linalg.norm((free[idx]-prior[idx])/scale[idx]))
        self.assertEqual(free_info['regularization'],0.)
        self.assertEqual(penalized_info['regularization'],1000.)

    def test_duration_evaluation_is_after_every_training_window(self):
        cases=experiment_cases(protocol())
        self.assertEqual(len(cases),40)
        for case in cases:
            self.assertLess(case['train_end'],case['time_window'][0])

    def test_zero_and_perfect_prediction_skill(self):
        t=np.array([0,60,120])
        y=np.array([0.,2.,-1.])
        zero=scores(t,y,np.zeros_like(y))
        perfect=scores(t,y,y)
        self.assertEqual(zero[4],1.)
        self.assertEqual(zero[5],0.)
        self.assertEqual(perfect[1],0.)
        self.assertEqual(perfect[5],1.)
        self.assertEqual(perfect[7],0)

    def test_bundled_protocol(self):
        config=protocol()
        self.assertEqual(config['training_station'],21418)
        self.assertEqual(config['training_window_UTC_seconds'],[22080,23220])
        self.assertEqual(config['station_holdouts'],[21401,21413])
        self.assertEqual(config['fitting_regularization'],.001)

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
