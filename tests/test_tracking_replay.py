import unittest

import numpy as np

from action_exp.tracking_replay import track
from action_exp.servo_projection import fit
from action_exp.basis import clamped_bspline
from action_exp.recorded_oracle import quadrature


class TrackingReplayTest(unittest.TestCase):
    def test_ramp_solution_on_irregular_grid(self):
        t = np.array([0., .005, .1, .32, .83])
        ref = t[:, None]
        for a in (1., 2.):
            rate = 2*np.pi*2.0
            expected = t + a/rate*np.expm1(-rate*t/a)
            np.testing.assert_allclose(track(t,ref,ref[0],2.,a)[:,0], expected, atol=1e-14)

    def test_constant_command_from_shifted_initial_state(self):
        t = np.array([0., .04, .13])
        ref = np.ones((3,1))
        np.testing.assert_allclose(track(t,ref,[2.],5.,1.)[:,0],1+np.exp(-10*np.pi*t))

    def test_aware_solution_is_stationary_and_improves_delivered_error(self):
        t = np.linspace(0, 1, 40)**1.2
        y = np.column_stack((t*t, 1+np.sin(8*t)))
        basis = clamped_bspline(t, 8)
        w = quadrature(t)
        plain = basis @ np.linalg.lstsq(np.sqrt(w)[:,None]*basis,np.sqrt(w)[:,None]*y,rcond=None)[0]
        ref = fit(t,y,basis,5,2)
        response = track(t,ref,y[0],5,2)
        operator = track(t,basis,np.zeros(8),5,2)
        grad = operator.T @ (w[:,None]*(response-y)) + basis.T @ (w[:,None]*(ref-y))
        np.testing.assert_allclose(grad,0,atol=1e-12)
        def error(r):
            return w @ np.sum((track(t,r,y[0],5,2)-y)**2,axis=1)
        self.assertLess(error(ref),error(plain))
