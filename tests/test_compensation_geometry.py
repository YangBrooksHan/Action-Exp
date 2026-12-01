import unittest

import numpy as np

from action_exp.basis import clamped_bspline
from action_exp.compensation_geometry import diagnostic
from action_exp.servo_projection import fit


class CompensationGeometryTest(unittest.TestCase):
    def test_label_map_commutes_with_weighted_mixture_at_fixed_anchor(self):
        t = np.arange(21)/30
        b = clamped_bspline(t/t[-1], 8)
        y = np.random.default_rng(951).normal(size=(21, 2))
        # The initial response is measured separately from the predicted first row.
        operator = fit(t, np.eye(21), b, 5., 2., initial=np.zeros(21))
        q = fit(t, y, b, 5., 2., initial=np.zeros(2))
        np.testing.assert_allclose(q, operator @ y, atol=1e-13)
        mixing = np.array([.2, .8])
        np.testing.assert_allclose(q @ mixing, operator @ (y @ mixing), atol=1e-13)
        self.assertFalse(np.allclose(q, fit(t, y, b, 5., 2.)))

    def test_compression_and_noise_are_distinct_effects(self):
        t = np.arange(21)/30
        dense = diagnostic(t, np.eye(21))
        spline = diagnostic(t, clamped_bspline(t/t[-1], 8))
        self.assertLess(dense["discarded_to_retained_gain"], 1e-12)
        self.assertGreater(spline["discarded_to_retained_gain"], .4)
        self.assertGreater(dense["gaussian_w2_per_sqrt_rank"], .05)
