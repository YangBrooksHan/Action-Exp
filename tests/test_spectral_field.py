import unittest

import numpy as np

from action_exp.spectral_field import euler_amplitude, gaussian_path, mean_field_control
from action_exp.spectral_panel import normal_crps
from action_exp.trajectory_scores import fair_trajectory_scores


class SpectralTests(unittest.TestCase):
    def test_closed_form_paths(self):
        eigen = np.array([1e-4, .1, 1., 3.])
        for family in ("independent", "bridge", "transport"):
            np.testing.assert_allclose(gaussian_path(0., eigen, family)[0], 1.)
            np.testing.assert_allclose(gaussian_path(1., eigen, family)[0], eigen)
            v, derivative = gaussian_path(.41, eigen, family)
            plus, _ = gaussian_path(.410001, eigen, family)
            np.testing.assert_allclose((plus-v)/1e-6, derivative, atol=6e-6)
        for steps in (1, 4, 12):
            np.testing.assert_allclose(euler_amplitude(eigen, "transport", steps), np.sqrt(eigen))
        c = (np.sqrt(1+4*eigen)-1)/2
        np.testing.assert_allclose(c/(eigen-c*c), 1.)

    def test_finite_ensemble_moments(self):
        for members in (4, 16):
            trial = mean_field_control(members)
            self.assertAlmostEqual(trial["variance"], trial["expected_variance"], delta=.02)
            self.assertAlmostEqual(trial["pair_covariance"], trial["expected_pair_covariance"], delta=.012)

    def test_scores_and_point_mass(self):
        self.assertAlmostEqual(normal_crps(np.ones(1), np.zeros(1))[0], 1.)
        self.assertAlmostEqual(normal_crps(np.zeros(1), np.ones(1))[0], (np.sqrt(2.)-1)/np.sqrt(np.pi))
        time = np.arange(5)/30
        zero = np.zeros((5, 3))
        values = fair_trajectory_scores(zero, zero, np.ones_like(zero), time, 1/30)
        np.testing.assert_allclose(values, 1000*np.array([1.,np.sqrt(3.),np.sqrt(3.)]))
