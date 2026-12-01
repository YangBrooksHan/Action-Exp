import unittest

import numpy as np

from action_exp.native_speed import projection_scores, seed_error_terms


class ProjectionControlTest(unittest.TestCase):
    def test_projection_can_help_or_hurt(self):
        t = np.arange(40, dtype=float)
        signal = np.stack([(-1.)**t, 0.01*t], axis=1)
        mask = np.ones(signal.shape, dtype=bool)
        truth_preserved = projection_scores(signal, signal, mask)
        self.assertEqual(truth_preserved["dense_mse"], 0.)
        self.assertGreater(truth_preserved["projected_mse"], 0.1)
        spurious = projection_scores(signal*0, signal, mask)
        self.assertGreater(spurious["dense_mse"], spurious["projected_mse"])
        mask[0, 0] = False
        masked = projection_scores(signal, signal, mask)
        self.assertEqual(masked["complete_channels"], 1)
        self.assertLess(masked["projected_mse"], 1e-24)

    def test_seed_average_and_spread_separate(self):
        target = np.array([1., 1.])
        out = seed_error_terms([target+1, target-1], target)
        self.assertEqual(out, dict(center_mse=0., spread_mse=1., total_mse=1.))
        out = seed_error_terms([target+1]*4, target)
        self.assertEqual(out, dict(center_mse=1., spread_mse=0., total_mse=1.))
