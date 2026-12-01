import unittest
import numpy as np
from action_exp.posttrain_wrist import fit_join


class PosttrainJoinTest(unittest.TestCase):
    def test_exact_cubic_in_physical_time(self):
        for rate in (20, 25):
            t = np.arange(round(.8*rate)+1)/rate
            result = fit_join(t, np.stack((t, t**2, t**3), axis=1))
            self.assertLess(max(result.values()), 1e-8)

    def test_corner_has_known_jump_but_continuous_position(self):
        t = np.arange(17)/20
        xyz = np.repeat(np.abs(t[:, None]-.4), 3, axis=1)
        result = fit_join(t, xyz)
        self.assertAlmostEqual(result['boundary_speed_mm_s'], 2000*np.sqrt(3))
        self.assertLess(result['boundary_position_mm'], 1e-9)
        self.assertGreater(result['glued_rmse_mm'], result['free_rmse_mm'] + 1)
