import unittest

import numpy as np

from action_exp.recorded_oracle import event_bracket, quadrature, speed_p95


class RecordedOracleTests(unittest.TestCase):
    def test_next_tick_interval_with_downsampling(self):
        times = np.arange(9) * 0.04
        labels = (np.arange(9) >= 6).astype(int)
        lo, hi = event_bracket(times, labels, np.array([0, 4, 8]))
        self.assertAlmostEqual(lo, 0.20)
        self.assertAlmostEqual(hi, 0.32)
        self.assertLessEqual(abs((lo + hi) / 2 - times[6]), (hi - lo) / 2)
        self.assertEqual(event_bracket(times, labels, np.arange(9)), (times[6], times[6]))

    def test_speed_and_trapezoid_on_nonuniform_times(self):
        times = np.array([0, 0.1, 0.2, 0.25])
        np.testing.assert_allclose(quadrature(times), [0.2, 0.4, 0.3, 0.1])
        self.assertAlmostEqual(speed_p95(times, times[:, None] * np.array([3, 4, 0])), 5)
