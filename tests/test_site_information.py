import unittest

import numpy as np

from action_exp.basis import clamped_bspline
from action_exp.site_information import evaluate


class SiteInformationTest(unittest.TestCase):
    def test_proportional_signal_and_noise_covariances_need_no_cross_site_reads(self):
        # The +/- axes give exactly identity covariance in coefficient coordinates.
        chart, _ = np.linalg.qr(clamped_bspline(np.linspace(0, 1, 21), 8))
        axes = np.sqrt(24.) * np.eye(24)
        paths = chart @ np.vstack((axes, -axes)).reshape(48, 8, 3)
        panel = {}
        for split in (0, 2):
            panel[f"target{split}"] = paths
            panel[f"history{split}"] = np.zeros((48, 3, 5))
            panel[f"record{split}"] = np.arange(48)
        panel["tick2"] = np.full(48, 1/30)
        panel["time2"] = np.tile(np.arange(21)/30, (48, 1))
        result = evaluate(panel)
        for case in result["cases"]:
            self.assertAlmostEqual(case["site"], case["full"], places=12)
        endpoint = result["servo_root_expected_square_mm"]
        np.testing.assert_allclose(list(endpoint["full"].values()), list(endpoint["site"].values()))
