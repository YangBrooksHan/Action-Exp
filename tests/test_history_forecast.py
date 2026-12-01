import unittest

import numpy as np

from action_exp.history_forecast import features, readout, risk_contrast


class ForecastTest(unittest.TestCase):
    def test_translation_rotation_and_known_anchor(self):
        rng = np.random.default_rng(72)
        p = rng.normal(size=(20,3))
        rotation, _ = np.linalg.qr(rng.normal(size=(3,3)))
        np.testing.assert_allclose(features(p@rotation + 3), rotation.T @ features(p), atol=1e-12)
        h = [features(p), features(p*.5)]
        targets = [np.vstack([np.zeros(3),p]),np.vstack([np.zeros(3),p*.5])]
        w = readout(h,targets,[1,2],.1)
        np.testing.assert_allclose(w[:,0],0)
        # Replicating all windows of just one recording preserves recording weights.
        repeated = readout(h+h[:1],targets+targets[:1],[1,2,1],.1)
        np.testing.assert_allclose(w,repeated,atol=1e-12)

    def test_forecast_residual_can_reverse_preferred_command(self):
        weights = np.ones(2)/2
        base = np.zeros((2,3))
        changed = base+1
        perfect = risk_contrast(base,changed,changed,changed,weights)
        reversed_order = risk_contrast(base,changed,changed,base,weights)
        self.assertLess(perfect[2],0)
        self.assertGreater(reversed_order[2],0)
        self.assertEqual(reversed_order[2],sum(reversed_order[:2]))
