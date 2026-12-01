import unittest

import numpy as np

from action_exp.basis import MetricBasis, clamped_bspline, dct_basis
from action_exp.oracle import run


class BasisTests(unittest.TestCase):
    def test_spline_support_partition_and_endpoints(self):
        basis = clamped_bspline(np.linspace(0, 1, 40), 8)
        np.testing.assert_allclose(basis.sum(axis=1), 1, atol=1e-14)
        self.assertTrue(np.all(basis >= 0))
        self.assertTrue(np.all(np.count_nonzero(basis, axis=1) <= 4))
        np.testing.assert_array_equal(basis[[0, -1]], np.eye(8)[[0, -1]])

    def test_dct_orthogonality(self):
        basis = dct_basis(40, 8)
        np.testing.assert_allclose(basis.T @ basis, np.eye(8), atol=1e-14)

    def test_weighted_projection_and_prediction_error_split(self):
        rng = np.random.default_rng(11)
        basis = clamped_bspline(np.linspace(0, 1, 40), 8)
        metric = MetricBasis(basis, np.linspace(0.1, 2, 40))
        samples = rng.normal(size=(40, 3))
        pred = rng.normal(size=(8, 3))
        np.testing.assert_allclose(metric.decode(pred), basis @ metric.coefficients(pred), atol=1e-12)
        np.testing.assert_allclose(metric.encode(metric.decode(pred)), pred, atol=1e-12)
        errors = metric.error_terms(samples, pred)
        self.assertAlmostEqual(errors["total"], errors["floor"] + errors["prediction"], places=11)

    def test_invalid_metric_or_rank(self):
        with self.assertRaises(ValueError):
            MetricBasis(np.eye(2), [1, 0])
        with self.assertRaises(ValueError):
            MetricBasis(np.ones((4, 2)), np.ones(4))

    def test_synthetic_oracle_protected_channel(self):
        scores = run()
        self.assertLess(scores["spline"]["motion_rmse"], 1e-12)
        self.assertGreater(scores["spline"]["gripper_rmse"], 0.05)
        hybrid = scores["spline_protected_gripper"]
        self.assertLess(hybrid["gripper_rmse"], 1e-12)
        self.assertEqual(hybrid["gripper_onset_sample"], scores["true_gripper_onset_sample"])
