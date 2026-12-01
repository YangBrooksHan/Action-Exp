import unittest

import numpy as np

from action_exp.basis import MetricBasis, clamped_bspline
from action_exp.diagnostics import overlap_disagreement, signed_response


class DiagnosticsTests(unittest.TestCase):
    def test_overlap_equals_weighted_pair_disagreement(self):
        values = np.array([1.0, 2.0, 4.0])
        weights = np.array([1.0, 2.0, 3.0])
        score, count = overlap_disagreement(values[:, None, None], weights[:, None, None])
        expected = sum(weights[i] * weights[j] * (values[i] - values[j])**2
                       for i in range(3) for j in range(i + 1, 3)) / weights.sum()
        self.assertAlmostEqual(score, expected)
        self.assertEqual(count, 1)

    def test_missing_overlap_is_counted_separately(self):
        values = np.array([[1.0, 2.0, np.nan], [1.0, np.nan, 3.0]])[:, :, None]
        weights = np.isfinite(values).astype(float)
        self.assertEqual(overlap_disagreement(values, weights), (0.0, 1))

    def test_raw_spline_support_and_artificial_solver_mixing(self):
        basis = clamped_bspline(np.linspace(0, 1, 40), 8)
        metric = MetricBasis(basis, np.ones(40))
        edit = metric.factor[:, [0]]
        baseline = np.zeros((40, 1))
        support = basis[:, [0]] != 0
        direct = metric.decode(edit)
        scores = signed_response(direct, -direct, baseline, support, np.ones_like(direct))
        self.assertLess(scores["odd_outside"], 1e-25)
        self.assertGreater(scores["odd_inside"], 0)
        self.assertEqual(scores["even_total"], 0)
        mixed = metric.decode(edit + metric.factor[:, [7]])
        scores = signed_response(mixed, -mixed, baseline, support, np.ones_like(direct))
        self.assertGreater(scores["odd_outside"], 0)

    def test_symmetric_change_is_even(self):
        base = np.zeros((2, 1))
        altered = np.ones((2, 1))
        scores = signed_response(altered, altered, base, base.astype(bool), altered)
        self.assertEqual(scores, dict(odd_inside=0.0, odd_outside=0.0, even_total=2.0))
