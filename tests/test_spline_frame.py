import unittest

import numpy as np

from action_exp.basis import clamped_bspline
from action_exp.spline_frame import attention_frame, overlap_bias


class SplineFrameTest(unittest.TestCase):
    def test_change_of_chart_and_nonlinear_velocity(self):
        basis = clamped_bspline(np.linspace(0, 1, 21), 8)
        chart, _ = np.linalg.qr(basis)
        rng = np.random.default_rng(841)
        rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        state = rng.normal(size=(8, 3))
        for kind in ("canonical", "sites", "polar", "grid", "paired-sites", "servo-sites"):
            lift, read, _ = attention_frame(chart, kind, chart)
            other, pull, _ = attention_frame(chart @ rotation, kind, chart)
            with self.subTest(kind=kind):
                np.testing.assert_allclose(read @ lift, np.eye(8), atol=1e-13)
                np.testing.assert_allclose(other, lift @ rotation, atol=1e-13)
                expected = chart @ read @ np.tanh(lift @ state)
                actual = chart @ rotation @ pull @ np.tanh(other @ rotation.T @ state)
                np.testing.assert_allclose(expected, actual, atol=1e-13)

    def test_direct_attention_sign_counterexample(self):
        x = np.array([[1.], [1.]])
        rotation = np.diag([-1., 1.])
        def attention(v):
            weights = np.exp(v @ v.T)
            return (weights / weights.sum(axis=1, keepdims=True)) @ v
        np.testing.assert_allclose(rotation @ attention(rotation.T @ x), np.tanh(1.) * x)
        self.assertGreater(np.linalg.norm(attention(x) - rotation @ attention(rotation.T @ x)), .3)

    def test_overlap_support_and_permutation(self):
        weighted = np.exp(overlap_bias(21, 8, "weighted"))
        support = np.exp(overlap_bias(21, 8, "support"))
        shuffled = np.exp(overlap_bias(21, 8, "shuffled"))
        basis = clamped_bspline(np.linspace(0, 1, 21), 8)[[0, 3, 6, 9, 11, 14, 17, 20]]
        gram = basis @ basis.T
        norm = np.sqrt(np.diag(gram))
        np.testing.assert_allclose(weighted, gram / np.outer(norm, norm), atol=1e-15)
        np.testing.assert_array_equal(support, weighted > 0)
        np.testing.assert_allclose(np.diag(weighted), np.ones(8))
        self.assertEqual(int(support.sum()), 40)
        np.testing.assert_allclose(np.linalg.eigvalsh(weighted), np.linalg.eigvalsh(shuffled))
        self.assertFalse(np.allclose(weighted, shuffled))
