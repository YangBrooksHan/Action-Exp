import unittest

import numpy as np

from action_exp.rotation_jets import exp_so3, jet, log_regular, ordered_error, rotation6d_columns


class RotationJetTest(unittest.TestCase):
    def test_product_jet_and_orthogonality(self):
        e, f = np.eye(3)[:2]
        eye = np.eye(3)
        a = jet(eye, e, e*0)
        b = jet(eye, f, f*0)
        c = jet(eye, e+f, np.cross(e, f))
        for n in range(3):
            np.testing.assert_allclose(sum(a[i] @ b[n-i] for i in range(n+1)), c[n])
            np.testing.assert_allclose(sum(c[i].T @ c[n-i] for i in range(n+1)), eye if n == 0 else eye*0)

    def test_frame_change_subdivision_and_decoder(self):
        pose, world, tool = exp_so3(np.eye(3)*0.57)
        v, a = np.eye(3)[:2]
        j = jet(pose, v, a)
        np.testing.assert_allclose(world @ j @ tool, jet(world @ pose @ tool, tool.T @ v, tool.T @ a), atol=1e-14)
        scale = 0.37
        np.testing.assert_allclose(j*np.array([1, scale, scale**2])[:, None, None], jet(pose, scale*v, scale**2*a))
        np.testing.assert_allclose(rotation6d_columns(np.r_[pose[:, 0], pose[:, 1]]), pose, atol=1e-14)
        with self.assertRaises(ValueError):
            rotation6d_columns(np.zeros(6))
        with self.assertRaises(ValueError):
            log_regular(exp_so3(np.pi*v))

    def test_addition_only_exact_on_commuting_example(self):
        u, v = 0.5 * np.eye(3)[:2]
        start = np.eye(3)
        middle = exp_so3(u)
        end = middle @ exp_so3(v)
        gap, bracket = ordered_error(start, middle, end)
        self.assertGreater(gap, 0.1)
        self.assertAlmostEqual(bracket, 0.25)
        g, h = exp_so3(np.eye(3)[1:]*0.7)
        np.testing.assert_allclose(ordered_error(g@start@h, g@middle@h, g@end@h), (gap, bracket))
        self.assertLess(ordered_error(start, middle, middle @ middle)[0], 1e-14)

    def test_join_repair_commutes_with_frame_and_is_idempotent(self):
        from action_exp.rotation_jets import shared_endpoint

        x, y, z = np.eye(3)
        left = (exp_so3(.43*x), x, y)
        right = (exp_so3(-.71*y), z, -x)
        g, h = exp_so3(.58*z), exp_so3(.93*x)

        def transform(j):
            r, w, a = j
            return g@r@h, h.T@w, h.T@a

        mean = shared_endpoint(left, right)
        pairs = [(mean, shared_endpoint(right, left)), (mean, shared_endpoint(mean, mean)),
                 (transform(mean), shared_endpoint(transform(left), transform(right)))]
        for expected, actual in pairs:
            for p, q in zip(expected, actual):
                np.testing.assert_allclose(p, q, atol=2e-14)

    def test_independent_frame_choices_for_qkv(self):
        from action_exp.rotation_jets import transported_attention

        rng = np.random.default_rng(124)
        r, h = exp_so3(rng.normal(size=(2, 5, 3)))
        g = exp_so3(rng.normal(size=3))
        qkv = rng.normal(size=(3, 5, 3))
        mask = np.tri(5, dtype=bool)
        w, v = transported_attention(r, *qkv, mask)
        qkv_new = (h.transpose(0, 2, 1) @ qkv[..., None])[..., 0]
        ww, vv = transported_attention(g @ r @ h, *qkv_new, mask)
        np.testing.assert_allclose(ww, w, atol=2e-14)
        np.testing.assert_allclose(vv, (h.transpose(0, 2, 1) @ v[..., None])[..., 0], atol=2e-14)
        self.assertTrue((w[~mask] == 0).all())
        with self.assertRaises(ValueError):
            transported_attention(r, *qkv, ~np.ones_like(mask))
