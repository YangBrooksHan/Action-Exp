import unittest
import numpy as np

from action_exp.basis import clamped_bspline
from action_exp.jet_spline import chart, jet_matrix


class JetSplineTest(unittest.TestCase):
    def test_extraction_and_equalizer(self):
        decoder, extraction, projector = chart()
        d = jet_matrix(np.linspace(0,1,6))
        np.testing.assert_allclose(decoder @ extraction, clamped_bspline(np.linspace(0,1,21),8),atol=1e-13)
        self.assertEqual(np.linalg.matrix_rank(d),12)
        self.assertEqual(np.linalg.matrix_rank(extraction),8)
        np.testing.assert_allclose(d @ extraction,0,atol=1e-12)
        np.testing.assert_allclose(projector,np.eye(20)-np.linalg.pinv(d)@d,atol=1e-12)

    def test_unequal_spans_require_physical_velocity(self):
        pieces = np.array([0.,0.,.008,.010, .010,.014,0.,0.])
        d = jet_matrix([0.,.1,.3], order=1)
        np.testing.assert_allclose(d @ pieces,0,atol=1e-13)
        pieces[5]=.012
        np.testing.assert_allclose(d @ pieces,[0.,.030],atol=1e-13)

    def test_normal_target_and_four_steps(self):
        _,_,p = chart()
        normal = np.eye(20)-p
        rng = np.random.default_rng(736)
        clean = p@rng.normal(size=(20,3))
        eps = rng.normal(size=(20,3))
        for s in (.2,.5,1.):
            x = (1-s)*clean+s*eps
            np.testing.assert_allclose(normal@x/s,normal@(eps-clean),atol=1e-13)
        x=eps.copy()
        for j in range(4):
            s=1-j/4
            x -= (p@np.sin(x) + normal@x/s)/4
            np.testing.assert_allclose(normal@x,(s-.25)*normal@eps,atol=1e-13)

    def test_subdivision_commutes_with_jumps_but_changes_metric(self):
        from action_exp.jet_spline import bisect_span
        breaks = np.array([0., .2, .6, 1.])
        d = jet_matrix(breaks)
        refined = jet_matrix([0., .2, .4, .6, 1.])
        split = bisect_span(3, 1)
        embed = np.insert(np.eye(6), [3, 3, 3], 0., axis=0)
        np.testing.assert_allclose(refined @ split, embed @ d, atol=1e-12)
        p = np.eye(12) - np.linalg.pinv(d) @ d
        new = np.eye(16) - np.linalg.pinv(refined) @ refined
        self.assertGreater(np.linalg.norm(new @ split - split @ p,ord=2), .01)

    def test_nested_orders(self):
        knots = np.linspace(0,1,6)
        projectors = []
        for order, rank in enumerate((16,12,8)):
            d = jet_matrix(knots, order)
            p = np.eye(20)-np.linalg.pinv(d)@d
            self.assertAlmostEqual(np.trace(p),rank)
            for larger in projectors:
                np.testing.assert_allclose(larger@p,p,atol=1e-12)
            projectors.append(p)

    def test_equal_span_position_repair_preserves_velocity_defect(self):
        knots = np.linspace(0,1,6)
        position = jet_matrix(knots,0)
        speed = jet_matrix(knots,1)[1::2]
        p = np.eye(20)-np.linalg.pinv(position) @ position
        np.testing.assert_allclose(speed@p,speed,atol=1e-13)
