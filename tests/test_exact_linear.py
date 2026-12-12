"""Exact checks against principal minors, closed forms and stored QR columns."""

import unittest
from fractions import Fraction as F
from itertools import product

from exact_cert.linear import (
    LDL, PairBound, QRDefect, Violation, double_gs, first_violation, ldl,
    qr_defect, riccati_pair, riccati_step, stein,
)
from sililoop.riccati import orthonormalize_double_gs

I = ((1, 0), (0, 1))
A = ((F(1, 2), 2), (0, F(1, 2)))
ONE = ((1,),)
HALF = F(1, 2)


class EnergyTests(unittest.TestCase):
    def test_every_ternary_three_by_three(self):
        # All seven nonempty principal minors characterize PSD independently.
        for a, b, c, d, e, f in product((-1, 0, 1), repeat=6):
            m = ((a, b, c), (b, d, e), (c, e, f))
            det = a*d*f + 2*b*c*e - a*e*e - b*b*f - c*c*d
            least = min(a, d, f, a*d - b*b, a*f - c*c, d*f - e*e, det)
            for strict in (True, False):
                result = ldl(m, strict=strict)
                self.assertEqual(result.ok, least > 0 if strict else least >= 0, m)
                if result.ok:
                    self.assertIsNone(result.witness)
                    self.assertEqual(len(result.pivots), 3)
                else:
                    x, y, z = result.witness
                    form = a*x*x + d*y*y + f*z*z + 2*(b*x*y + c*x*z + e*y*z)
                    self.assertTrue(form <= 0 if strict else form < 0, (m, result))

    def test_zero_width(self):
        # A missing column is a shape error, before factorisation or symmetry.
        with self.assertRaisesRegex(ValueError, "nonempty rectangular"):
            ldl([[]])

    def test_zero_pivots(self):
        self.assertEqual(ldl(((1, 1, 0), (1, 1, 0), (0, 0, 7))), LDL(True, (1, 0, 7), None))
        m = ((2, 2, -1), (2, 2, 0), (-1, 0, 2))
        result = ldl(m)
        self.assertFalse(result.ok)
        x, y, z = result.witness
        self.assertEqual(2*(x*x + y*y + z*z + 2*x*y - x*z), -1)

    def test_stable_shear(self):
        self.assertEqual(stein(A, I, HALF), LDL(False, (F(1, 4), F(-31, 4)), (4, 1)))
        event = first_violation([(0, 1), (2, HALF), (2, F(1, 4))], I, HALF)
        self.assertEqual(event, Violation(1, (0, 1), (2, HALF), 1, F(17, 4), F(15, 4)))
        metric = ((1, 0), (0, 32))
        self.assertEqual(stein(A, metric, HALF), LDL(True, (F(1, 4), 0), None))
        tiny = F(1, 10**100)
        self.assertFalse(stein(A, metric, HALF + tiny).ok)
        self.assertFalse(stein(A, ((1, 0), (0, 32 - tiny)), HALF).ok)
        self.assertTrue(stein(A, ((1, 0), (0, 32 + tiny)), HALF).ok)

    def test_first_bad_prefix(self):
        p = ((2, 1), (1, 2))
        states = [(2, 0), (1, -1), (0, 1), (9, 9)]
        self.assertIsNone(first_violation(states[:2], p, F(3, 4)))
        self.assertEqual(first_violation(states, p, F(3, 4)),
                         Violation(2, (1, -1), (0, 1), 2, 2, F(3, 2)))
        self.assertRaises(ValueError, first_violation, [[0]], ONE, HALF)
        self.assertEqual(first_violation([[0], [1]], ONE, 1).step, 1)

    def test_edges_and_validation(self):
        self.assertTrue(stein(((0,),), ONE, 1).ok)
        self.assertFalse(stein(((0,),), ONE, 2).ok)
        self.assertFalse(stein(ONE, ONE, F(1, 10**100)).ok)
        for bad in ((), ((),), ((1, 2),), ((1, 2), (1,)), ((1, 0), (1, 1))):
            self.assertRaises(ValueError, ldl, bad)
        for bad in ({(1,)}, {(1,): 1}, [{1: 0}], [{1}], ["1"], [b"1"], "1"):
            self.assertRaises(TypeError, ldl, bad)
        for bad in (0, 1, None, "False"):
            self.assertRaises(TypeError, ldl, I, strict=bad)
        for bad in (0.5, True, "1/2"):
            self.assertRaises(TypeError, ldl, ((bad,),))
            self.assertRaises(TypeError, stein, A, I, bad)
        for bad in (0, -1):
            self.assertRaises(ValueError, stein, A, I, bad)
            self.assertRaises(ValueError, stein, ONE, ((bad,),), HALF)
            self.assertRaises(ValueError, first_violation, [[1], [1]], ((bad,),), HALF)
        self.assertRaises(ValueError, stein, [[1, 0]], I, HALF)
        self.assertRaises(ValueError, stein, [[1], [0]], I, HALF)
        self.assertRaises(ValueError, first_violation, [[1], [1]], I, HALF)
        self.assertRaises(ValueError, first_violation, [], I, HALF)


class RiccatiTests(unittest.TestCase):
    def test_feedback_stabilizes_shear(self):
        result = riccati_step(A, ((2,), (0,)), I, ONE, I, HALF)
        self.assertEqual(result.control_pivots, (5,))
        self.assertEqual(result.gain, ((F(1, 5), F(4, 5)),))
        self.assertEqual(result.closed_loop, ((F(1, 10), F(2, 5)), (0, HALF)))
        self.assertEqual(result.value, ((F(21, 20), F(1, 5)), (F(1, 5), F(41, 20))))
        self.assertEqual(result.contraction, LDL(True, (F(49, 100), F(17, 196)), None))

    def test_coupled_controls_and_semidefinite_cost(self):
        # B=A gives C=S-I and hence gain=I-S⁻¹, value=Q+gain.
        a = ((1, 1), (0, 1))
        result = riccati_step(a, a, ((1, 0), (0, 0)), I, ((2, 1), (1, 2)), HALF)
        self.assertEqual(result.control_pivots, (3, 4))
        self.assertEqual(result.gain, ((F(5, 12), F(1, 4)), (F(1, 4), F(3, 4))))
        self.assertEqual(result.value, ((F(17, 12), F(1, 4)), (F(1, 4), F(3, 4))))
        self.assertEqual(result.contraction.pivots, (F(59, 72), F(61, 118)))

    def test_pair_contraction(self):
        args = (((2,),), ONE, ONE, ONE)
        p = ((3,),)
        step = riccati_step(*args, p, F(3, 4))
        self.assertEqual(step.value, ((4,),))
        self.assertEqual(step.contraction, LDL(True, (0,), None))
        self.assertEqual(riccati_step(*args, step.value, HALF).value, ((F(21, 5),),))
        self.assertEqual(riccati_pair(*args, p, step.value, F(1, 5)), PairBound(True, 1, F(1, 25)))
        self.assertFalse(riccati_pair(*args, p, step.value, F(1, 6)).ok)
        self.assertTrue(riccati_pair(*args, p, p, 0).ok)
        for factor in (-1, 1):
            self.assertRaises(ValueError, riccati_pair, *args, p, step.value, factor)

    def test_noncontracting_and_invalid(self):
        args = (((2,),), ((0,),), ONE, ONE)
        self.assertFalse(riccati_step(*args, ONE, HALF).contraction.ok)
        self.assertEqual(riccati_pair(*args, ONE, ((3,),), HALF), PairBound(False, 4, 64))
        for i, bad in enumerate(([[1, 0]], I, [[-1]], [[0]], [[0]])):
            inputs = [ONE] * 5
            inputs[i] = bad
            self.assertRaises(ValueError, riccati_step, *inputs, HALF)


class ProjectionTests(unittest.TestCase):
    def test_exact_near_dependence(self):
        tiny = F(1, 10**100)
        cols = [(1, 1, 0), (1 + tiny, 1 - tiny, 0), (3, 8, 1)]
        self.assertEqual(double_gs(cols), ((1, 1, 0), (tiny, -tiny, 0), (0, 0, 1)))
        self.assertRaises(ValueError, double_gs, [(1, 1), (2, 2)])
        self.assertRaises(ValueError, double_gs, [(0, 0)])
        self.assertRaises(ValueError, qr_defect, [(1,), (2,)], 0)

    def test_stored_columns(self):
        cols = orthonormalize_double_gs([(1, 0.5, 0), (1, 0.50001, 1.0e-6)])
        recorded = [[F.from_float(x) for x in col] for col in cols]
        result = qr_defect(recorded, F(1, 10**12))
        self.assertTrue(result.ok)
        self.assertGreater(result.max_entry, 0)
        self.assertFalse(qr_defect(recorded, 0).ok)

    def test_gram_bound(self):
        self.assertEqual(qr_defect(I, 0), QRDefect(True, 0, 0))
        cols = ((1, 0), (F(-1, 1000), 1))
        result = qr_defect(cols, F(1, 1000))
        self.assertEqual(result, QRDefect(True, F(1, 1000), F(1001, 10**6)))
        self.assertEqual(result.leak_factor, F(1002001, 10**12))
        self.assertFalse(qr_defect(cols, F(1, 1001)).ok)
        self.assertRaises(ValueError, qr_defect, I, -1)
