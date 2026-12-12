"""Exact step energy, signed spikes, boundary equality and domain checks."""
from fractions import Fraction as F
import unittest

from exact_cert.projection import project, Projection


class GuardTests(unittest.TestCase):
    def test_spikes(self):
        self.assertEqual(project([0, 1, 1], [2, -3, 3], F(1, 2), 2),
                         Projection((3, -3, 3), (1, 2), 1, 6))
        self.assertEqual(project([0, 1], [-2, 0], -1, 2), Projection((0, 1), (), 5, 5))
        self.assertEqual(project([0], [1], 1, 0), Projection((1,), (0,), 0, 1))
        self.assertEqual(project([1], [0], 0, 0), Projection((0,), (), 0, 0))

    def test_inputs(self):
        for a, b, w, limit in [([], [], 1, 1), ([1], [1, 2], 1, 1), ([1], [2], 2, 1),
                               ([1], [2], -2, 1), ([1], [2], 0, -1)]:
            self.assertRaises(ValueError, project, a, b, w, limit)
        for bad in (True, "1", 1.0):
            for args in [([bad], [1], 0, 1), ([1], [bad], 1, 1),
                         ([1], [1], bad, 1), ([1], [1], 1, bad)]:
                self.assertRaises(TypeError, project, *args)
        self.assertRaises(TypeError, project, {1}, [1], 0, 1)
        self.assertRaises(TypeError, project, [1], {1}, 0, 1)
