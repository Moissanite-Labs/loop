"""Tree geometry, offline bounds and online eviction witnesses."""

from fractions import Fraction
from itertools import combinations, product
import unittest
from unittest.mock import patch

from exact_cert.cache import two_slot_factor, Ultrametric, belady, costs, exhaustive, monna_paths, offline_dp, ratios
from sililoop.moe_cache import monna_ball_idx, monna_ultrametric_dist


class TestTree(unittest.TestCase):
    def test_arbitrary_radii(self):
        leaves = [(3,), (2, 0), (2, 1)]
        x, y = Fraction(9, 7), Fraction(2, 3)
        d = Ultrametric.from_paths(leaves, (x, y)).d
        self.assertEqual(d, ((0, x, x), (x, 0, y), (x, y, 0)))
        self.assertEqual(Ultrametric(d).d, d)
        self.assertEqual(Ultrametric.from_paths(leaves, (x, x)).d[1][2], x)
        self.assertEqual(Ultrametric.from_paths([(0,)]).d, ((0,),))
        self.assertIsInstance(Ultrametric([[0]]).d[0][0], Fraction)

    def test_matrix_domain(self):
        for d in (
            [], [[1]], [[]], [[0, 1], [1]], [[0, 0], [0, 0]], [[0, -1], [-1, 0]],
            [[0, 1], [2, 0]], [[0, 1], [1, -1]], [[0.0]], [[False]], [b"\0"],
            {(0,)}, [{0}], {0: (0,)}, [{0: 1}], [None],
        ):
            with self.subTest(d=d), self.assertRaises(ValueError):
                Ultrametric(d)

    def test_strong_triangle(self):
        # One rational unit above a tie, well below binary64 resolution.
        for i, j in combinations(range(3), 2):
            d = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
            with self.subTest(i=i, j=j):
                tree = Ultrametric(d)
                d[i][j] = d[j][i] = 1 + Fraction(1, 1 << 256)
                self.assertEqual(tree.d[i][j], 1)
                with self.assertRaisesRegex(ValueError, "triangle"):
                    Ultrametric(d)

    def test_invalid_paths(self):
        for paths in (
            [], [()], [(1,), (1,)], [(2,), (2, 1)], [(1, 0), (1,)],
            [(True,)], [(1.0,)], [b"\0"], {(0,), (1,)}, [{0, 1}], [{0: 1}],
        ):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                Ultrametric.from_paths(paths)
        for radii in ([], [1], [1, 1, 1], [1, 0], [1, -1], [1, 2], [1, 1.0], {1, 2}, b"21"):
            with self.subTest(radii=radii), self.assertRaises(ValueError):
                Ultrametric.from_paths([(1, 0), (0, 1)], radii)
        with self.assertRaises(ValueError):
            monna_paths(balls=1)

    def test_monna_order(self):
        paths = monna_paths()
        groups = monna_paths(balls=True)
        self.assertEqual(len(paths), 128)
        self.assertEqual(len(groups), 128)
        d = Ultrametric.from_paths(paths).d
        for i, j in product(range(128), repeat=2):
            self.assertEqual(d[i][j], Fraction(monna_ultrametric_dist(i, j)))
            self.assertEqual(groups[i][:4] == groups[j][:4], monna_ball_idx(i) == monna_ball_idx(j))
        self.assertEqual(d[0][64], 1)
        self.assertEqual(monna_ball_idx(0), monna_ball_idx(64))
        self.assertEqual(d[0][1], Fraction(1, 64))
        self.assertNotEqual(monna_ball_idx(0), monna_ball_idx(1))


class TestPaging(unittest.TestCase):
    def setUp(self):
        self.tree = Ultrametric.from_paths(product(range(2), repeat=2))

    def test_trace_domain(self):
        for seq in ([-1], [False], [2.0], {0}, {0: 2}, "", b"\0", bytearray([0]), None):
            for algorithm in (belady, offline_dp):
                with self.subTest(seq=seq, algorithm=algorithm), self.assertRaises(ValueError):
                    algorithm(seq, 2)
        for k in (False, 0, -1, 1.0):
            with self.subTest(k=k), self.assertRaises(ValueError):
                costs(self.tree, (), k)
            with self.subTest(k=k), self.assertRaises(ValueError):
                exhaustive(self.tree, 2, k)
        with self.assertRaises(ValueError):
            costs(self.tree, [4], 2)
        with self.assertRaises(ValueError):
            costs(self.tree.d, (), 1)
        with self.assertRaises(ValueError):
            exhaustive(self.tree.d, 1, 1)

    def test_compulsory_misses(self):
        for seq, k, expected in (((), 2, 0), ((1, 1, 2, 1, 2), 1, 4), ((0, 2, 3, 0), 4, 3)):
            self.assertEqual(set(costs(self.tree, iter(seq), k).values()), {expected})
            self.assertEqual(offline_dp(seq, k), expected)
        # With one slot mandatory loading has to displace 0 even if 1 appears only once.
        for algorithm in (belady, offline_dp):
            self.assertEqual(algorithm((0, 1, 0), 1), 3)
            self.assertEqual(algorithm((0, 1, 2, 0, 1, 2), 2), 4)

    def test_ratios(self):
        with self.assertRaises(ValueError):
            ratios(self.tree, (), 1)
        result = ratios(self.tree, iter((0, 2, 1, 0)), 2)
        self.assertEqual(result, dict(lru=Fraction(4, 3), lfu=Fraction(4, 3), tree_lru=1, tree_lfu=1, ultra=1))
        self.assertTrue(all(type(x) is Fraction for x in result.values()))

    def test_finite_envelope(self):
        report = exhaustive(self.tree, 2, 6)
        self.assertEqual(report.count, 5460)
        self.assertEqual(report.ratios, {
            "lru": Fraction(3, 2), "lfu": Fraction(5, 3), "tree_lru": Fraction(5, 3),
            "tree_lfu": Fraction(5, 3), "ultra": Fraction(5, 3),
        })
        self.assertEqual(report.worst, {
            "lru": (0, 1, 2, 0, 1, 2), "lfu": (0, 0, 1, 2, 1, 2),
            "tree_lru": (0, 1, 2, 0, 2), "tree_lfu": (0, 1, 2, 0, 2), "ultra": (0, 1, 2, 0, 2),
        })
        self.assertEqual(report.ultra_win, (0, 2, 1, 0))
        self.assertEqual(report.lru_win, (0, 2, 1, 2))
        self.assertEqual(costs(self.tree, report.ultra_win, 2),
                         dict(lru=4, lfu=4, tree_lru=3, tree_lfu=3, ultra=3, opt=3))
        self.assertEqual(costs(self.tree, report.lru_win, 2),
                         dict(lru=3, lfu=3, tree_lru=4, tree_lfu=4, ultra=4, opt=3))
        shorter = exhaustive(self.tree, 2, 3)
        self.assertIsNone(shorter.ultra_win)
        self.assertIsNone(shorter.lru_win)

    def test_check_disagreement(self):
        with patch("exact_cert.cache.offline_dp", return_value=2), self.assertRaises(ArithmeticError):
            exhaustive(self.tree, 2, 1)
        with patch("exact_cert.cache.costs", return_value={"opt": 1, "lru": 0}), self.assertRaises(ArithmeticError):
            exhaustive(self.tree, 2, 1)

    def test_three_branches(self):
        tree = Ultrametric.from_paths([(0, 0), (0, 1), (1, 0), (2, 0)])
        # The arrival is equidistant from every resident. The 00 leaf is
        # oldest but belongs to a ball just touched by its 01 sibling.
        self.assertEqual(costs(tree, [0, 2, 1, 3, 0], 3),
                         dict(lru=5, lfu=5, tree_lru=4, tree_lfu=4, ultra=5, opt=4))

    def test_uniform_factor(self):
        for n in (1, 2, 3, 5):
            flat = Ultrametric.from_paths([(i,) for i in range(n)])
            self.assertEqual(two_slot_factor(flat), 1 if n <= 2 else 2)
        self.assertEqual(two_slot_factor(self.tree), 2)
        self.assertRaises(ValueError, two_slot_factor, self.tree.d)

    def test_increasing_radii(self):
        # x=0 is the anchor. Each successive leaf diverges one level earlier.
        for m in (3, 4, 7, 17):
            if m == 7:
                tree = Ultrametric.from_paths(monna_paths())
                leaves = [1 << i for i in range(m)]
            else:
                paths = [(0,) * m] + [(0,) * (m - i - 1) + (1,) + (0,) * i for i in range(m)]
                tree = Ultrametric.from_paths(paths)
                leaves = list(range(1, m + 1))
            self.assertEqual([tree.d[0][y] for y in leaves], [Fraction(1, 1 << i) for i in reversed(range(m))])
            self.assertEqual(two_slot_factor(tree), Fraction(3 * m - 2, m))
            cycle = [leaves[0]]
            for y in leaves[1:]:
                cycle.extend((y, 0, y))
            for repetitions in (1, 8):
                trace = [0] + cycle * repetitions
                misses = costs(tree, trace, 2)
                opt = 1 + repetitions * m
                bound = 1 + repetitions * (3 * m - 2)
                self.assertEqual(misses["opt"], opt)
                self.assertEqual(offline_dp(trace, 2), opt)
                self.assertEqual(misses["ultra"], bound)
                self.assertEqual(misses["tree_lru"], bound)
                self.assertEqual(misses["lru"], 1 + repetitions * (2 * m - 1))

    def test_sibling_frequency(self):
        # The coarse ball ties. The singleton frequencies contradict recency.
        misses = costs(self.tree, [0, 0, 1, 2, 0], 2)
        self.assertEqual(misses["tree_lfu"], 3)
        self.assertEqual(misses["tree_lru"], 4)

    def test_stale_frequency(self):
        for m in (1, 7, 64):
            trace = (0,) * (2 * m + 1) + (2, 3) * m
            self.assertEqual(costs(self.tree, trace, 2),
                             dict(lru=3, lfu=2 * m + 1, tree_lru=3, tree_lfu=2 * m + 1, ultra=3, opt=3))
            self.assertEqual(offline_dp(trace, 2), 3)


if __name__ == "__main__":
    unittest.main()
