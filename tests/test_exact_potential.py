"""Exhaust all local rank patterns for the two-slot potential inequality."""

from itertools import product
import unittest


def _triangle(a, b, c):
    _, middle, largest = sorted((a, b, c))
    return middle == largest


def _patterns(m):
    # Vertices x,y,z,r consist of the newest request, the two extra
    # residents and an outside page. Only y and z may coincide.
    ranks = range(1, m + 1)
    for a, b, c in product(ranks, ranks, range(m + 1)):
        if not _triangle(a, b, c):
            continue
        for d, e, f in product(ranks, repeat=3):
            if _triangle(a, d, e) and _triangle(b, d, f) and _triangle(c, e, f):
                yield ((0, a, b, d), (a, 0, c, e), (b, c, 0, f), (d, e, f, 0))


def _potential(m, distance, x, y, z):
    """Return m times the potential, using integer ranks throughout."""
    b, c = distance[x][z], distance[y][z]
    h = 0 if y == z else (2 if c < b else 1)
    return 2 * (m - b) + m * h


def _moves(distance):
    x, y = 0, 1
    z = 1 if distance[1][2] == 0 else 2
    for page in (x, y, 3) if y == z else (x, y, z, 3):
        online = int(page not in (x, y))
        offline = int(page not in (x, z))
        if online:
            # Stable minimum keeps the newest resident on a distance tie.
            keep = min((x, y), key=distance[page].__getitem__)
        else:
            keep = y if page == x else x
        # Allow both offline choices on a miss, with no next-use assumption.
        choices = (x, z) if offline else (z if page == x else x,)
        for other in choices:
            yield (x, y, z), (page, keep, other), online, offline


class TestPotential(unittest.TestCase):
    def test_all_two_slot_moves(self):
        transitions = 0
        for m, expected in enumerate((20, 72, 176, 350, 612, 980), start=2):
            patterns = 0
            for distance in _patterns(m):
                patterns += 1
                for prior, after, online, offline in _moves(distance):
                    transitions += 1
                    change = _potential(m, distance, *after) - _potential(m, distance, *prior)
                    self.assertLessEqual(m * online + change, (3 * m - 2) * offline,
                                         (m, distance, prior, after))
            self.assertEqual(patterns, expected)
        self.assertEqual(transitions, 12870)


if __name__ == "__main__":
    unittest.main()
