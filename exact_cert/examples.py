"""Recomputable certificates for a fixed set of small rational examples."""

from dataclasses import asdict
from fractions import Fraction as F
from functools import cache
import json

from .cache import Ultrametric, costs, exhaustive, monna_paths, two_slot_factor
from .linear import first_violation, qr_defect, riccati_pair, riccati_step, stein
from .projection import project


@cache
def certificate() -> bytes:
    """Canonical JSON. Fractions are reduced strings, counts and labels are integers."""
    a = ((F(1, 2), 2), (0, F(1, 2)))
    identity = ((1, 0), (0, 1))
    metric = ((1, 0), (0, 32))
    delta = F(1, 2)
    edge = ((0, 1), (2, F(1, 2)))
    b, one = ((2,), (0,)), ((1,),)
    scalar = (((2,),), one, one, one)
    p = ((3,),)
    s = riccati_step(*scalar, p, delta).value
    t = riccati_step(*scalar, s, delta).value
    cols = ((1, 0), (F(-1, 1000), 1))
    gram = qr_defect(cols, F(1, 1000))
    guard = ([0, 1, 1], [2, -3, 3], F(1, 2), 2)
    paths = ((0, 0), (0, 1), (1, 0), (1, 1))
    tree = Ultrametric.from_paths(paths)
    report = exhaustive(tree, 2, 6)
    binary = Ultrametric.from_paths(monna_paths())
    cycle = [1]
    for i in range(1, 7):
        cycle.extend((1 << i, 0, 1 << i))
    data = {
        "stein": {
            "A": a, "delta": delta, "P": metric,
            "euclidean": asdict(stein(a, identity, delta)),
            "weighted": asdict(stein(a, metric, delta)),
            "violation": asdict(first_violation(edge, identity, delta)),
        },
        "riccati": {
            "B": b, "P": identity, "Q": identity, "R": one,
            "step": asdict(riccati_step(a, b, identity, one, identity, delta)),
            "scalar": {"A_B_Q_R": scalar, "iterates": (p, s, t), "factor": F(1, 5),
                       "pair": asdict(riccati_pair(*scalar, p, s, F(1, 5)))},
        },
        "gram": {"columns": cols, "tolerance": F(1, 1000), **asdict(gram),
                 "leak_factor": gram.leak_factor},
        "projection": {"inputs": guard, **asdict(project(*guard))},
        "paging": {
            "paths": paths, "capacity": 2, "horizon": 6, **asdict(report),
            "uniform_bound": two_slot_factor(tree),
            "monna": {"anchor": 0, "cycle": cycle, "repeats": 8,
                      "costs": costs(binary, [0] + cycle * 8, 2),
                      "uniform_bound": two_slot_factor(binary)},
            "ultra_win_costs": costs(tree, report.ultra_win, 2),
            "lru_win_costs": costs(tree, report.lru_win, 2),
        },
    }

    def rational(x):
        if type(x) is not F:
            raise TypeError("unexpected evidence type")
        return str(x)

    return (json.dumps(data, sort_keys=True, indent=2, default=rational) + "\n").encode("ascii")


def verify_example(raw: bytes) -> None:
    """Bind every byte to the fixed experiment, with no parsing of untrusted data."""
    if type(raw) is not bytes or raw != certificate():
        raise ValueError("expected the complete canonical example certificate")
