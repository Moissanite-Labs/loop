"""Run a fixed, reviewable fault set in temporary directories. No test edits."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
os.environ.update(CUDA_VISIBLE_DEVICES="", WEIGHTS="0")

from exact_cert.examples import verify_example
from native_cases import ROOT, SOURCE, build, cases, run

PYTHON = {
    "linear": [
        ("type(value) not in (int, Fraction)", "not isinstance(value, (int, Fraction))"),
        ("if not m or not m[0]", "if not m"),
        ("m != _transpose(m)", "False"),
        ("x[k] -= _dot", "x[k] += _dot"),
        ("enumerate(work):", "enumerate(work[:-1]):"),
        ("if pivot <= 0:", "if pivot == 0:"),
        ("if pivot == 0 and not strict:", "if pivot == 0:"),
        ("if j is None:", "if True:"),
        ("x[k] = -(work", "x[k] = (work"),
        ("row[j] /= pivot", "row[j] *= pivot"),
        ("work[i][j] -= pivot", "work[i][j] += pivot"),
        ("if type(strict) is not bool:", "if False:"),
        ("if not result.ok:", "if False:"),
        ("if delta <= 0:", "if delta < 0:"),
        ("return 1 - delta", "return 1 + delta"),
        ("apa = _mul(_transpose(a),", "apa = _mul(a,"),
        ("tuple(-v for v in row)", "tuple(v for v in row)"),
        ("if len(states) < 2:", "if len(states) < 1:"),
        ("states[1:], 1", "states[1:], 0"),
        ("after - remaining * before", "after + remaining * before"),
        ("if excess > 0:", "if excess >= 0:"),
        ("_positive(q, \"Q\", strict=False)", "_positive(q, \"Q\")"),
        ("_positive(r, \"R\")", "_positive(r, \"R\", strict=False)"),
        ("_add(r, _mul(bt_p, b))", "_add(r, _mul(bt_p, b), -1)"),
        ("y[i] -= sum", "y[i] += sum"),
        ("_mul(b, gain), -1", "_mul(b, gain), 1"),
        ("_transpose(c), gain), -1", "_transpose(c), gain), 1"),
        ("0 <= factor < 1", "0 <= factor <= 1"),
        ("after <= factor**2", "after < factor**2"),
        ("factor**2 * before", "factor * before"),
        ("if not any(v):", "if not all(v):"),
        ("_dot(u, v) / _dot(u, u)", "_dot(u, v)"),
        ("self.row_bound**2", "self.row_bound"),
        ("if tolerance < 0:", "if tolerance <= 0:"),
        ("maximum <= tolerance", "maximum < tolerance"),
        ("max(map(sum, errors))", "min(map(sum, errors))"),
    ],
    "cache": [
        ("if row[i] != 0:", "if row[i] < 0:"),
        ("row[j] <= 0", "row[j] < 0"),
        ("if len(tree.d) <= 2", "if len(tree.d) < 2"),
        ("3 - Fraction(2, max(2, levels))", "3 - Fraction(1, max(2, levels))"),
        ("row[j] != d[j][i]", "False"),
        ("a > max(b, c)", "a > 1 + max(b, c)"),
        ("b > max(a, c)", "b > 1 + max(a, c)"),
        ("c > max(a, b)", "c > 1 + max(a, b)"),
        ("if x <= r", "if x <= r + 1"),
        ("rs[-1] <= 0", "rs[-1] < 0"),
        ("any(a < b for", "any(a <= b for"),
        ("1 << k", "1 << (k + 1)"),
        ("if x != y:", "if x == y:"),
        ("range(6, -1, -1)", "range(7)"),
        ("type(capacity) is not int", "not isinstance(capacity, (int, float))"),
        ("x < 0 for x in trace", "x < -1 for x in trace"),
        ("max(resident, key=resident.get)", "min(resident, key=resident.get)"),
        ("loaded - {y} for y in hot", "loaded - {y} for y in loaded"),
        ("any(x >= len(tree.d)", "any(x > len(tree.d)"),
        ("-tree.d[x][y]", "tree.d[x][y]"),
        ("min(hot, key=last.get)", "max(hot, key=last.get)"),
        ("freq.get(key, 0) + 1", "freq.get(key, 0) - 1"),
        ('last if policy == "tree_lru" else freq', 'last if policy == "tree_lfu" else freq'),
        ("Fraction(misses[p], opt)", "Fraction(opt, misses[p])"),
        ("range(1, horizon + 1)", "range(1, horizon)"),
        ("opt != offline_dp(trace, capacity)", "False"),
        ("opt != min(misses.values())", "False"),
        ("if ratio > ratios[policy]", "if ratio >= ratios[policy]"),
        ('misses["ultra"] < misses["lru"]', 'misses["ultra"] <= misses["lru"]'),
        ('misses["lru"] < misses["ultra"]', 'misses["lru"] <= misses["ultra"]'),
    ],
    "integrity": [
        ("feature not in (0, 1)", "False"),
        ("fallback and feature", "False"),
        ("if actual != expected:", "if actual[:1] != expected[:1]:"),
        ("if actual != expected:", "if len(actual) != len(expected):"),
        ("if actual != expected:", "if i > 0 and actual != expected:"),
        ("if pos != len(result.stdout):", "if pos > len(result.stdout):"),
    ],
    "projection": [
        ("if not current or", "if"),
        ("if abs(omega) > 1", "if omega > 1"),
        ("limit < 0", "limit <= 0"),
        ("Fraction(b) - a", "Fraction(b) + a"),
        ("if abs(b) > limit", "if abs(b) >= limit"),
        ("if abs(b) > limit", "if b > limit"),
        ("change = 0", "change = 1"),
        ("Fraction(b) + step", "Fraction(b) - step"),
        ("omega**2 * before", "omega * before"),
    ],
}

NATIVE = [
    ("if (pivot < 0)", "if (pivot < -1)"),
    ("if (strict) return SL_NO;", "if (strict && pivot) return SL_NO;"),
    ("if (m[k][j] != 0)", "if (m[k][j] == 0)"),
    ("delta_den - delta_num", "delta_den + (wide)delta_num"),
    ("ldlt(m, n, 0)", "ldlt(m, n, 1)"),
    ("a[k*n+i], pa", "a[i*n+k], pa"),
    ("if (pd != SL_YES)", "if (pd == SL_INVALID)"),
    ("edge <= 0", "edge < 0"),
    ("edge != d[j*n+i]", "edge != d[i*n+j]"),
    ("edge > d[i*n+k]", "edge >= d[i*n+k]"),
    ("edge > d[k*n+j]", "edge >= d[k*n+j]"),
    ("levels[t] > levels[t-1]", "levels[t] >= levels[t-1]"),
    ("levels[t] <= 0", "levels[t] < 0"),
    ("d[j*n+i] != levels[t]", "d[i*n+j] != levels[t]"),
    ("fabsf(omega) <= 1.0f", "fabsf(omega) < 1.0f"),
    ("fabsf(b) > limit", "fabsf(b) >= limit"),
    ("const float delta = b - a", "const float delta = b + a"),
]

# Keep the defined, wrapped output of each builtin, suppress only its status.
OVERFLOW_CHECKS = [
    "mul_overflow(pivot, m[i][j], &left)",
    "mul_overflow(m[k][i], m[k][j], &right)",
    "sub_overflow(left, right, &numerator)",
    "mul_overflow((wide)a_den * a_den, delta_den - delta_num, &scale)",
    "mul_overflow(a[k*n+i], pa[k][j], &term)",
    "mul_overflow(scale, p[i*n+j], &lhs)",
    "mul_overflow(delta_den, sum, &rhs)",
    "sub_overflow(lhs, rhs, &m[i][j])",
]
for check in OVERFLOW_CHECKS:
    guard = "__builtin_" + check
    NATIVE.append((guard, f"({guard} && 0)"))
for prefix in ("if (", "    "):
    guard = "__builtin_add_overflow(sum, term, &sum)"
    NATIVE.append((prefix + guard, prefix + f"({guard} && 0)"))

# Each invocation sees only one implementation. Imports and discovery must pass.
WORKER = """
import sys, unittest
sys.path[:0] = sys.argv[1:4]
suite = unittest.defaultTestLoader.loadTestsFromName("test_exact_" + sys.argv[4])
result = unittest.TestResult()
result.failfast = True
suite.run(result)
if not result.testsRun or result.skipped or unittest.defaultTestLoader.errors:
    raise RuntimeError(("broken discovery", unittest.defaultTestLoader.errors))
print("pass" if result.wasSuccessful() else "detected")
"""


def python_test(module, source):
    with TemporaryDirectory() as directory:
        if module == "integrity":
            (Path(directory) / "native_cases.py").write_text(source)
        else:
            location = Path(directory) / "exact_cert"
            location.mkdir()
            (location / "__init__.py").touch()
            (location / (module + ".py")).write_text(source)
        output = subprocess.check_output([sys.executable, "-I", "-B", "-c", WORKER,
                                          directory, str(ROOT), str(HERE), module], timeout=60)
        if output not in (b"pass\n", b"detected\n"):
            raise RuntimeError("bad test response")
        return output == b"detected\n"


def native_test(source, corpus):
    with TemporaryDirectory() as directory:
        location = Path(directory) / "check.c"
        binary = location.with_suffix("")
        location.write_text(source)
        build(binary, source=location)
        try:
            run(binary, corpus)
        except AssertionError:
            return True
        return False


def certificates():
    raw = (HERE / "exact_examples.json").read_bytes()
    verify_example(raw)
    original = json.loads(raw)
    for name in original:
        changed = original.copy()
        del changed[name]
        yield "omit " + name, json.dumps(changed, indent=2).encode() + b"\n"
    for path, value in (
        ("gram.ok", 1), ("gram.leak_factor", "0"), ("paging.count", 5459),
        ("paging.monna.uniform_bound", "18/7"), ("paging.monna.repeats", 7),
        ("paging.ratios.ultra", "3/2"), ("paging.ultra_win", [0, 2, 1, 2]),
        ("paging.lru_win_costs.opt", 2), ("projection.outliers", [1]),
        ("riccati.step.contraction.ok", False), ("riccati.step.control_pivots", ["0"]),
        ("stein.delta", "2/4"), ("stein.euclidean.ok", True),
        ("stein.euclidean.witness", [0, 0]), ("stein.weighted.pivots", ["1/4"]),
        ("stein.violation.excess", "0"),
    ):
        changed = deepcopy(original)
        parent = changed
        *fields, key = path.split(".")
        for field in fields:
            parent = parent[field]
        parent[key] = value
        yield path, json.dumps(changed, indent=2).encode() + b"\n"
    yield "duplicate", raw.replace(b'"delta":', b'"delta": "1", "delta":')
    yield "suffix", raw + b"\n"
    yield "empty", b""


def campaign():
    corpus = cases()
    sources = {name: (HERE / "native_cases.py" if name == "integrity"
                      else ROOT / "exact_cert" / (name + ".py")).read_text()
               for name in PYTHON}
    sources["c11"] = SOURCE.read_text()

    def detected(name, src):
        return native_test(src, corpus) if name == "c11" else python_test(name, src)

    if any(python_test(name, sources[name]) for name in PYTHON):
        raise RuntimeError("baseline failed")
    edits = [*NATIVE]
    if run_feature(corpus):
        edits.extend([("_CMP_LE_OQ", "_CMP_LT_OQ"), ("_mm512_mul_ps(gain, delta)",
                                                    "_mm512_add_ps(gain, delta)")])
    seen, jobs, survivors = set(), [], []
    counts = {}
    for name, faults in {**PYTHON, "c11": edits}.items():
        src = sources[name]
        for old, new in faults:
            if src.count(old) != 1:
                raise RuntimeError(f"ambiguous mutation {name}: {old}")
            mutant = src.replace(old, new)
            jobs.append((name, mutant, old, new))
            seen.add(hashlib.sha256(mutant.encode()).digest())
        counts[name] = len(faults)
    if len(seen) != len(jobs):
        raise RuntimeError("duplicate source mutant")

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = pool.map(lambda job: detected(*job[:2]), jobs)
        for (name, _, old, new), killed in zip(jobs, outcomes, strict=True):
            if not killed:
                survivors.append(f"{name} {old} -> {new}")
    for name, raw in certificates():
        digest = hashlib.sha256(raw).digest()
        if digest in seen:
            raise RuntimeError("duplicate evidence mutant")
        seen.add(digest)
        try:
            verify_example(raw)
        except ValueError:
            continue
        survivors.append(name)
    counts["certificate"] = len(seen) - len(jobs)
    print(json.dumps(dict(groups=counts, killed=len(seen)-len(survivors), total=len(seen),
                          survivors=survivors), sort_keys=True))
    if survivors or len(seen) < 80:
        raise SystemExit(1)


def run_feature(corpus):
    with TemporaryDirectory() as directory:
        binary = Path(directory) / "original"
        build(binary)
        return run(binary, corpus)[0]


if __name__ == "__main__":
    campaign()
