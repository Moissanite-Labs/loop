"""Recompute the example and compare three independent native builds to the oracle."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
os.environ.update(CUDA_VISIBLE_DEVICES="", WEIGHTS="0")

from exact_cert.examples import certificate, verify_example
from native_cases import build, cases, run


def verify():
    suite = unittest.defaultTestLoader.discover(str(HERE), pattern="test_exact_*.py")
    result = unittest.TestResult()
    suite.run(result)
    for test, details in result.failures + result.errors + result.skipped:
        print(test, details, file=sys.stderr)
    if not result.wasSuccessful() or result.skipped or not result.testsRun:
        raise SystemExit("incomplete or failed test suite")
    verify_example((HERE / "exact_examples.json").read_bytes())
    corpus = cases()
    summary = {"unit_tests": result.testsRun,
               "sha256": hashlib.sha256(certificate()).hexdigest()}
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / "check"
        for name, flags in (
            ("optimized", ["-O3"]),
            ("portable", ["-O3", "-DSL_DISABLE_AVX512"]),
            ("sanitized", ["-O1", "-g", "-fsanitize=address,undefined",
                           "-fno-sanitize-recover=all", "-fno-omit-frame-pointer", "-no-pie"]),
        ):
            build(binary, flags=flags)
            feature, counts = run(binary, corpus, fallback=name == "portable")
            summary[name] = {"avx512f": feature, "passed": counts}
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    if sys.argv[1:] == ["--emit"]:
        sys.stdout.buffer.write(certificate())
    elif sys.argv[1:] == ["--bench"]:
        with TemporaryDirectory() as tmp:
            binary = Path(tmp) / "benchmark"
            build(binary, driver="bench_exact.c")
            subprocess.run([binary], check=True)
    elif not sys.argv[1:]:
        verify()
    else:
        raise SystemExit("expected no arguments, --emit or --bench")
