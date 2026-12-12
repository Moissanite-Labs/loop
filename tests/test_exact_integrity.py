"""The parity check must reject damaged responses even when the process succeeds."""
from struct import pack
import subprocess
import unittest
from unittest.mock import patch

from exact_cert.examples import certificate, verify_example
from native_cases import run


class IntegrityTests(unittest.TestCase):
    def test_responses(self):
        corpus = [("stein", b"x", pack("=i", 1)), ("tree", b"y", pack("=i", 0))]
        valid = pack("=iii", 0, 1, 0)
        with patch("native_cases.subprocess.run") as child:
            child.return_value.stdout = valid
            self.assertEqual(run("check", corpus), (0, {"stein": 1, "tree": 1}))
            for raw in (valid[:-1], valid + b"0", pack("=iii", 2, 1, 0),
                        pack("=iii", 0, 257, 0), pack("=iii", 0, -1, 0), pack("=iii", 0, 1, 1)):
                child.return_value.stdout = raw
                self.assertRaises(AssertionError, run, "check", corpus)
            child.return_value.stdout = pack("=iii", 1, 1, 0)
            self.assertRaises(AssertionError, run, "check", corpus, fallback=True)
            child.side_effect = subprocess.CalledProcessError(2, "check")
            self.assertRaises(subprocess.CalledProcessError, run, "check", corpus)

    def test_evidence(self):
        raw = certificate()
        verify_example(raw)
        for bad in (b"", raw[:-1], raw + b"\n", raw.replace(b"true", b"1"),
                    raw.replace(b"19/7", b"18/7"), bytearray(raw), raw.decode()):
            self.assertRaises(ValueError, verify_example, bad)
