import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_calibrated_study import check, encode, seal
from research_forecast_parallel import concurrency
from research_relay_study import digest, write


class SealTest(unittest.TestCase):
    def test_binary_and_utf8_format(self):
        self.assertEqual(
            encode({"z": "ц", "a": 1}), b'{"a":1,"z":"' + "ц".encode() + b'"}\n'
        )
        with self.assertRaises(ValueError):
            encode({"value": float("nan")})

    def test_existing_run_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            note = path / "some.txt"
            note.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                seal(path, path, 1)
            self.assertEqual(note.read_text(encoding="utf-8"), "keep")

    def test_tape_and_result_integrity(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("research_calibrated_study.protocol", return_value={"test": 1}),
        ):
            p = Path(d)
            f = p / "predictions.jsonl.gz"
            f.write_bytes(gzip.compress(b"{}"))
            timing = p / "timing.json"
            trace = [
                {
                    "begin_ns": 1,
                    "finish_ns": 10,
                    "pid": 1,
                    "observed": 1,
                    "rows": 1,
                    "stamp": 0,
                    "cpu_ns": 5,
                }
            ]
            write(timing, {"batches": trace})
            write(
                p / "frozen.json",
                {
                    "spec": {"test": 1},
                    "predictions": digest(f),
                    "timing": digest(timing),
                    "parallel": concurrency(trace),
                },
            )
            self.assertEqual(check(p, p)["predictions"], digest(f))
            f.write_bytes(b"x")
            with self.assertRaises(ValueError):
                check(p, p)
