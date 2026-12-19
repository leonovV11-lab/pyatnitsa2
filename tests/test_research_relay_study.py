import json
import tempfile
import unittest
from pathlib import Path

from research_relay_mix import Bundle
from research_relay_study import decode, digest, manifest, stage, write


class FreezeTest(unittest.TestCase):
    def test_roundtrip_bundle(self):
        plan = Bundle("equal", (5678, 17))
        doc = plan.describe()
        self.assertEqual(decode(doc), plan)
        doc["members"][0]["hours"] = 500
        with self.assertRaises(ValueError):
            decode(doc)

    def test_stages_do_not_share_cutoff(self):
        self.assertEqual(stage("development"), (0, 1, 2))
        self.assertEqual(stage("validation"), (3,))
        self.assertEqual(stage("test"), (4, 5))
        with self.assertRaises(ValueError):
            stage("later")

    def test_input_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = root / "y0.npz"
            f.write_bytes(b"abcd")
            write(root / "y0.json", {"sha": digest(f)})
            self.assertEqual(manifest(root, (0,)), {"y0.npz": digest(f)})
            f.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                manifest(root, (0,))

    def test_output_is_append_only(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "data.json"
            write(f, {"n": 1})
            with self.assertRaises(FileExistsError):
                write(f, {"n": 2})
            self.assertEqual(json.loads(f.read_bytes()), {"n": 1})
