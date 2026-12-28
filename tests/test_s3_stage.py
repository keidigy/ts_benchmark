from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.stage_s3_dataset import stage_dataset

ROOT = Path(__file__).resolve().parents[1]


class S3StageTest(unittest.TestCase):
    def test_download_hash_and_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = json.loads((ROOT / "configs/datasets/sample_daily_demand.json").read_text())
            raw["source"].update(path="data/example.csv", s3_uri="s3://example/raw/example.csv",
                                 sha256=hashlib.sha256(b"expected").hexdigest())
            spec = root / "dataset.json"
            spec.write_text(json.dumps(raw))

            def download(args, check):
                Path(args[4]).write_bytes(b"expected")

            with patch("tools.stage_s3_dataset.subprocess.run", side_effect=download) as call:
                path = stage_dataset(spec, root)
                self.assertEqual(path.read_bytes(), b"expected")
                self.assertEqual(stage_dataset(spec, root), path)
                self.assertEqual(call.call_count, 1)

            path.write_bytes(b"old")
            with patch("tools.stage_s3_dataset.subprocess.run", side_effect=lambda args, check: Path(args[4]).write_bytes(b"bad")):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    stage_dataset(spec, root)
            self.assertEqual(path.read_bytes(), b"old")


if __name__ == "__main__":
    unittest.main()
