from __future__ import annotations

import json
import hashlib
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from tools.fargate_job import s3_uri
from tools.package_compute import package as package_compute
from tools.package_web import package
from tools.prepare_s3_input import prepare
from web.site_sync import sync


class DeploymentSplitTest(unittest.TestCase):
    def test_web_archive_excludes_data_and_models(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = package(Path(directory) / "web.zip")
            with ZipFile(archive) as file:
                names = set(file.namelist())
            self.assertIn("ts_benchmark_web/package-lock.json", names)
            self.assertIn("ts_benchmark_web/site_sync.py", names)
            self.assertFalse(any("/public/data/" in name or "/model_store/" in name for name in names))

    def test_compute_archive_excludes_weights_and_results(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = package_compute(Path(directory) / "compute.tar.gz")
            with tarfile.open(archive, "r:gz") as file:
                names = set(file.getnames())
            self.assertIn("ts_benchmark_compute/Dockerfile", names)
            self.assertIn("ts_benchmark_compute/tools/fargate_job.py", names)
            self.assertIn("ts_benchmark_compute/deploy/submit_fargate.py", names)
            self.assertIn("ts_benchmark_compute/configs/deployment/storage.sample.json", names)
            self.assertFalse(any("/model_store/" in name or "/runs/" in name
                                 or "/data/" in name for name in names))

    def test_s3_uri_validation(self):
        self.assertEqual(s3_uri("s3://bucket/prefix", True), "s3://bucket/prefix/")
        for uri in ("https://bucket/file", "s3://", "s3://bucket/key?version=1"):
            with self.assertRaises(ValueError):
                s3_uri(uri)

    def test_prepare_input_uploads_data_before_hash_pinned_spec(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "prices.parquet"
            source.write_bytes(b"example parquet payload")
            dataset = Path(__file__).resolve().parents[1] / "configs/datasets/epf_be.json"
            uploaded = []

            def capture(command, check):
                if command[2] == "cp" and command[3].endswith("dataset.json"):
                    uploaded.append((command[4], json.loads(Path(command[3]).read_text())))
                else:
                    uploaded.append((command[4], None))

            with patch("tools.prepare_s3_input.subprocess.run", side_effect=capture):
                receipt = prepare(dataset, source, "s3://bucket/raw/prices.parquet",
                                  "s3://bucket/configs/dataset.json")
            self.assertEqual([item[0] for item in uploaded],
                             ["s3://bucket/raw/prices.parquet", "s3://bucket/configs/dataset.json"])
            expected = hashlib.sha256(source.read_bytes()).hexdigest()
            self.assertEqual(uploaded[1][1]["source"]["sha256"], expected)
            self.assertEqual(uploaded[1][1]["source"]["s3_uri"], receipt["source_s3_uri"])

    def test_prepare_existing_s3_input_only_uploads_spec(self):
        dataset = Path(__file__).resolve().parents[1] / "configs/datasets/epf_be.json"
        expected = "a" * 64
        with patch("tools.prepare_s3_input.subprocess.run") as upload:
            receipt = prepare(dataset, None, "s3://bucket/raw/prices.parquet",
                              "s3://bucket/configs/dataset.json", expected)
        self.assertEqual(upload.call_count, 1)
        self.assertEqual(upload.call_args.args[0][4], "s3://bucket/configs/dataset.json")
        self.assertEqual(receipt["source_sha256"], expected)

    def test_site_sync_checks_run_before_publishing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dist = root / "dist"
            dist.mkdir()
            (dist / "index.html").write_text("ok")
            config = root / "config.json"
            config.write_text(json.dumps({"web_exports_s3_prefix": "s3://bucket/web",
                                          "datasets": ["example"]}))

            def aws(command, check):
                target = Path(command[4])
                if command[2] == "cp":
                    target.write_text(json.dumps({"dataset_id": "example", "run_id": "example_1",
                                                  "index_entry": {"id": "example"}}))
                else:
                    target.mkdir()
                    (target / "summary.json").write_text(json.dumps(
                        {"dataset": {"id": "example"}, "runId": "example_1"}))

            with patch("web.site_sync.subprocess.run", side_effect=aws):
                sync(config, dist)
            index = json.loads((dist / "api/data/index.json").read_text())
            self.assertEqual(index["datasets"][0]["id"], "example")


if __name__ == "__main__":
    unittest.main()
