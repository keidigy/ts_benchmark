"""고정 리비전의 누락 파일만 다운로드하고 기존 파일을 보존하는지 확인한다."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engine.registry import ensure_artifact, verify_artifact
from engine.specs import SpecError
from tools.fetch_missing_models import fetch_missing_artifact


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class ModelAutoFetchTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.revision = "a" * 40
        self.spec = {
            "model_id": "hf_example", "backend": "huggingface",
            "artifact": {
                "source": "huggingface_hub", "repo_id": "example/model",
                "revision": self.revision,
                "local_dir": f"model_store/hf/example__model/{self.revision}",
                "files": [
                    {"path": "config.json", "sha256": digest(b"config")},
                    {"path": "weights/model.safetensors", "sha256": digest(b"weights")},
                ],
            },
        }
        self.root = self.base / self.spec["artifact"]["local_dir"]

    def test_downloads_only_missing_files_at_pinned_revision(self):
        self.root.mkdir(parents=True)
        (self.root / "config.json").write_bytes(b"config")
        calls = []

        def fake_download(**kwargs):
            calls.append(kwargs)
            file = Path(kwargs["local_dir"]) / "weights/model.safetensors"
            file.parent.mkdir(parents=True)
            file.write_bytes(b"weights")

        result = fetch_missing_artifact(self.spec, self.base, fake_download)
        self.assertEqual(len(result), 2)
        self.assertEqual(calls[0]["repo_id"], "example/model")
        self.assertEqual(calls[0]["revision"], self.revision)
        self.assertEqual(calls[0]["allow_patterns"], ["weights/model.safetensors"])
        self.assertEqual((self.root / "config.json").read_bytes(), b"config")
        self.assertEqual(len(verify_artifact(self.spec, self.base)), 2)
        fetch_missing_artifact(self.spec, self.base, fake_download)
        self.assertEqual(len(calls), 1)

    def test_mismatched_existing_file_is_never_replaced(self):
        self.root.mkdir(parents=True)
        (self.root / "config.json").write_bytes(b"tampered")
        with self.assertRaises(SpecError):
            fetch_missing_artifact(self.spec, self.base, lambda **_: self.fail("다운로드하면 안 됨"))
        self.assertEqual((self.root / "config.json").read_bytes(), b"tampered")

    def test_bad_download_is_not_published(self):
        def fake_download(**kwargs):
            stage = Path(kwargs["local_dir"])
            (stage / "config.json").write_bytes(b"config")
            file = stage / "weights/model.safetensors"
            file.parent.mkdir(parents=True)
            file.write_bytes(b"wrong")

        with self.assertRaises(SpecError):
            fetch_missing_artifact(self.spec, self.base, fake_download)
        self.assertFalse((self.root / "config.json").exists())
        self.assertFalse((self.root / "weights/model.safetensors").exists())

    def test_offline_parent_uses_separate_online_process(self):
        def fake_subprocess(args, **kwargs):
            self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "0")
            self.assertEqual(args[1:3], ["-m", "tools.fetch_missing_models"])

            def fake_download(**download_kwargs):
                stage = Path(download_kwargs["local_dir"])
                (stage / "config.json").write_bytes(b"config")
                file = stage / "weights/model.safetensors"
                file.parent.mkdir(parents=True)
                file.write_bytes(b"weights")

            fetch_missing_artifact(self.spec, self.base, fake_download)

        with patch("engine.registry.subprocess.run", side_effect=fake_subprocess) as run:
            self.assertEqual(len(ensure_artifact(self.spec, self.base)), 2)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(len(ensure_artifact(self.spec, self.base)), 2)
            self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
