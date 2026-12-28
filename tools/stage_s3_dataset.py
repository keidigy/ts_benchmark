"""Download a pinned dataset source from S3 before preprocessing or inference."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from engine.specs import DatasetSpec, file_sha256, load_json

ROOT = Path(__file__).resolve().parents[1]
SHA256 = re.compile(r"[0-9a-f]{64}")


def stage_dataset(dataset_path: Path, root: Path = ROOT) -> Path:
    ds = DatasetSpec(load_json(dataset_path), dataset_path)
    source = ds.raw["source"]
    uri = source.get("s3_uri")
    expected = source.get("sha256")
    if not uri or not SHA256.fullmatch(expected or ""):
        raise ValueError("S3 source에는 s3_uri와 고정된 64자리 sha256이 필요합니다")
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/") or parsed.query or parsed.fragment:
        raise ValueError(f"유효하지 않은 S3 URI: {uri}")
    relative = Path(source["path"])
    if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "data":
        raise ValueError("source.path는 data/ 아래의 상대 경로여야 합니다")
    root = root.resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to((root / "data").resolve()):
        raise ValueError("source.path가 data/ 밖을 가리킵니다")
    if target.is_file() and file_sha256(target) == expected:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".s3-download-", dir=target.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        subprocess.run(["aws", "s3", "cp", uri, str(temporary), "--only-show-errors"], check=True)
        actual = file_sha256(temporary)
        if actual != expected:
            raise ValueError(f"S3 파일 SHA-256 불일치: expected={expected}, actual={actual}")
        temporary.replace(target)
        receipt = {"dataset_id": ds.dataset_id, "s3_uri": uri, "sha256": actual,
                   "local_path": relative.as_posix()}
        target.with_suffix(target.suffix + ".source.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return target
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="S3 원본 데이터셋을 해시 검증 후 로컬에 준비")
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    print(stage_dataset(ROOT / args.dataset))


if __name__ == "__main__":
    main()
