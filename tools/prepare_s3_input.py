"""Upload one local dataset source and a hash-pinned dataset JSON to S3."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

from engine.specs import DatasetSpec, file_sha256, load_json
from tools.fargate_job import s3_uri


def prepare(dataset: Path, source: Path | None, source_s3_uri: str,
            dataset_spec_s3_uri: str, source_sha256: str | None = None) -> dict[str, str]:
    source_s3_uri = s3_uri(source_s3_uri)
    dataset_spec_s3_uri = s3_uri(dataset_spec_s3_uri)
    if (source is None) == (source_sha256 is None):
        raise ValueError("--source 또는 --source-sha256 중 하나만 지정하세요")
    if source is not None:
        if not source.is_file():
            raise FileNotFoundError(source)
        source_sha256 = file_sha256(source)
    elif not re.fullmatch(r"[0-9a-f]{64}", source_sha256 or ""):
        raise ValueError("--source-sha256은 64자리 소문자 SHA-256이어야 합니다")
    spec = load_json(dataset)
    spec["source"]["s3_uri"] = source_s3_uri
    spec["source"]["sha256"] = source_sha256
    ds = DatasetSpec(spec, dataset)
    if not re.fullmatch(r"[a-z0-9_]+", ds.dataset_id):
        raise ValueError("dataset_id는 영문 소문자·숫자·밑줄만 허용합니다")
    relative = Path(spec["source"]["path"])
    if relative.is_absolute() or not relative.parts or ".." in relative.parts or relative.parts[0] != "data":
        raise ValueError("source.path는 data/ 아래의 상대 경로여야 합니다")
    source_suffix = (source.suffix if source is not None else Path(source_s3_uri).suffix).lower()
    if relative.suffix.lower() != source_suffix:
        raise ValueError("source.path의 확장자가 실제 원본 파일과 다릅니다")
    with tempfile.TemporaryDirectory(prefix="tsb-input-") as directory:
        staged = Path(directory) / "dataset.json"
        staged.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", "utf-8")
        # Publish the spec last, after the referenced object has uploaded.
        if source is not None:
            subprocess.run(["aws", "s3", "cp", str(source), source_s3_uri,
                            "--only-show-errors"], check=True)
        subprocess.run(["aws", "s3", "cp", str(staged), dataset_spec_s3_uri,
                        "--only-show-errors"], check=True)
    return {"dataset_id": ds.dataset_id, "source_s3_uri": source_s3_uri,
            "source_sha256": spec["source"]["sha256"],
            "dataset_spec_s3_uri": dataset_spec_s3_uri}


def main() -> None:
    parser = argparse.ArgumentParser(description="원본 파일과 해시가 고정된 데이터셋 JSON을 S3에 준비")
    parser.add_argument("--dataset", type=Path, required=True)
    local = parser.add_mutually_exclusive_group(required=True)
    local.add_argument("--source", type=Path, help="로컬 원본 파일을 업로드하고 해시 계산")
    local.add_argument("--source-sha256", help="이미 S3에 있는 원본의 SHA-256")
    parser.add_argument("--source-s3-uri", required=True)
    parser.add_argument("--dataset-spec-s3-uri", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset, args.source, args.source_s3_uri,
                             args.dataset_spec_s3_uri, args.source_sha256),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
