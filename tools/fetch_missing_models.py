"""실행 전 누락된 Hugging Face 파일만 고정 커밋에서 받아 검증한다.

실제 모델 로드는 기존 오프라인 프로세스에서 수행한다. 이 모듈은 별도 온라인
프로세스로 실행해야 하므로 huggingface_hub는 다운로드 직전에만 import한다.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import sys
import tempfile
from pathlib import Path
from typing import Callable

from engine.registry import load_registry, verify_artifact
from engine.specs import SpecError, file_sha256


def _relative_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or not path.parts or any(part in {".", ".."} for part in path.parts):
        raise ValueError(f"허용되지 않는 모델 파일 경로: {value}")
    return path


def fetch_missing_artifact(spec: dict, base_dir: Path, downloader: Callable | None = None) -> list[dict[str, str]]:
    """정상 파일은 유지하고 누락 파일만 임시 폴더에 받아 해시 확인 후 옮긴다."""
    art = spec.get("artifact")
    if spec.get("backend") != "huggingface" or not art:
        return []
    relative_dir = _relative_path(art["local_dir"])
    if relative_dir.parts[:2] != ("model_store", "hf"):
        raise ValueError("Hugging Face 가중치는 model_store/hf 아래에 있어야 합니다")
    base = Path(base_dir).resolve()
    root = base / relative_dir
    files = art["files"]
    paths = [_relative_path(record["path"]) for record in files]
    if len(paths) != len(set(paths)):
        raise ValueError("artifact.files에 중복 파일 경로가 있습니다")
    storage = (base / "model_store" / "hf").resolve()
    if not root.parent.resolve().is_relative_to(storage):
        raise ValueError("모델 저장 경로가 model_store/hf 밖을 가리킵니다")
    if not root.resolve().is_relative_to(storage):
        raise ValueError("모델 디렉터리가 model_store/hf 밖을 가리킵니다")
    root.parent.mkdir(parents=True, exist_ok=True)

    lock_path = root.parent / f".{root.name}.fetch.lock"
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        missing = []
        for record, relative_file in zip(files, paths):
            path = root / relative_file
            if path.is_file():
                actual = file_sha256(path)
                if actual != record["sha256"]:
                    raise SpecError(spec["model_id"], [f"기존 파일 해시 불일치: {record['path']}"])
            else:
                missing.append((record, relative_file))
        if not missing:
            return verify_artifact(spec, base)

        if downloader is None:
            from huggingface_hub import snapshot_download
            downloader = snapshot_download
        print(f"{spec['model_id']}: 누락 파일 {len(missing)}개 다운로드 ({art['repo_id']}@{art['revision'][:12]})", file=sys.stderr, flush=True)
        with tempfile.TemporaryDirectory(prefix=f".{root.name}.fetch-", dir=root.parent) as temporary:
            stage = Path(temporary)
            downloader(repo_id=art["repo_id"], revision=art["revision"], local_dir=stage,
                       allow_patterns=[record["path"] for record, _ in missing])
            for record, relative_file in missing:
                downloaded = stage / relative_file
                if not downloaded.is_file():
                    raise FileNotFoundError(f"{spec['model_id']}: Hub에 파일 없음: {record['path']}")
                actual = file_sha256(downloaded)
                if actual != record["sha256"]:
                    raise SpecError(spec["model_id"], [f"다운로드 파일 해시 불일치: {record['path']}"])
            for _, relative_file in missing:
                destination = root / relative_file
                if not destination.parent.resolve().is_relative_to(root.resolve()):
                    raise ValueError("모델 파일 경로가 모델 디렉터리 밖을 가리킵니다")
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage / relative_file, destination)
        return verify_artifact(spec, base)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--model-registry-dir", default="configs/models")
    args = parser.parse_args()
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise RuntimeError("다운로드 프로세스에는 HF_HUB_OFFLINE=0이 필요합니다")
    base = Path(args.base_dir).resolve()
    registry = load_registry(base / args.model_registry_dir)
    if args.model_id not in registry:
        raise KeyError(f"등록되지 않은 모델: {args.model_id}")
    checked = fetch_missing_artifact(registry[args.model_id], base)
    print(f"{args.model_id}: 가중치 파일 {len(checked)}개 검증 완료", flush=True)


if __name__ == "__main__":
    main()
