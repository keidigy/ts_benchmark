"""Assemble published dataset JSONs from S3 beside a Vite build."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse


def aws(*args: str) -> None:
    subprocess.run(["aws", *args, "--only-show-errors"], check=True)


def sync(config: Path, dist: Path) -> None:
    settings = json.loads(config.read_text("utf-8"))
    prefix = settings["web_exports_s3_prefix"].rstrip("/") + "/"
    parsed = urlparse(prefix)
    if parsed.scheme != "s3" or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("web_exports_s3_prefix는 S3 URI여야 합니다")
    ids = settings["datasets"]
    if not ids or len(ids) != len(set(ids)) or any(
            not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_]+", name) for name in ids):
        raise ValueError("datasets에 중복 없는 소문자 데이터셋 ID가 필요합니다")
    if not (dist / "index.html").is_file():
        raise FileNotFoundError("먼저 npm run build를 실행하세요")
    with tempfile.TemporaryDirectory(prefix="tsb-site-") as directory:
        staged = Path(directory) / "data"
        staged.mkdir()
        index = []
        for dataset_id in ids:
            remote = prefix + dataset_id + "/"
            pointer_path = Path(directory) / f"{dataset_id}.json"
            aws("s3", "cp", remote + "LATEST.json", str(pointer_path))
            pointer = json.loads(pointer_path.read_text("utf-8"))
            run_id = pointer["run_id"]
            if (pointer["dataset_id"] != dataset_id or not isinstance(run_id, str)
                    or not re.fullmatch(r"[a-z0-9_]+", run_id)):
                raise ValueError(f"잘못된 게시 포인터: {dataset_id}")
            target = staged / dataset_id
            aws("s3", "sync", remote + run_id + "/", str(target))
            summary = json.loads((target / "summary.json").read_text("utf-8"))
            if summary["dataset"]["id"] != dataset_id or summary["runId"] != run_id:
                raise ValueError(f"웹 결과 불일치: {dataset_id}")
            if pointer["index_entry"]["id"] != dataset_id:
                raise ValueError(f"목록 항목 불일치: {dataset_id}")
            index.append(pointer["index_entry"])
        (staged / "index.json").write_text(json.dumps({"datasets": index}, ensure_ascii=False) + "\n")
        legacy = dist / "data"
        if legacy.exists():
            shutil.rmtree(legacy)
        destination = dist / "api/data"
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(staged, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="deploy.json")
    parser.add_argument("--dist", default="dist")
    args = parser.parse_args()
    sync(Path(args.config), Path(args.dist))


if __name__ == "__main__":
    main()
