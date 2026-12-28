"""Build a self-contained static dashboard from verified combined runs.

Example: python -m tools.build_deployment --dataset epf_be --dataset epf_de
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from tools.dashboard_server import DashboardData
from tools.export_dashboard import ROOT, export


def build(dataset_ids: list[str], output: Path, skip_vite: bool = False) -> Path:
    if not dataset_ids or len(dataset_ids) != len(set(dataset_ids)):
        raise ValueError("중복 없는 데이터셋 ID를 하나 이상 지정하세요")
    data = DashboardData(ROOT)
    with tempfile.TemporaryDirectory(prefix="tsb-deploy-") as directory:
        staging = Path(directory)
        for dataset_id in dataset_ids:
            selected = data.latest(dataset_id)
            if selected is None:
                raise ValueError(f"완료된 최신 결과가 없거나 데이터셋 해시가 다릅니다: {dataset_id}")
            ds, run_dir, manifest = selected
            if len(manifest["models"]) != 38:
                raise ValueError(f"38개 모델 결과가 아닙니다: {dataset_id}")
            export(ds.path, run_dir, staging)
        if not skip_vite:
            subprocess.run(["npm", "run", "build"], cwd=ROOT / "dashboard", check=True)
        if not (output / "index.html").is_file():
            raise FileNotFoundError(f"Vite 빌드가 없습니다: {output / 'index.html'}")
        legacy = output / "data"
        if legacy.exists():
            shutil.rmtree(legacy)
        target = output / "api" / "data"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(staging / "data", target)
        index = json.loads((target / "index.json").read_text("utf-8"))
        if {entry["id"] for entry in index["datasets"]} != set(dataset_ids):
            raise RuntimeError("게시 데이터셋 목록 불일치")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="정적 웹사이트와 최신 검증 결과 JSON 생성")
    parser.add_argument("--dataset", action="append", required=True, help="반복 지정 가능")
    parser.add_argument("--output", default="dashboard/dist")
    parser.add_argument("--skip-vite", action="store_true", help="기존 Vite 빌드 사용")
    args = parser.parse_args()
    print(build(args.dataset, ROOT / args.output, args.skip_vite))


if __name__ == "__main__":
    main()
