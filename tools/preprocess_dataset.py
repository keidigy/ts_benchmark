"""데이터셋 전처리만 실행: python -m tools.preprocess_dataset --dataset configs/datasets/epf_de.json"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from engine.preprocess import preprocess_dataset
from engine.specs import DatasetSpec, load_json


def main() -> None:
    parser = argparse.ArgumentParser(description="데이터셋 원본을 정제 Parquet으로 변환")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--base-dir", default=".")
    args = parser.parse_args()
    base = Path(args.base_dir)
    path = base / args.dataset
    ds = DatasetSpec(load_json(path), path)
    if ds.raw["source"].get("s3_uri"):
        from tools.stage_s3_dataset import stage_dataset
        stage_dataset(path, base)
    if "preprocess" not in ds.raw:
        parser.error("dataset JSON에 preprocess 블록이 없습니다")
    output, manifest = preprocess_dataset(ds, base)
    print(json.dumps({"path": str(output), **manifest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
