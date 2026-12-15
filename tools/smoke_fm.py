"""실제 로컬 FM 가중치로 샘플 데이터의 한 시점·한 시계열을 추론한다."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from engine.data import load_and_prepare, slice_at, test_origins
from engine.evaluate import quality_gate
from engine.preprocess import preprocess_dataset
from engine.registry import adapter_class, check_packages, load_registry, verify_artifact
from engine.specs import DatasetSpec, load_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_id")
    ap.add_argument("--dataset", default="configs/datasets/sample_daily_demand.json")
    ap.add_argument("--context-steps", type=int, default=128)
    args = ap.parse_args()
    base = Path(__file__).resolve().parents[1]
    ds = DatasetSpec(load_json(base / args.dataset))
    spec = load_registry(base / "configs/models")[args.model_id]
    if spec["requires_training"]:
        ap.error("FM 전용 점검 도구")
    packages, _ = check_packages(spec)
    artifacts = verify_artifact(spec, base)
    path, _ = preprocess_dataset(ds, base) if "preprocess" in ds.raw else (None, None)
    prepared = load_and_prepare(ds, base, path)
    item = str(prepared.frame.item_id.iloc[0])
    origin = test_origins(ds)[0]
    adapter = adapter_class(spec)(spec, ds, base)
    adapter.load()
    sl = slice_at(prepared, ds, origin, max_context_steps=args.context_steps,
                  require_future_known=bool(adapter.known), eligible_items=[item])
    prediction, errors = quality_gate(adapter.predict(sl, prepared.static), sl, ds)
    if errors:
        raise RuntimeError("; ".join(errors))
    print(json.dumps({"model_id": args.model_id, "item_id": item, "origin": str(origin),
                      "rows": len(prediction), "packages": packages,
                      "artifact_files": len(artifacts), "columns": prediction.columns.tolist()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
