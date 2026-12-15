"""데이터셋 JSON의 train/validation 구간으로 ML을 적합하고 산출물을 검증한다."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .data import ITEM, TS, Prepared, train_slice
from .specs import DatasetSpec, SpecError, canonical_hash


def validation_windows(ds: DatasetSpec, model: dict[str, Any]) -> tuple[int, int, dict[str, Any]]:
    """AutoGluon 내부 검증 창을 dataset.validation의 마지막 부분에만 놓는다."""
    h = ds.horizon
    val = ds.split("validation")
    if val is None:
        return 1, h, {"validation": "미지정: train 마지막 horizon을 내부 검증에 사용"}
    if val[0] != ds.split("train")[1] + ds.offset:
        raise SpecError(ds.dataset_id, ["ML 내부 검증에는 train.end와 validation.start가 연속이어야 함"])
    steps = ds.steps_between(*val)
    count = min(steps // h, int((model.get("train") or {}).get("max_val_windows") or steps // h))
    if count < 1:
        raise SpecError(ds.dataset_id, ["validation 구간에 완전한 예측 창이 없음"])
    unused = steps - count * h
    info: dict[str, Any] = {"validation_steps": steps, "num_val_windows": count, "val_step_size": h,
                            "train_range": [str(v) for v in ds.split("train")],
                            "validation_range": [str(v) for v in val]}
    if unused:
        info["note"] = f"검증 구간 앞쪽 {unused}스텝은 검증 창에 들지 않고 학습에만 쓰임"
    return count, h, info


def training_frame(prepared: Prepared, ds: DatasetSpec, model: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """학습·검증 구간만 반환하고, 유효한 train 이력이 없는 시계열을 제외한다."""
    train = ds.split("train")
    if train is None:
        raise SpecError(ds.dataset_id, ["ML 학습에는 splits.train이 필요"])
    n_windows, _, plan = validation_windows(ds, model)
    frame = train_slice(prepared, ds)
    fit_end = ds.split("validation")[1] if ds.split("validation") else train[1]
    if frame.empty or frame[TS].max() > fit_end:
        raise SpecError(ds.dataset_id, ["학습 입력이 비어 있거나 validation 종료 이후 데이터가 포함됨"])
    kept: list[str] = []
    rejected: dict[str, str] = {}
    for item, group in frame.groupby(ITEM):
        tr = group[(group[TS] >= train[0]) & (group[TS] <= train[1])]
        observed = tr[ds.targets].notna().all(axis=1)
        required = max(ds.quality["min_history_steps"], ds.horizon + 1)
        if int(observed.sum()) < required:
            rejected[item] = f"train 실측 이력 {int(observed.sum())} < 필요 {required}"
            continue
        if ds.split("validation"):
            val = ds.split("validation")
            tail_start = val[1] - (n_windows * ds.horizon - 1) * ds.offset
            tail = group[(group[TS] >= tail_start) & (group[TS] <= val[1])]
            if len(tail) != n_windows * ds.horizon or not tail[ds.targets].notna().all().all():
                rejected[item] = "validation 마지막 검증 창에 실측 누락"
                continue
        kept.append(item)
    if not kept:
        raise SpecError(ds.dataset_id, ["train/validation 조건을 만족하는 시계열 없음"])
    frame = frame[frame[ITEM].isin(kept)].reset_index(drop=True)
    plan.update(fit_end=str(fit_end), trained_items=kept, rejected_items=rejected,
                train_rows=int(frame[(frame[TS] >= train[0]) & (frame[TS] <= train[1])].shape[0]),
                validation_rows=int(frame[frame[TS] > train[1]].shape[0]))
    return frame, plan


def _signature(ds: DatasetSpec) -> str:
    return canonical_hash({"dataset_id": ds.dataset_id, "schema": ds.schema,
                           "forecast": ds.raw["forecast"],
                           "train": ds.raw.get("splits", {}).get("train"),
                           "validation": ds.raw.get("splits", {}).get("validation")})


def fit_model(adapter, prepared: Prepared, ds: DatasetSpec, model: dict[str, Any],
              out_dir: Path, data_hash: str) -> dict[str, Any]:
    frame, plan = training_frame(prepared, ds, model)
    static = prepared.static
    if static is not None:
        static = static.loc[static.index.isin(plan["trained_items"])]
    fit_info = adapter.fit(frame, static, out_dir)
    record = {"dataset_id": ds.dataset_id, "model_id": model["model_id"],
              "model_spec_hash": canonical_hash(model), "training_signature": _signature(ds),
              "data_sha256": data_hash, "plan": plan, "fit": fit_info}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "training_manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), "utf-8")
    return record


def load_trained(adapter, ds: DatasetSpec, model: dict[str, Any], trained_dir: Path,
                 expected_data_hash: str | None = None) -> dict[str, Any]:
    path = trained_dir / "training_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"학습 기록 없음: {path}")
    record = json.loads(path.read_text("utf-8"))
    if (record.get("dataset_id") != ds.dataset_id or record.get("model_id") != model["model_id"]
            or record.get("model_spec_hash") != canonical_hash(model)
            or record.get("training_signature") != _signature(ds)):
        raise SpecError(model["model_id"], ["학습 산출물의 데이터셋/모델 설정이 현재 JSON과 다름"])
    if expected_data_hash is not None and record.get("data_sha256") != expected_data_hash:
        raise SpecError(model["model_id"], ["백테스트 입력 데이터 해시가 학습 산출물과 다름"])
    adapter.load(trained_dir)
    return record
