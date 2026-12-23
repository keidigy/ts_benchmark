"""Recompute all EPF models with seven quantiles, then publish each completed region.

The active dataset JSON is changed only after a complete 38-model result has
passed validation. This keeps the previous dashboard result available while a
long training run is in progress. Re-running this command skips completed
regions whose dataset hash and seven forecast columns already match.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from engine.specs import canonical_hash, load_json


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("epf_be", "epf_de", "epf_fr", "epf_np", "epf_pjm")
QUANTILES = (0.05, 0.1, 0.33, 0.5, 0.66, 0.9, 0.95)
COLUMNS = {"p5", "p10", "p33", "p50", "p66", "p90", "p95"}
STATUS = ROOT / "runs/quantile_refresh/status.json"


def record(dataset_id: str, stage: str, **details) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    status = load_json(STATUS) if STATUS.exists() else {}
    status[dataset_id] = {"stage": stage, "updated_at": datetime.now(timezone.utc).isoformat(), **details}
    temp = STATUS.with_suffix(".tmp")
    temp.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", "utf-8")
    temp.replace(STATUS)
    print(f"{dataset_id}: {stage}", flush=True)


def planned_dataset(dataset_id: str) -> tuple[dict, Path]:
    active = ROOT / "configs/datasets" / f"{dataset_id}.json"
    raw = load_json(active)
    raw["forecast"]["quantile_levels"] = list(QUANTILES)
    planned = ROOT / "runs/quantile_refresh/configs" / active.name
    planned.parent.mkdir(parents=True, exist_ok=True)
    planned.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", "utf-8")
    return raw, planned


def completed_run(dataset_id: str, dataset_hash: str) -> Path | None:
    paths = sorted((ROOT / "runs/full38").glob(f"{dataset_id}_*/combined/manifest.json"),
                   key=lambda path: path.stat().st_mtime, reverse=True)
    for path in paths:
        manifest = load_json(path)
        if manifest.get("dataset_spec_hash") != dataset_hash or len(manifest.get("models", {})) != 38:
            continue
        if any(model.get("status") != "completed" for model in manifest["models"].values()):
            continue
        if len(manifest.get("origins", [])) != 728:
            continue
        forecasts = path.parent / "forecasts.parquet"
        if not forecasts.is_file():
            continue
        import pyarrow.parquet as pq
        columns = set(pq.read_schema(forecasts).names)
        if COLUMNS <= columns:
            return path.parent
    return None


def recoverable_train(dataset_id: str, dataset_hash: str) -> Path | None:
    paths = sorted((ROOT / "runs/full38_ml_train").glob("*/manifest.json"),
                   key=lambda path: path.stat().st_mtime, reverse=True)
    for path in paths:
        manifest = load_json(path)
        saved = path.parent / "trained_models.json"
        if (manifest.get("mode") == "train" and manifest.get("dataset_id") == dataset_id
                and manifest.get("dataset_spec_hash") == dataset_hash and saved.is_file()
                and 0 < len(load_json(saved)) < 23):
            return path.parent
    return None


def promote(dataset_id: str, raw: dict, combined: Path) -> None:
    manifest = load_json(combined / "manifest.json")
    if manifest["dataset_spec_hash"] != canonical_hash(raw):
        raise ValueError(f"{dataset_id}: 게시할 실행과 데이터셋 설정 해시 불일치")
    active = ROOT / "configs/datasets" / f"{dataset_id}.json"
    temp = active.with_suffix(".json.tmp")
    temp.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", "utf-8")
    temp.replace(active)
    record(dataset_id, "published", combined=str(combined.relative_to(ROOT)))


def refresh(dataset_id: str, no_auto_fetch: bool) -> None:
    raw, planned = planned_dataset(dataset_id)
    wanted_hash = canonical_hash(raw)
    combined = completed_run(dataset_id, wanted_hash)
    if combined is None:
        previous_stage = (load_json(STATUS).get(dataset_id, {}).get("stage") if STATUS.exists() else None)
        resume = recoverable_train(dataset_id, wanted_hash) if previous_stage == "failed" else None
        record(dataset_id, "running", dataset_hash=wanted_hash)
        log_dir = ROOT / "runs/quantile_refresh/logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log = log_dir / f"{dataset_id}.log"
        env = os.environ.copy()
        env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        command = [str(ROOT / ".venv-ml/bin/python"), "-m", "tools.run_all_models", "--run",
                   "--dataset", str(planned.relative_to(ROOT))]
        if no_auto_fetch:
            command.append("--no-auto-fetch")
        if resume:
            command.extend(("--resume-train-dir", str(resume.relative_to(ROOT))))
        with log.open("w", encoding="utf-8") as output:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=output,
                                    stderr=subprocess.STDOUT)
        if result.returncode:
            record(dataset_id, "failed", log=str(log.relative_to(ROOT)), exit_code=result.returncode)
            raise RuntimeError(f"{dataset_id}: 전체 실행 실패: {log}")
        combined = completed_run(dataset_id, wanted_hash)
        if combined is None:
            record(dataset_id, "failed", log=str(log.relative_to(ROOT)), reason="complete run not found")
            raise RuntimeError(f"{dataset_id}: 38개 모델·7개 분위수 완료 결과가 없음")
    promote(dataset_id, raw, combined)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--no-auto-fetch", action="store_true")
    args = parser.parse_args()
    for dataset_id in args.datasets:
        refresh(dataset_id, args.no_auto_fetch)
    print("전체 분위수 재실행 및 게시 완료", flush=True)


if __name__ == "__main__":
    main()
