"""Replace Toto 2.0 22M forecasts with the pinned 313M checkpoint.

Only the two Toto zero-shot variants are inferred again. Existing training and
other model forecasts are reused after verifying data and forecast origins.
The runner waits for a seven-quantile region if its refresh is still active.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from engine.specs import DatasetSpec, canonical_hash, load_json

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("epf_be", "epf_de", "epf_fr", "epf_np", "epf_pjm")
MODELS = ("hf_toto2", "hf_toto2_cov")
QUANTILES = [0.05, 0.1, 0.33, 0.5, 0.66, 0.9, 0.95]
MODEL_REPO = "Datadog/Toto-2.0-313m"


def record(status_path: Path, dataset_id: str, stage: str, **details) -> None:
    status = load_json(status_path) if status_path.is_file() else {}
    status[dataset_id] = {"stage": stage, "updated_at": datetime.now(timezone.utc).isoformat(), **details}
    temporary = status_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", "utf-8")
    temporary.replace(status_path)
    print(f"{dataset_id}: {stage}", flush=True)


def dataset_path(dataset_id: str) -> Path:
    active = ROOT / "configs/datasets" / f"{dataset_id}.json"
    ds = DatasetSpec(load_json(active), active)
    if ds.quantile_levels == QUANTILES:
        return active
    planned = ROOT / "runs/quantile_refresh/configs" / active.name
    if planned.is_file() and DatasetSpec(load_json(planned), planned).quantile_levels == QUANTILES:
        return planned
    raise FileNotFoundError(f"{dataset_id}: 7개 분위수 데이터셋 설정 없음")


def latest_complete(dataset_id: str, wanted_hash: str) -> tuple[Path, dict] | None:
    paths = sorted((ROOT / "runs/full38").glob(f"{dataset_id}_*/combined/manifest.json"),
                   key=lambda path: path.stat().st_mtime, reverse=True)
    for path in paths:
        manifest = load_json(path)
        if (manifest.get("dataset_spec_hash") == wanted_hash
                and len(manifest.get("models", {})) == 38
                and len(manifest.get("origins", [])) == 728
                and all(record.get("status") == "completed" for record in manifest["models"].values())
                and (path.parent / "forecasts.parquet").is_file()):
            return path.parent, manifest
    return None


def execute(python: Path, args: list[str], log: Path) -> Path:
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", MPLCONFIGDIR="/private/tmp/ts_benchmark_mpl")
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run([str(python), *args], cwd=ROOT, env=env,
                                stdout=output, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"실행 실패 (exit {result.returncode}): {log}")
    for line in reversed(log.read_text("utf-8").splitlines()):
        candidate = Path(line.strip())
        run_dir = candidate if candidate.is_absolute() else ROOT / candidate
        if (run_dir / "manifest.json").is_file():
            return run_dir
    raise RuntimeError(f"실행 결과 경로 없음: {log}")


def refresh(dataset_id: str, work: Path, status_path: Path, model_hashes: dict[str, str]) -> Path:
    path = dataset_path(dataset_id)
    wanted_hash = canonical_hash(load_json(path))
    record(status_path, dataset_id, "waiting_for_quantile_run")
    while True:
        found = latest_complete(dataset_id, wanted_hash)
        if found:
            break
        refresh_status = ROOT / "runs/quantile_refresh/status.json"
        if refresh_status.is_file() and load_json(refresh_status).get(dataset_id, {}).get("stage") == "failed":
            raise RuntimeError(f"{dataset_id}: 이전 분위수 재실행 실패. 먼저 해당 작업 복구 필요")
        time.sleep(60)
    previous, manifest = found
    if all(manifest["models"][mid].get("spec_hash") == model_hashes[mid] for mid in MODELS):
        record(status_path, dataset_id, "published", combined=str(previous.relative_to(ROOT)), reused=True)
        return previous

    directory = work / dataset_id
    directory.mkdir(parents=True, exist_ok=True)
    job = {"spec_version": "1.0", "job_id": f"{dataset_id}_toto313_backtest",
           "mode": "backtest", "dataset": str(path.relative_to(ROOT)),
           "model_registry_dir": "configs/models", "models": list(MODELS),
           "allowed_status": ["candidate", "approved"], "output_dir": "runs",
           "output_format": "parquet"}
    job_path = directory / "job.json"
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", "utf-8")
    record(status_path, dataset_id, "inferring", previous=str(previous.relative_to(ROOT)))
    new_run = execute(ROOT / ".venv-fm/bin/python",
                      ["-m", "engine.run_job", "--job", str(job_path.relative_to(ROOT)),
                       "--no-auto-fetch"], directory / "backtest.log")
    new = load_json(new_run / "manifest.json")
    if (set(new["models"]) != set(MODELS)
            or any(new["models"][mid].get("status") != "completed" for mid in MODELS)
            or any(new["models"][mid].get("spec_hash") != model_hashes[mid] for mid in MODELS)):
        raise RuntimeError(f"{dataset_id}: 313M 추론 미완료: {new_run / 'manifest.json'}")
    if any(new[key] != manifest[key] for key in ("dataset_spec_hash", "data_sha256", "origins")):
        raise RuntimeError(f"{dataset_id}: 기존 결과와 데이터 또는 예측 원점 불일치")

    record(status_path, dataset_id, "merging", inference_run=str(new_run.relative_to(ROOT)))
    output = ROOT / "runs/full38" / f"{dataset_id}_{work.name}" / "combined"
    sources = [*manifest["source_runs"], str(new_run.relative_to(ROOT))]
    merged = execute(ROOT / ".venv-ml/bin/python",
                     ["-m", "engine.merge_runs", "--dataset", str(path.relative_to(ROOT)),
                      "--runs", *sources, "--out", str(output.relative_to(ROOT)),
                      "--baseline-model", "ag_seasonal_naive", "--replace-models", *MODELS],
                     directory / "merge.log")
    result = load_json(merged / "manifest.json")
    if len(result["models"]) != 38 or any(result["models"][mid]["spec_hash"] != model_hashes[mid]
                                           for mid in MODELS):
        raise RuntimeError(f"{dataset_id}: 병합 후 313M 모델 검증 실패: {merged}")
    record(status_path, dataset_id, "published", combined=str(merged.relative_to(ROOT)),
           inference_run=str(new_run.relative_to(ROOT)))
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--stamp", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()
    work = ROOT / "runs/toto313" / args.stamp
    work.mkdir(parents=True, exist_ok=True)
    status_path = ROOT / "runs/toto313/status.json"
    specs = {mid: load_json(ROOT / "configs/models" / f"{mid}.json") for mid in MODELS}
    if any(spec["artifact"]["repo_id"] != MODEL_REPO for spec in specs.values()):
        raise RuntimeError("Toto 활성 모델 설정이 313M 체크포인트를 가리키지 않음")
    hashes = {mid: canonical_hash(spec) for mid, spec in specs.items()}
    for dataset_id in args.datasets:
        try:
            refresh(dataset_id, work, status_path, hashes)
        except Exception as error:
            record(status_path, dataset_id, "failed", error=str(error))
            raise
    print("Toto 313M 전체 추론·교체 완료", flush=True)


if __name__ == "__main__":
    main()
