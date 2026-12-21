"""Replace Chronos-3 mini with small in completed EPF benchmark runs.

Only the two new zero-shot variants are inferred. Existing ML and other FM
backtests are reused after matching dataset hashes and forecast origins.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from engine.specs import load_json

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("epf_be", "epf_de", "epf_fr", "epf_np", "epf_pjm")
OLD = {"hf_chronos3_mini", "hf_chronos3_mini_cov"}
NEW = {"hf_chronos3_small", "hf_chronos3_small_cov"}


def previous_run(dataset_id: str) -> tuple[Path, dict]:
    paths = sorted((ROOT / "runs/full38").glob(f"{dataset_id}_*/combined/manifest.json"),
                   key=lambda path: path.stat().st_mtime, reverse=True)
    for path in paths:
        manifest = load_json(path)
        if OLD <= set(manifest.get("models", {})) and not NEW & set(manifest["models"]):
            return path.parent, manifest
    raise FileNotFoundError(f"{dataset_id}: mini가 포함된 이전 병합 결과 없음")


def execute(python: Path, args: list[str], log: Path) -> Path:
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               MPLCONFIGDIR="/private/tmp/ts_benchmark_mpl")
    with log.open("w", encoding="utf-8") as out:
        result = subprocess.run([str(python), *args], cwd=ROOT, env=env,
                                stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"실행 실패: {log} (exit {result.returncode})")
    for line in reversed(log.read_text("utf-8").splitlines()):
        candidate = Path(line.strip())
        path = candidate if candidate.is_absolute() else ROOT / candidate
        if (path / "manifest.json").is_file():
            return path
    raise RuntimeError(f"결과 경로를 찾지 못함: {log}")


def refresh(dataset_id: str, log_dir: Path, stamp: str) -> Path:
    _, old_manifest = previous_run(dataset_id)
    dataset_path = f"configs/datasets/{dataset_id}.json"
    old_runs = [Path(path) for path in old_manifest["source_runs"]]
    if any(not (ROOT / path / "manifest.json").is_file() for path in old_runs):
        raise FileNotFoundError(f"{dataset_id}: 재사용할 이전 실행 기록이 없음")
    output = ROOT / "runs/full38" / f"{dataset_id}_{stamp}" / "combined"
    if (output / "manifest.json").is_file():
        completed = load_json(output / "manifest.json")
        if NEW <= set(completed["models"]) and not OLD & set(completed["models"]):
            print(f"{dataset_id}: 이미 병합됨 {output}", flush=True)
            return output

    directory = log_dir / dataset_id
    directory.mkdir(parents=True, exist_ok=True)
    job = {"spec_version": "1.0", "job_id": f"{dataset_id}_chronos3_small_backtest",
           "mode": "backtest", "dataset": dataset_path, "model_registry_dir": "configs/models",
           "models": sorted(NEW), "allowed_status": ["candidate", "approved"],
           "output_dir": "runs", "output_format": "parquet"}
    job_path = directory / "job.json"
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(f"{dataset_id}: small 일반형·공변량형 추론 시작", flush=True)
    new_run = execute(ROOT / ".venv-fm/bin/python",
                      ["-m", "engine.run_job", "--job", str(job_path.relative_to(ROOT)),
                       "--no-auto-fetch"], directory / "backtest.log")
    new_manifest = load_json(new_run / "manifest.json")
    if set(new_manifest["models"]) != NEW or any(record["status"] != "completed"
                                                       for record in new_manifest["models"].values()):
        raise RuntimeError(f"{dataset_id}: small 추론 미완료: {new_run / 'manifest.json'}")
    if (new_manifest["dataset_spec_hash"] != old_manifest["dataset_spec_hash"]
            or new_manifest["data_sha256"] != old_manifest["data_sha256"]
            or new_manifest["origins"] != old_manifest["origins"]):
        raise RuntimeError(f"{dataset_id}: 기존 결과와 데이터 또는 예측 원점 불일치")
    print(f"{dataset_id}: {len(new_manifest['origins'])}개 원점 완료, 이전 결과와 병합 시작", flush=True)
    merged = execute(ROOT / ".venv-ml/bin/python",
                     ["-m", "engine.merge_runs", "--dataset", dataset_path,
                      "--runs", *[str(path) for path in old_runs], str(new_run.relative_to(ROOT)),
                      "--out", str(output.relative_to(ROOT)),
                      "--baseline-model", "ag_seasonal_naive",
                      "--exclude-models", *sorted(OLD)], directory / "merge.log")
    merged_manifest = load_json(merged / "manifest.json")
    models = set(merged_manifest["models"])
    if len(models) != 38 or not NEW <= models or OLD & models:
        raise RuntimeError(f"{dataset_id}: 병합 모델 목록 오류: {merged}")
    print(f"{dataset_id}: 38개 모델 병합 완료 {merged}", flush=True)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--stamp", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()
    log_dir = ROOT / "runs/chronos3_small" / args.stamp
    log_dir.mkdir(parents=True, exist_ok=True)
    for dataset_id in args.datasets:
        refresh(dataset_id, log_dir, args.stamp)
    print(f"전체 완료: {log_dir}", flush=True)


if __name__ == "__main__":
    main()
