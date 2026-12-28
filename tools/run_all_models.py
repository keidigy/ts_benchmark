"""38개 등록 모델의 실행 준비를 검사하고 환경별로 학습·백테스트한다.

  python -m tools.run_all_models --check
  python -m tools.run_all_models --run --dataset configs/datasets/epf_de.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from engine.registry import load_registry
from engine.specs import DatasetSpec, canonical_hash, load_json

ROOT = Path(__file__).resolve().parents[1]
PYTHONS = {name: Path(os.environ.get(f"TSB_PYTHON_{name.upper()}", ROOT / v / "bin/python"))
           for name, v in {"ml": ".venv-ml", "fm": ".venv-fm", "tirex": ".venv-fm-tirex",
                           "moirai": ".venv-fm-moirai"}.items()}


def family(model_id: str) -> str:
    if model_id.startswith("ag_"):
        return "ml"
    if model_id.startswith("hf_tirex2"):
        return "tirex"
    if model_id == "hf_moirai2":
        return "moirai"
    return "fm"


def environment() -> dict[str, str]:
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               MPLCONFIGDIR=str(Path(tempfile.gettempdir()) / "ts_benchmark_mpl"),
               TORCHINDUCTOR_CACHE_DIR=str(ROOT / "runs/torchinductor" / platform.release()))
    return env


def check_models(registry: dict, auto_fetch_missing: bool = False) -> None:
    for name, python in PYTHONS.items():
        if not python.is_file():
            raise FileNotFoundError(f"{name} 실행 환경 없음: {python}")
    code = ("import sys; from pathlib import Path; "
            "from engine.registry import load_registry,check_packages,ensure_artifact,adapter_class; "
            "s=load_registry('configs/models')[sys.argv[1]]; "
            "check_packages(s); ensure_artifact(s,Path('.'),sys.argv[2]=='1'); adapter_class(s)")
    for model_id in sorted(registry):
        subprocess.run([str(PYTHONS[family(model_id)]), "-c", code, model_id,
                        "1" if auto_fetch_missing else "0"],
                       cwd=ROOT, env=environment(), check=True, stdout=subprocess.DEVNULL)
    print(f"모델 {len(registry)}개: 환경·패키지·어댑터·가중치 해시 점검 통과", flush=True)


def execute(python: Path, args: list[str], log: Path) -> Path:
    with log.open("w", encoding="utf-8") as out:
        result = subprocess.run([str(python), *args], cwd=ROOT, env=environment(),
                                stdout=out, stderr=subprocess.STDOUT)
    lines = log.read_text("utf-8").strip().splitlines()
    if result.returncode or not lines:
        raise RuntimeError(f"작업 실패: {' '.join(args)}; 기록: {log}")
    for line in reversed(lines):
        candidate = Path(line.strip())
        run_dir = candidate if candidate.is_absolute() else ROOT / candidate
        if (run_dir / "manifest.json").is_file():
            return run_dir
    raise RuntimeError(f"실행 결과 경로를 찾지 못함: {log}")


def job_file(directory: Path, dataset: str, mode: str, group: str, models: list[str],
             **extra) -> Path:
    job = {"spec_version": "1.0", "job_id": f"full38_{group}_{mode}", "mode": mode,
           "dataset": dataset, "model_registry_dir": "configs/models", "models": models,
           "allowed_status": ["approved", "candidate"], "output_dir": "runs",
           "output_format": "parquet", **extra}
    path = directory / f"{group}_{mode}.json"
    path.write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", "utf-8")
    return path.relative_to(ROOT)


def assert_status(run_dir: Path, expected: set[str]) -> None:
    manifest = load_json(run_dir / "manifest.json")
    failed = {model: record for model, record in manifest["models"].items()
              if record["status"] not in expected}
    if failed:
        raise RuntimeError(f"{run_dir}: 실패 모델 {failed}")


def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true")
    ap.add_argument("--dataset", default="configs/datasets/epf_de.json")
    ap.add_argument("--no-auto-fetch", action="store_true", help="누락 가중치 자동 다운로드 비활성화")
    ap.add_argument("--resume-train-dir", help="같은 데이터셋의 성공한 ML 학습 산출물을 재사용")
    args = ap.parse_args()
    registry = load_registry(ROOT / "configs/models")
    if len(registry) != 38:
        raise RuntimeError(f"등록 모델 수 {len(registry)} != 38")
    check_models(registry, auto_fetch_missing=args.run and not args.no_auto_fetch)
    if args.check:
        return
    dataset = DatasetSpec(load_json(ROOT / args.dataset))
    if dataset.raw["source"].get("s3_uri"):
        from tools.stage_s3_dataset import stage_dataset
        stage_dataset(ROOT / args.dataset, ROOT)
    if not dataset.split("train") or not dataset.split("validation"):
        raise RuntimeError("38개 전체 실행에는 train·validation 분할이 필요")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = ROOT / "runs" / "full38" / f"{dataset.dataset_id}_{stamp}"
    directory.mkdir(parents=True)
    groups = {name: [mid for mid in registry if family(mid) == name] for name in PYTHONS}
    job_flags = ["--no-auto-fetch"] if args.no_auto_fetch else []
    if args.resume_train_dir:
        previous = ROOT / args.resume_train_dir
        previous_manifest = load_json(previous / "manifest.json")
        if (previous_manifest.get("mode") != "train"
                or previous_manifest.get("dataset_id") != dataset.dataset_id
                or previous_manifest.get("dataset_spec_hash") != canonical_hash(dataset.raw)):
            raise RuntimeError(f"재사용할 학습 실행의 데이터셋 설정이 다름: {previous}")
        saved = load_json(previous / "trained_models.json")
        if not set(saved) <= set(groups["ml"]):
            raise RuntimeError("재사용할 학습 모델 목록이 현재 레지스트리와 다름")
        missing = [mid for mid in groups["ml"] if mid not in saved]
        print(f"기존 ML 학습 {len(saved)}개 재사용, 실패·누락 {len(missing)}개 재학습", flush=True)
        if missing:
            train = job_file(directory, args.dataset, "train", "ml_resume", missing)
            trained = execute(PYTHONS["ml"], ["-m", "engine.run_job", "--job", str(train), *job_flags],
                              directory / "ml_resume_train.log")
            assert_status(trained, {"trained"})
            saved.update(load_json(trained / "trained_models.json"))
        if set(saved) != set(groups["ml"]):
            raise RuntimeError(f"ML 학습 산출물이 모두 준비되지 않음: {set(groups['ml']) - set(saved)}")
        trained_file = directory / "trained_models.json"
        trained_file.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", "utf-8")
    else:
        train = job_file(directory, args.dataset, "train", "ml", groups["ml"])
        trained = execute(PYTHONS["ml"], ["-m", "engine.run_job", "--job", str(train), *job_flags],
                          directory / "ml_train.log")
        assert_status(trained, {"trained"})
        trained_file = trained / "trained_models.json"
    backtest = job_file(directory, args.dataset, "backtest", "ml", groups["ml"],
                        require_trained_models=True, baseline_model="ag_seasonal_naive")
    runs = [execute(PYTHONS["ml"], ["-m", "engine.run_job", "--job", str(backtest),
                                    "--trained-models-file", str(trained_file.relative_to(ROOT)),
                                    *job_flags],
                    directory / "ml_backtest.log")]
    assert_status(runs[-1], {"completed"})
    for group in ("fm", "tirex", "moirai"):
        job = job_file(directory, args.dataset, "backtest", group, groups[group])
        run_dir = execute(PYTHONS[group], ["-m", "engine.run_job", "--job", str(job), *job_flags],
                          directory / f"{group}_backtest.log")
        assert_status(run_dir, {"completed"})
        runs.append(run_dir)
    merged = execute(PYTHONS["ml"], ["-m", "engine.merge_runs", "--dataset", args.dataset,
                                          "--runs", *[str(p.relative_to(ROOT)) for p in runs],
                                          "--out", str((directory / "combined").relative_to(ROOT)),
                                          "--baseline-model", "ag_seasonal_naive"],
                     directory / "merge.log")
    print(merged)


if __name__ == "__main__":
    main()
