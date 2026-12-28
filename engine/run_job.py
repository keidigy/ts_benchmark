"""작업 실행기.

  python -m engine.run_job --job configs/jobs/sample_daily_demand_backtest.json
  python -m engine.run_job --job configs/jobs/<train 작업>.json
  python -m engine.run_job --job configs/jobs/sample_daily_demand_predict.json

mode
- backtest: ML은 train~validation으로 한 번 학습, 모든 모델을 test 구간의 같은 예측 시점에서 비교
- train   : ML 모델을 학습해 model_store/trained/<dataset>/<model>/<run_id>에 저장
- predict : 최신 시점(또는 as_of) 1회 예측. models를 순서대로 시도하고 실패 시 fallback_models 사용
"""
from __future__ import annotations

import os

# huggingface_hub는 import 시점에 환경변수를 읽으므로 다른 import보다 먼저 설정한다
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
import importlib.metadata as md
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .adapters.base import ITEM, qcol
from .data import actuals_after, latest_origin, load_and_prepare, test_origins
from .evaluate import relative_to_baseline, score
from .inference import infer_origin
from .preprocess import preprocess_dataset
from .registry import adapter_class, check_packages, ensure_artifact, get_model, load_registry
from .specs import DatasetSpec, canonical_hash, check_model_vs_dataset, file_sha256, load_json, validate_job_spec
from .training import fit_model, load_trained

TRACKED_PACKAGES = ["pandas", "numpy", "autogluon.timeseries", "chronos-forecasting", "torch", "huggingface_hub"]


def _versions() -> dict[str, str]:
    out = {}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    return out


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _write(df: pd.DataFrame, path: Path, fmt: str) -> None:
    if fmt == "parquet":
        df.to_parquet(path.with_suffix(".parquet"), index=False)
    else:
        df.to_csv(path.with_suffix(".csv"), index=False, encoding="utf-8-sig")


def _finalize(pred: pd.DataFrame, origin, model: dict[str, Any], ds: DatasetSpec, run_id: str, id_map) -> pd.DataFrame:
    pred = pred.sort_values([ITEM, "target_name", "target_time"]).copy()
    pred["horizon_step"] = pred.groupby([ITEM, "target_name"]).cumcount() + 1
    pred["forecast_origin"] = origin
    pred["run_id"], pred["dataset_id"] = run_id, ds.dataset_id
    pred["model_id"], pred["model_version"] = model["model_id"], model["version"]
    pred = pred.merge(id_map, on=ITEM, how="left")
    qs = [qcol(q) for q in ds.quantile_levels]
    lead = ["run_id", "dataset_id", "model_id", "model_version", "forecast_origin", ITEM, *ds.series_id_columns,
            "target_name", "target_time", "horizon_step", "mean", *qs]
    return pred[lead]


def _prepare_model(model: dict[str, Any], ds: DatasetSpec, base_dir: Path,
                   auto_fetch_missing: bool, model_registry_dir: str) -> tuple[Any, dict[str, Any]]:
    info: dict[str, Any] = {"version": model["version"], "spec_hash": canonical_hash(model)}
    info["unused_inputs"] = check_model_vs_dataset(model, ds)
    info["packages"], info["warnings"] = check_packages(model)
    info["artifact_verified"] = ensure_artifact(model, base_dir, auto_fetch_missing, model_registry_dir)
    adapter = adapter_class(model)(model, ds, base_dir)
    native = getattr(adapter, "native_quantiles", None)
    if native and any(not any(abs(q - level) < 1e-8 for level in native) for q in ds.quantile_levels):
        info["quantile_generation"] = "linear_projection_from_fixed_grid"
        info["native_quantile_levels"] = list(native)
    else:
        info["quantile_generation"] = "model_output"
    return adapter, info


def run(job_path: str, base_dir: str = ".", force: bool = False,
        trained_models_file: str | None = None, auto_fetch_missing: bool = True) -> Path:
    base = Path(base_dir)
    job = validate_job_spec(load_json(base / job_path))
    if trained_models_file:
        saved = load_json(base / trained_models_file)
        if not isinstance(saved, dict):
            raise ValueError("trained_models_file은 model_id→저장 경로 JSON 객체여야 함")
        job["trained_models"] = {**job.get("trained_models", {}), **saved}
    ds_path = base / job["dataset"]
    ds = DatasetSpec(load_json(ds_path), ds_path)
    if ds.raw["source"].get("s3_uri"):
        from tools.stage_s3_dataset import stage_dataset
        stage_dataset(ds_path, base)
    reg = load_registry(base / job["model_registry_dir"])
    allowed = job.get("allowed_status", ["approved"])
    fmt = job.get("output_format", "csv")
    processed_path, prep_manifest = preprocess_dataset(ds, base) if "preprocess" in ds.raw else (None, None)
    prepared = load_and_prepare(ds, base, processed_path)
    data_hash = prep_manifest["processed_sha256"] if prep_manifest else file_sha256(base / ds.raw["source"]["path"])
    run_id = f"{_now()}-{canonical_hash([ds.raw, data_hash, job])[:8]}"

    manifest: dict[str, Any] = {
        "job_id": job["job_id"], "mode": job["mode"], "run_id": run_id,
        "dataset_id": ds.dataset_id, "dataset_spec_hash": canonical_hash(ds.raw), "data_sha256": data_hash,
        "dataset_warnings": ds.warnings, "data_report": prepared.report, "packages": _versions(), "models": {},
    }
    if prep_manifest:
        manifest["preprocess"] = {**prep_manifest, "processed_path": str(processed_path.relative_to(base))}
    mode = job["mode"]

    if mode == "predict":
        return _run_predict(job, ds, reg, allowed, prepared, base, run_id, manifest, fmt, force,
                            auto_fetch_missing)

    run_dir = base / job.get("output_dir", "runs") / job["job_id"] / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    origins = test_origins(ds) if mode == "backtest" else []
    manifest["origins"] = [str(o) for o in origins]
    forecasts = []
    trained_paths = {}

    for model_id in job["models"]:
        status: dict[str, Any] = {"status": "running"}
        manifest["models"][model_id] = status
        try:
            model = get_model(reg, model_id, allowed)
            if mode == "train" and not model["requires_training"]:
                status.update(status="skipped_zero_shot", reason="FM은 학습·미세조정 없이 test 구간에서 추론")
                continue
            adapter, info = _prepare_model(model, ds, base, auto_fetch_missing, job["model_registry_dir"])
            status.update(info)
            trained_items = None
            if model["requires_training"]:
                saved = job.get("trained_models", {}).get(model_id) if mode == "backtest" else None
                if mode == "backtest" and job.get("require_trained_models") and not saved:
                    raise RuntimeError(f"{model_id}: trained_models에 학습 산출물 경로가 없음")
                if saved:
                    out_dir = base / saved
                elif mode == "train":
                    out_dir = base / "model_store" / "trained" / ds.dataset_id / model_id / run_id
                else:
                    out_dir = run_dir / "models" / model_id
                training = load_trained(adapter, ds, model, out_dir, data_hash) if saved else fit_model(
                    adapter, prepared, ds, model, out_dir, data_hash)
                trained_items = training["plan"]["trained_items"]
                status["training"] = training
                status["fit"] = training["fit"]
                status["training_source"] = "reused" if saved else "fitted"
                status["trained_dir"] = str(out_dir)
                if mode == "train":
                    trained_paths[model_id] = os.path.relpath(out_dir, base)
            else:
                adapter.load()
            if mode == "train":
                status["status"] = "trained"
                continue
            failed_origins = {}
            for origin in origins:
                pred, sl, errors = infer_origin(adapter, prepared, ds, origin, trained_items)
                if errors:
                    failed_origins[str(origin)] = errors
                    continue
                if pred.attrs.get("quantile_rearranged_rows"):
                    status.setdefault("quantile_rearrangements", {})[str(origin)] = pred.attrs["quantile_rearranged_rows"]
                forecasts.append(_finalize(pred, origin, model, ds, run_id, prepared.id_map))
            status["failed_origins"] = failed_origins
            status["status"] = "completed" if not failed_origins else "completed_with_failures"
        except Exception as e:  # 한 모델이 실패해도 다른 모델 비교는 계속
            status.update(status="failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=3))

    if mode == "train":
        (run_dir / "trained_models.json").write_text(json.dumps(trained_paths, ensure_ascii=False, indent=2), "utf-8")

    if mode == "backtest" and forecasts:
        fc = pd.concat(forecasts, ignore_index=True)
        acts = pd.concat([actuals_after(prepared, ds, o).assign(forecast_origin=o) for o in origins], ignore_index=True)
        fc = fc.merge(acts, on=["forecast_origin", ITEM, "target_name", "target_time"], how="left")
        _write(fc, run_dir / "forecasts", fmt)
        scored = fc.dropna(subset=["actual"])
        overall = score(scored, ds, ["model_id", "target_name"])
        if job.get("baseline_model"):
            overall = relative_to_baseline(overall, job["baseline_model"], ["target_name"])
        _write(overall, run_dir / "metrics", fmt)
        _write(score(scored, ds, ["model_id", "target_name", "horizon_step"]), run_dir / "metrics_by_step", fmt)
        manifest["metrics"] = overall.to_dict(orient="records")
        # 공변량 결측으로 모델별 예측 대상이 달라질 수 있다. 같은 관측치에서만 비교한 지표를 별도 저장한다.
        keys = ["forecast_origin", ITEM, "target_name", "target_time"]
        compared = sorted(scored["model_id"].unique())
        shared = scored.groupby(keys)["model_id"].nunique()
        shared = shared[shared == len(compared)].index
        common = scored.set_index(keys).loc[shared].reset_index() if len(shared) else scored.iloc[0:0]
        if not common.empty:
            common_metrics = score(common, ds, ["model_id", "target_name"])
            if job.get("baseline_model"):
                common_metrics = relative_to_baseline(common_metrics, job["baseline_model"], ["target_name"])
            _write(common_metrics, run_dir / "metrics_common", fmt)
            manifest["metrics_common"] = common_metrics.to_dict(orient="records")
        manifest["common_sample"] = {"models": compared, "rows_per_model": len(shared)}

    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), "utf-8")
    return run_dir


def _run_predict(job, ds, reg, allowed, prepared, base, run_id, manifest, fmt, force,
                 auto_fetch_missing) -> Path:
    origin = latest_origin(prepared, job.get("as_of"))
    chain = [*job["models"], *job.get("fallback_models", [])]
    trained = job.get("trained_models", {})
    run_key = canonical_hash([manifest["dataset_spec_hash"], manifest["data_sha256"], str(origin), chain,
                              {m: canonical_hash(reg[m]) for m in chain if m in reg}, trained])[:12]
    job_dir = base / job.get("output_dir", "runs") / job["job_id"]
    run_dir = job_dir / f"{origin:%Y%m%dT%H%M}_{run_key}"
    done = run_dir / "manifest.json"
    if done.exists() and not force and json.loads(done.read_text("utf-8")).get("status") == "published":
        print(f"이미 같은 입력으로 게시된 결과가 있어 건너뜀: {run_dir}")   # 재실행 시 중복 게시 방지
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest.update(run_key=run_key, forecast_origin=str(origin), status="failed")

    for i, model_id in enumerate(chain):
        status: dict[str, Any] = {"order": i, "is_fallback": model_id not in job["models"]}
        manifest["models"][model_id] = status
        try:
            model = get_model(reg, model_id, allowed)
            adapter, info = _prepare_model(model, ds, base, auto_fetch_missing, job["model_registry_dir"])
            status.update(info)
            if model["requires_training"]:
                if model_id not in trained:
                    raise RuntimeError("trained_models에 학습 결과 경로가 없음")
                training = load_trained(adapter, ds, model, base / trained[model_id])
                status["training"] = training
                trained_items = training["plan"]["trained_items"]
            else:
                adapter.load()
                trained_items = None
            pred, sl, errors = infer_origin(adapter, prepared, ds, origin, trained_items)
            status["skipped_series"] = sl.skipped
            if errors:
                raise RuntimeError(f"품질 게이트 실패: {errors}")
            out = _finalize(pred, origin, model, ds, run_id, prepared.id_map)
            _write(out, run_dir / "forecasts", fmt)
            status["status"] = "published"
            manifest.update(status="published", published_model=model_id, used_fallback=status["is_fallback"])
            (job_dir / "LATEST.json").write_text(json.dumps(
                {"run_dir": str(run_dir), "forecast_origin": str(origin), "model_id": model_id,
                 "used_fallback": status["is_fallback"]}, ensure_ascii=False, indent=2), "utf-8")
            break
        except Exception as e:
            status.update(status="failed", error=f"{type(e).__name__}: {e}")
    # 모두 실패하면 LATEST.json을 바꾸지 않는다 → 화면은 마지막 성공 결과를 '갱신 지연'으로 표시
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), "utf-8")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--base-dir", default=".")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--trained-models-file", help="train 작업이 출력한 trained_models.json 경로")
    ap.add_argument("--no-auto-fetch", action="store_true", help="누락된 Hugging Face 파일을 자동 다운로드하지 않음")
    a = ap.parse_args()
    print(run(a.job, a.base_dir, a.force, a.trained_models_file, not a.no_auto_fetch))


if __name__ == "__main__":
    main()
