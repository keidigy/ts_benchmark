"""가짜 모델 모듈로 엔진 배선(설정 검증·분할·누수 방지·출력 형식·멱등 재실행·대체 모델)을 확인한다.

  python -m tests.test_kit
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd

os.environ["HF_HUB_OFFLINE"] = "1"
from tests import fakes  # noqa: E402

fakes.install()

from engine.run_job import run  # noqa: E402
from engine.adapters.autogluon_ts import AutoGluonTSAdapter  # noqa: E402
from engine.specs import DatasetSpec, SpecError, file_sha256, validate_model_spec  # noqa: E402
from tools.make_sample_data import make  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def setup_workspace() -> Path:
    ws = Path(tempfile.mkdtemp(prefix="tskit_"))
    shutil.copytree(ROOT / "configs", ws / "configs")
    make(str(ws / "data/sample_daily_demand.csv"))
    # 가짜 Chronos-2 가중치 + 해시 기록
    spec_p = ws / "configs/models/hf_chronos2.json"
    spec = json.loads(spec_p.read_text("utf-8"))
    d = ws / spec["artifact"]["local_dir"]
    d.mkdir(parents=True)
    for f in spec["artifact"]["files"]:
        (d / f["path"]).write_bytes(b"fake-" + f["path"].encode())
        f["sha256"] = file_sha256(d / f["path"])
    for p in (ws / "configs/models").glob("*.json"):          # 테스트 환경엔 실제 패키지가 없으므로 버전 확인 생략
        s = spec if p == spec_p else json.loads(p.read_text("utf-8"))
        s["runtime"]["python_packages"] = {}
        p.write_text(json.dumps(s, ensure_ascii=False, indent=2), "utf-8")
    return ws


def test_spec_validation():
    raw = json.loads((ROOT / "configs/datasets/sample_daily_demand.json").read_text("utf-8"))
    bad = json.loads(json.dumps(raw))
    bad["splits"]["test"]["start"] = "2025-06-01"                   # 검증 구간과 겹침
    bad["schema"]["covariates"]["past_only"].append({"column": "demand"})   # target 중복
    try:
        DatasetSpec(bad)
        raise AssertionError("잘못된 설정이 통과됨")
    except SpecError as e:
        assert len(e.problems) == 2, e.problems
    hourly = json.loads(json.dumps(raw))
    hourly["schema"]["frequency"] = "h"
    try:
        DatasetSpec(hourly)
        raise AssertionError("시간 단위 데이터에 날짜만 쓴 구간이 통과됨")
    except SpecError as e:
        assert any("시각까지" in p for p in e.problems)
    print("✓ 설정 검증")


def test_backtest(ws: Path):
    fakes.CALLS["ag_predict"].clear(); fakes.CALLS["chronos_predict"].clear()
    run_dir = run("configs/jobs/sample_daily_demand_backtest.json", str(ws))
    m = json.loads((run_dir / "manifest.json").read_text("utf-8"))
    for mid, st in m["models"].items():
        assert st["status"] == "completed", (mid, st)
    fc = pd.read_csv(run_dir / "forecasts.csv", parse_dates=["forecast_origin", "target_time"])
    n_origins = len(m["origins"])
    expected = len(pd.date_range("2025-06-29", "2025-12-17", freq="7D"))   # 첫 시점=test.start-1일, 마지막=test.end-14일
    assert n_origins == expected, (n_origins, expected)
    assert fc.groupby("model_id").size().nunique() == 1                 # 모든 모델이 같은 시점·시계열 예측
    assert (fc["target_time"] > fc["forecast_origin"]).all()
    assert fc["target_time"].min() >= pd.Timestamp("2025-06-30") and fc["target_time"].max() <= pd.Timestamp("2025-12-31")
    assert set(fc["horizon_step"]) == set(range(1, 15))
    assert {"plant", "item", "p10", "p50", "p90", "actual"} <= set(fc.columns)
    assert (fc["p10"] <= fc["p90"]).all()
    for c in fakes.CALLS["ag_predict"] + fakes.CALLS["chronos_predict"]:
        assert c["context_end"] in set(fc["forecast_origin"])          # 컨텍스트가 예측 시점에서 끝남
    met = pd.read_csv(run_dir / "metrics.csv")
    common = pd.read_csv(run_dir / "metrics_common.csv")
    assert set(common["model_id"]) == set(met["model_id"])
    assert common["n"].nunique() == 1
    assert m["common_sample"]["rows_per_model"] == int(common["n"].iloc[0])
    assert set(met["model_id"]) == {"ag_seasonal_naive", "ag_direct_tabular", "hf_chronos2"}
    assert abs(met.loc[met.model_id == "ag_seasonal_naive", "mae_vs_baseline"].iloc[0] - 1) < 1e-9
    fit = m["models"]["ag_direct_tabular"]["fit"]
    assert fit["num_val_windows"] == 6 and fit["validation_steps"] == 90, fit
    print(f"✓ 백테스트: 예측 시점 {n_origins}개, 모델 3개, 지표 생성")
    print(met[["model_id", "mae", "mean_pinball", "interval_coverage", "mae_vs_baseline"]].round(3).to_string(index=False))


def test_artifact_tamper(ws: Path):
    spec = json.loads((ws / "configs/models/hf_chronos2.json").read_text("utf-8"))
    f = ws / spec["artifact"]["local_dir"] / "model.safetensors"
    orig = f.read_bytes()
    f.write_bytes(b"tampered")
    run_dir = run("configs/jobs/sample_daily_demand_backtest.json", str(ws))
    st = json.loads((run_dir / "manifest.json").read_text("utf-8"))["models"]["hf_chronos2"]
    assert st["status"] == "failed" and "해시 불일치" in st["error"], st
    f.write_bytes(orig)
    print("✓ 반입 파일 변조 시 해당 모델만 실패 처리")


def test_train_then_predict(ws: Path):
    train_job = {"spec_version": "1.0", "job_id": "train_demo", "mode": "train",
                 "dataset": "configs/datasets/sample_daily_demand.json", "model_registry_dir": "configs/models",
                 "models": ["ag_seasonal_naive", "ag_direct_tabular"], "allowed_status": ["approved", "candidate"]}
    (ws / "configs/jobs/train_demo.json").write_text(json.dumps(train_job), "utf-8")
    m = json.loads((run("configs/jobs/train_demo.json", str(ws)) / "manifest.json").read_text("utf-8"))
    trained = {k: os.path.relpath(v["trained_dir"], ws) for k, v in m["models"].items()}

    job = json.loads((ws / "configs/jobs/sample_daily_demand_predict.json").read_text("utf-8"))
    job.update(trained_models=trained, allowed_status=["approved", "candidate"])
    (ws / "configs/jobs/predict_demo.json").write_text(json.dumps(job), "utf-8")
    r1 = run("configs/jobs/predict_demo.json", str(ws))
    m1 = json.loads((r1 / "manifest.json").read_text("utf-8"))
    assert m1["status"] == "published" and m1["published_model"] == "ag_direct_tabular", m1
    fc = pd.read_csv(r1 / "forecasts.csv", parse_dates=["target_time"])
    assert fc["target_time"].min() == pd.Timestamp("2026-01-01") and fc["target_time"].max() == pd.Timestamp("2026-01-14")
    before = len(list((ws / "runs/sample_daily_demand_predict").iterdir()))
    r2 = run("configs/jobs/predict_demo.json", str(ws))
    assert r2 == r1 and len(list((ws / "runs/sample_daily_demand_predict").iterdir())) == before
    print("✓ 학습 → 최신 시점 예측 게시, 같은 입력 재실행 시 중복 게시 없음")

    job["trained_models"].pop("ag_direct_tabular")          # 주 모델 실패 → 대체 모델 게시
    (ws / "configs/jobs/predict_demo.json").write_text(json.dumps(job), "utf-8")
    m3 = json.loads((run("configs/jobs/predict_demo.json", str(ws)) / "manifest.json").read_text("utf-8"))
    assert m3["published_model"] == "ag_seasonal_naive" and m3["used_fallback"] is True, m3
    latest = json.loads((ws / "runs/sample_daily_demand_predict/LATEST.json").read_text("utf-8"))
    assert latest["used_fallback"] is True
    print("✓ 주 모델 실패 시 대체 모델로 게시하고 상태 기록")


def test_hourly_minimal(ws: Path):
    """공변량 없는 시간 단위 단일 시계열: 엔진 코드 수정 없이 설정만으로 실행."""
    import numpy as np
    idx = pd.date_range("2025-01-01 00:00", "2025-03-31 23:00", freq="h")
    y = 50 + 10 * np.sin(2 * np.pi * idx.hour / 24) + np.random.default_rng(1).normal(0, 1, len(idx))
    pd.DataFrame({"ts": idx.strftime("%Y-%m-%d %H:%M"), "load_kw": y.round(2)}).to_csv(ws / "data/hourly.csv", index=False)
    ds = {"spec_version": "1.0", "dataset_id": "hourly_load",
          "source": {"type": "file", "format": "csv", "path": "data/hourly.csv"},
          "schema": {"timestamp_column": "ts", "timezone": "Asia/Seoul", "frequency": "h",
                     "series_id_columns": [], "targets": [{"column": "load_kw", "unit": "kW"}]},
          "forecast": {"horizon": 24, "quantile_levels": [0.1, 0.5, 0.9], "seasonal_period": 24},
          "splits": {"train": {"start": "2025-01-01T00:00", "end": "2025-02-28T23:00"},
                     "validation": {"start": "2025-03-01T00:00", "end": "2025-03-14T23:00"},
                     "test": {"start": "2025-03-15T00:00", "end": "2025-03-31T23:00"}},
          "backtest": {"origin_step": 24}}
    (ws / "configs/datasets/hourly_load.json").write_text(json.dumps(ds), "utf-8")
    job = {"spec_version": "1.0", "job_id": "hourly_bt", "mode": "backtest", "dataset": "configs/datasets/hourly_load.json",
           "model_registry_dir": "configs/models", "models": ["ag_seasonal_naive", "hf_chronos2"],
           "baseline_model": "ag_seasonal_naive", "allowed_status": ["approved", "candidate"]}
    (ws / "configs/jobs/hourly_bt.json").write_text(json.dumps(job), "utf-8")
    m = json.loads((run("configs/jobs/hourly_bt.json", str(ws)) / "manifest.json").read_text("utf-8"))
    assert all(v["status"] == "completed" for v in m["models"].values()), m["models"]
    assert len(m["origins"]) == 17, len(m["origins"])
    print("✓ 시간 단위·공변량 없는 데이터도 설정만 바꿔 실행")


def test_ml_and_zero_shot_fm(ws: Path):
    model = json.loads((ws / "configs/models/ag_recursive_tabular.json").read_text("utf-8"))
    epf = DatasetSpec(json.loads((ROOT / "configs/datasets/epf_de.json").read_text("utf-8")))
    n_windows, _, window_info = AutoGluonTSAdapter(model, epf, ws)._validation_windows()
    assert n_windows == 8 and "note" in window_info, window_info
    train_job = {"spec_version": "1.0", "job_id": "recursive_train", "mode": "train",
                 "dataset": "configs/datasets/sample_daily_demand.json", "model_registry_dir": "configs/models",
                 "models": ["ag_recursive_tabular"], "allowed_status": ["candidate"]}
    (ws / "configs/jobs/recursive_train.json").write_text(json.dumps(train_job), "utf-8")
    trained = json.loads((run("configs/jobs/recursive_train.json", str(ws)) / "manifest.json").read_text("utf-8"))
    assert trained["models"]["ag_recursive_tabular"]["status"] == "trained", trained
    assert "past_only" in " ".join(trained["models"]["ag_recursive_tabular"]["unused_inputs"])

    bad = json.loads(json.dumps(model))
    bad["train"]["hyperparameters"] = {"Chronos2": {}}
    try:
        validate_model_spec(bad)
        raise AssertionError("FM을 AutoGluon 학습형 모델에 넣을 수 있음")
    except SpecError:
        pass

    spec_p = ws / "configs/models/hf_chronos3_small.json"
    spec = json.loads(spec_p.read_text("utf-8"))
    folder = ws / spec["artifact"]["local_dir"]
    folder.mkdir(parents=True)
    for record in spec["artifact"]["files"]:
        f = folder / record["path"]
        f.write_bytes(b"fake-chronos3-" + f.name.encode())
        record["sha256"] = file_sha256(f)
    spec_p.write_text(json.dumps(spec), "utf-8")
    job = {"spec_version": "1.0", "job_id": "chronos3_predict", "mode": "predict",
           "dataset": "configs/datasets/sample_daily_demand.json", "model_registry_dir": "configs/models",
           "models": ["hf_chronos3_small"], "allowed_status": ["candidate"]}
    (ws / "configs/jobs/chronos3_predict.json").write_text(json.dumps(job), "utf-8")
    result = run("configs/jobs/chronos3_predict.json", str(ws))
    manifest = json.loads((result / "manifest.json").read_text("utf-8"))
    assert manifest["status"] == "published" and manifest["published_model"] == "hf_chronos3_small", manifest
    assert len(pd.read_csv(result / "forecasts.csv")) > 0
    print("✓ RecursiveTabular 학습 및 HF Chronos-3 제로샷 추론 계약")


def test_added_autogluon_models(ws: Path):
    names = ["ag_per_step_tabular", "ag_per_step_tabular_cov", "ag_patch_tst", "ag_patch_tst_cov",
             "ag_tide", "ag_tide_cov", "ag_wavenet", "ag_wavenet_cov", "ag_dlinear",
             "ag_simple_feed_forward", "ag_ets", "ag_auto_arima", "ag_auto_ets", "ag_theta"]
    job = {"spec_version": "1.0", "job_id": "added_ag_train", "mode": "train",
           "dataset": "configs/datasets/sample_daily_demand.json", "model_registry_dir": "configs/models",
           "models": names, "allowed_status": ["candidate"]}
    (ws / "configs/jobs/added_ag_train.json").write_text(json.dumps(job), "utf-8")
    manifest = json.loads((run("configs/jobs/added_ag_train.json", str(ws)) / "manifest.json").read_text("utf-8"))
    assert all(v["status"] == "trained" for v in manifest["models"].values()), manifest["models"]

    job.update(job_id="added_ag_backtest", mode="backtest",
               models=["ag_seasonal_naive", "ag_per_step_tabular_cov", "ag_dlinear"],
               baseline_model="ag_seasonal_naive", allowed_status=["approved", "candidate"])
    (ws / "configs/jobs/added_ag_backtest.json").write_text(json.dumps(job), "utf-8")
    run_dir = run("configs/jobs/added_ag_backtest.json", str(ws))
    status = json.loads((run_dir / "manifest.json").read_text("utf-8"))["models"]
    assert all(v["status"] == "completed" for v in status.values()), status
    assert set(pd.read_csv(run_dir / "metrics.csv")["model_id"]) == set(job["models"])
    print("✓ AutoGluon 추가 14개 설정 학습·공변량 백테스트 계약")


def test_staged_training_and_full_fm_inference(ws: Path):
    train_job = {"spec_version": "1.0", "job_id": "staged_train", "mode": "train",
                 "dataset": "configs/datasets/sample_daily_demand.json", "model_registry_dir": "configs/models",
                 "models": ["ag_seasonal_naive", "ag_direct_tabular_cov", "hf_tirex2"],
                 "allowed_status": ["approved", "candidate"]}
    (ws / "configs/jobs/staged_train.json").write_text(json.dumps(train_job), "utf-8")
    train_dir = run("configs/jobs/staged_train.json", str(ws))
    trained = json.loads((train_dir / "trained_models.json").read_text("utf-8"))
    manifest = json.loads((train_dir / "manifest.json").read_text("utf-8"))
    assert set(trained) == {"ag_seasonal_naive", "ag_direct_tabular_cov"}
    assert manifest["models"]["hf_tirex2"]["status"] == "skipped_zero_shot"
    for model_id, rel in trained.items():
        record = json.loads((ws / rel / "training_manifest.json").read_text("utf-8"))
        assert record["plan"]["fit_end"] == "2025-06-29 00:00:00"
        assert record["plan"]["validation_rows"] > 0
        assert record["model_id"] == model_id

    job = {"spec_version": "1.0", "job_id": "staged_backtest", "mode": "backtest",
           "dataset": "configs/datasets/sample_daily_demand.json", "model_registry_dir": "configs/models",
           "models": ["ag_seasonal_naive", "ag_direct_tabular_cov", "hf_chronos2"],
           "baseline_model": "ag_seasonal_naive", "allowed_status": ["approved", "candidate"],
           "require_trained_models": True}
    (ws / "configs/jobs/staged_backtest.json").write_text(json.dumps(job), "utf-8")
    saved_file = os.path.relpath(train_dir / "trained_models.json", ws)
    out = run("configs/jobs/staged_backtest.json", str(ws), trained_models_file=saved_file)
    m = json.loads((out / "manifest.json").read_text("utf-8"))
    assert len(m["origins"]) == 25
    assert all(x["status"] == "completed" for x in m["models"].values()), m["models"]
    assert "fit" not in m["models"]["hf_chronos2"]
    fc = pd.read_csv(out / "forecasts.csv")
    assert {"p10", "p50", "p90"} <= set(fc)
    assert fc.groupby("model_id")["forecast_origin"].nunique().to_dict() == dict.fromkeys(job["models"], 25)

    fm_job = {"spec_version": "1.0", "job_id": "fm_only_backtest", "mode": "backtest",
              "dataset": job["dataset"], "model_registry_dir": "configs/models", "models": ["hf_chronos2"],
              "allowed_status": ["candidate"]}
    (ws / "configs/jobs/fm_only_backtest.json").write_text(json.dumps(fm_job), "utf-8")
    fm_out = run("configs/jobs/fm_only_backtest.json", str(ws))
    fm_manifest = json.loads((fm_out / "manifest.json").read_text("utf-8"))
    assert fm_manifest["models"]["hf_chronos2"]["status"] == "completed"
    assert len(fm_manifest["origins"]) == 25
    assert "mae_vs_baseline" not in pd.read_csv(fm_out / "metrics.csv")

    from engine.merge_runs import merge
    ml_job = {**job, "job_id": "ml_only_backtest", "models": ["ag_seasonal_naive", "ag_direct_tabular_cov"]}
    (ws / "configs/jobs/ml_only_backtest.json").write_text(json.dumps(ml_job), "utf-8")
    ml_out = run("configs/jobs/ml_only_backtest.json", str(ws), trained_models_file=saved_file)
    merged = merge([ml_out, fm_out], ws / job["dataset"], ws / "runs/combined_test", "ag_seasonal_naive")
    merged_metrics = pd.read_parquet(merged / "metrics_common.parquet")
    assert set(merged_metrics["model_id"]) == {"ag_seasonal_naive", "ag_direct_tabular_cov", "hf_chronos2"}
    assert merged_metrics["n"].nunique() == 1

    # Replacing a checkpoint must remove its old forecast rows and preserve every other model.
    replacement = ws / "runs/fm_replacement"
    replacement.mkdir()
    replacement_fc = pd.read_csv(fm_out / "forecasts.csv")
    replacement_fc["p50"] += 10
    replacement_fc["mean"] += 10
    replacement_fc.to_csv(replacement / "forecasts.csv", index=False)
    replacement_manifest = json.loads((fm_out / "manifest.json").read_text("utf-8"))
    replacement_manifest["models"]["hf_chronos2"]["spec_hash"] = "replacement-checkpoint"
    (replacement / "manifest.json").write_text(json.dumps(replacement_manifest), "utf-8")
    updated = merge([ml_out, fm_out, replacement], ws / job["dataset"],
                    ws / "runs/combined_replaced", "ag_seasonal_naive",
                    replace_models={"hf_chronos2"})
    updated_fc = pd.read_parquet(updated / "forecasts.parquet")
    assert updated_fc.groupby("model_id").size().to_dict() == pd.read_parquet(
        merged / "forecasts.parquet").groupby("model_id").size().to_dict()
    assert (abs(updated_fc.loc[updated_fc.model_id == "hf_chronos2", "p50"].to_numpy()
                - replacement_fc["p50"].to_numpy()) < 1e-9).all()
    assert json.loads((updated / "manifest.json").read_text("utf-8"))["models"]["hf_chronos2"]["spec_hash"] == "replacement-checkpoint"

    spec_path = ws / "configs/models/ag_direct_tabular_cov.json"
    spec = json.loads(spec_path.read_text("utf-8"))
    spec["version"] = "changed"
    spec_path.write_text(json.dumps(spec), "utf-8")
    out = run("configs/jobs/staged_backtest.json", str(ws), trained_models_file=saved_file)
    m = json.loads((out / "manifest.json").read_text("utf-8"))
    assert m["models"]["ag_direct_tabular_cov"]["status"] == "failed"
    assert "설정이 현재 JSON과 다름" in m["models"]["ag_direct_tabular_cov"]["error"]
    print("✓ train 산출물 재사용·FM 전체 test 추론·환경별 결과 병합·p10/p90 계약")


if __name__ == "__main__":
    test_spec_validation()
    ws = setup_workspace()
    try:
        test_backtest(ws)
        test_artifact_tamper(ws)
        test_train_then_predict(ws)
        test_hourly_minimal(ws)
        test_ml_and_zero_shot_fm(ws)
        test_added_autogluon_models(ws)
        test_staged_training_and_full_fm_inference(ws)
    finally:
        shutil.rmtree(ws, ignore_errors=True)
    print("모든 확인 통과")
