"""병합 백테스트 Parquet을 React 대시보드용 정적 JSON으로 내보낸다."""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from engine.specs import DatasetSpec, canonical_hash, load_json


ROOT = Path(__file__).resolve().parents[1]
BASELINE = "ag_seasonal_naive"
EXPORT_VERSION = 6
TRAINING_DATA = load_json(ROOT / "configs/fm_training_data.json")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False), "utf-8")


def model_label(model_id: str, record: dict | None = None) -> str:
    names = {
        "chronos2": "Chronos-2", "chronos3_mini": "Chronos-3 mini", "chronos3_small": "Chronos-3 small",
        "t0_gamma": "t0-gamma", "timesfm3": "TimesFM 3", "timestral_209m": "Timestral 209M",
        "tirex2": "TiRex-2", "toto2": "Toto-2", "moirai2": "Moirai-2",
        "auto_arima": "AutoARIMA", "auto_ets": "AutoETS", "deepar": "DeepAR",
        "direct_tabular": "DirectTabular", "dlinear": "DLinear", "ets": "ETS",
        "patch_tst": "PatchTST", "per_step_tabular": "PerStepTabular",
        "recursive_tabular": "RecursiveTabular", "seasonal_naive": "SeasonalNaive",
        "simple_feed_forward": "SimpleFeedForward", "tft": "Temporal Fusion Transformer",
        "theta": "Theta", "tide": "TiDE", "wavenet": "WaveNet",
    }
    bare = model_id.removeprefix("hf_").removeprefix("ag_").removesuffix("_cov")
    label = names.get(bare, bare.replace("_", " ").title())
    if bare == "toto2" and record is not None:
        spec = model_spec_for_record(model_id, record)
        if spec:
            label += " 313M" if spec["artifact"]["repo_id"].endswith("313m") else " 22M"
    return label + (" + cov" if model_id.endswith("_cov") else "")


def safetensors_parameter_count(local_dir: Path) -> int | None:
    """Count stored FM weight elements from safetensors headers without loading tensors."""
    files = sorted(local_dir.glob("*.safetensors"))
    if not files:
        return None
    total = 0
    for path in files:
        with path.open("rb") as file:
            header_size = struct.unpack("<Q", file.read(8))[0]
            if header_size > 64 * 1024 * 1024:
                raise ValueError(f"safetensors 헤더가 너무 큼: {path}")
            header = json.loads(file.read(header_size))
        total += sum(math.prod(tensor["shape"]) for name, tensor in header.items()
                     if name != "__metadata__")
    return total


def model_spec_for_record(model_id: str, record: dict) -> dict | None:
    """Use the checkpoint spec recorded by the run, including archived specs."""
    for path in (ROOT / "configs/models" / f"{model_id}.json",
                 ROOT / "configs/archive/models" / f"{model_id}.json"):
        if path.is_file():
            spec = load_json(path)
            if canonical_hash(spec) == record.get("spec_hash"):
                return spec
    return None


def model_parameter_count(model_id: str, record: dict, cache: dict[str, int | None]) -> int | None:
    if not model_id.startswith("hf_"):
        return None
    spec = model_spec_for_record(model_id, record)
    if spec is None:
        return None
    relative_dir = spec.get("artifact", {}).get("local_dir")
    if not relative_dir:
        return None
    local_dir = ROOT / relative_dir
    key = str(local_dir)
    if key not in cache:
        cache[key] = safetensors_parameter_count(local_dir)
    return cache[key]


def fm_training_info(model_id: str, record: dict) -> dict | None:
    if not model_id.startswith("hf_"):
        return None
    spec = model_spec_for_record(model_id, record)
    if spec is None:
        return None
    repo_id = spec.get("artifact", {}).get("repo_id")
    return TRAINING_DATA.get(repo_id, {"through": None, "note": "학습 데이터의 마지막 시점이 확인되지 않았습니다.",
                                       "source": f"https://huggingface.co/{repo_id}" if repo_id else None})


def training_mase_scales(ds: DatasetSpec) -> dict[str, float | None]:
    """Seasonal naive MAE from the dataset's train split only, per series/target."""
    source = ROOT / ds.raw["source"]["path"]
    columns = [ds.schema["timestamp_column"], *ds.series_id_columns, *ds.targets]
    if ds.raw["source"]["format"] == "csv":
        frame = pd.read_csv(source, usecols=columns, encoding=ds.raw["source"].get("encoding", "utf-8"))
    else:
        frame = pd.read_parquet(source, columns=columns)
    timestamp = pd.to_datetime(frame[ds.schema["timestamp_column"]])
    if timestamp.dt.tz is not None:
        timestamp = timestamp.dt.tz_convert(ds.timezone).dt.tz_localize(None)
    train_start, train_end = ds.split("train")
    frame = frame.loc[timestamp.between(train_start, train_end)].copy()
    frame["_timestamp"] = timestamp.loc[frame.index]
    frame["_item_id"] = (frame[ds.series_id_columns].astype(str).agg("|".join, axis=1)
                         if ds.series_id_columns else "__all__")
    period = int(ds.seasonal_period or 1)
    train_grid = pd.date_range(train_start, train_end, freq=ds.freq)
    result: dict[str, float | None] = {}
    for item_id, group in frame.groupby("_item_id", sort=True):
        group = group.set_index("_timestamp").sort_index().reindex(train_grid)
        for target in ds.targets:
            values = pd.to_numeric(group[target], errors="coerce")
            scale = values.diff(period).abs().mean()
            result[f"{item_id}::{target}"] = float(scale) if pd.notna(scale) and scale > 0 else None
    return result


def quantile_crps(actual: np.ndarray, quantiles: np.ndarray, levels: list[float]) -> np.ndarray:
    """Approximate CRPS by trapezoidal integration of pinball loss over quantiles.

    Outside the available grid, hold the nearest forecast quantile constant.
    """
    qs = np.asarray([0.0, *levels, 1.0])
    forecast = np.column_stack((quantiles[:, 0], quantiles, quantiles[:, -1]))
    error = actual[:, None] - forecast
    loss = np.maximum(qs * error, (qs - 1) * error)
    return np.sum(np.diff(qs) * (loss[:, :-1] + loss[:, 1:]), axis=1)


def export(dataset_path: Path, run_dir: Path, public_dir: Path) -> Path:
    ds = DatasetSpec(load_json(dataset_path), dataset_path)
    manifest = load_json(run_dir / "manifest.json")
    if manifest["mode"] != "merged_backtest" or manifest["dataset_id"] != ds.dataset_id:
        raise ValueError("같은 데이터셋의 병합 백테스트 결과가 필요합니다")
    if manifest["dataset_spec_hash"] != canonical_hash(ds.raw):
        raise ValueError("병합 결과와 데이터셋 JSON의 해시가 다릅니다")
    if BASELINE not in manifest["models"]:
        raise ValueError(f"기준 모델 {BASELINE}이 없습니다")
    fc = pd.read_parquet(run_dir / "forecasts.parquet")
    fc = fc.sort_values(["item_id", "target_name", "target_time", "model_id"]).copy()
    if fc.duplicated(["item_id", "target_name", "target_time", "model_id"]).any():
        raise ValueError("대시보드 입력에 모델별 중복 예측 시각이 있습니다")
    fc["date"] = fc["target_time"].dt.strftime("%Y-%m-%d")
    fc["month"] = fc["target_time"].dt.strftime("%Y-%m")
    fc["series_key"] = fc["item_id"].astype(str) + "::" + fc["target_name"].astype(str)
    fc["abs_error"] = (fc["actual"] - fc["p50"]).abs()
    fc["squared_error"] = (fc["actual"] - fc["p50"]) ** 2
    smape_denominator = fc["actual"].abs() + fc["p50"].abs()
    fc["smape"] = np.where(smape_denominator > 0, 2 * fc["abs_error"] / smape_denominator, 0.0)
    fc["pinball"] = sum(np.maximum(q * (fc["actual"] - fc[f"p{int(q*100)}"]),
                                    (q - 1) * (fc["actual"] - fc[f"p{int(q*100)}"]))
                        for q in ds.quantile_levels) / len(ds.quantile_levels)
    fc["crps"] = quantile_crps(fc["actual"].to_numpy(dtype=float),
                               fc[[f"p{int(q*100)}" for q in ds.quantile_levels]].to_numpy(dtype=float),
                               ds.quantile_levels)
    lo, hi = ("p10", "p90") if {"p10", "p90"} <= set(fc.columns) else (
        f"p{int(min(ds.quantile_levels)*100)}", f"p{int(max(ds.quantile_levels)*100)}")
    fc["interval_hit"] = ((fc["actual"] >= fc[lo]) & (fc["actual"] <= fc[hi])).astype(int)
    available_bands = {name: {f"p{low}", f"p{high}"} <= set(fc.columns)
                       for name, low, high in (("33", 33, 66), ("90", 5, 95))}
    for name, low, high in (("33", 33, 66), ("90", 5, 95)):
        if available_bands[name]:
            fc[f"coverage{name}_hit"] = ((fc["actual"] >= fc[f"p{low}"])
                                         & (fc["actual"] <= fc[f"p{high}"])).astype(int)

    mase_scales = training_mase_scales(ds)
    models = []
    parameter_cache: dict[str, int | None] = {}
    for model_id in sorted(manifest["models"]):
        record = manifest["models"][model_id]
        if record["status"] != "completed":
            raise ValueError(f"완료되지 않은 모델: {model_id}")
        models.append({"id": model_id, "label": model_label(model_id, record),
                       "family": "FM" if model_id.startswith("hf_") else ("Naive" if model_id == BASELINE else "ML"),
                       "covariates": model_id.endswith("_cov"), "version": record.get("version", ""),
                       "parameterCount": model_parameter_count(model_id, record, parameter_cache),
                       "trainingData": fm_training_info(model_id, record),
                       "quantileGeneration": record.get("quantile_generation", "unknown")})

    aggregates = dict(
        absSum=("abs_error", "sum"), squaredSum=("squared_error", "sum"),
        smapeSum=("smape", "sum"), pinballSum=("pinball", "sum"), crpsSum=("crps", "sum"),
        intervalHits=("interval_hit", "sum"), n=("abs_error", "count"))
    for name in ("33", "90"):
        if available_bands[name]:
            aggregates[f"coverage{name}Hits"] = (f"coverage{name}_hit", "sum")
    daily = fc.groupby(["series_key", "date", "model_id"], sort=True).agg(**aggregates).reset_index()
    actual_daily = fc[fc.model_id == BASELINE].groupby(["series_key", "date"], sort=True).agg(
        actualMean=("actual", "mean"), expected=("actual", "count")).reset_index()
    series = []
    for key, group in fc.groupby("series_key", sort=True):
        item = str(group.item_id.iloc[0])
        target = str(group.target_name.iloc[0])
        dates_frame = actual_daily[actual_daily.series_key == key].sort_values("date")
        dates = dates_frame.date.tolist()
        by_model = {}
        for model in models:
            rows = daily[(daily.series_key == key) & (daily.model_id == model["id"])].set_index("date").reindex(dates)
            by_model[model["id"]] = {
                "absSum": rows.absSum.fillna(0).tolist(),
                "squaredSum": rows.squaredSum.fillna(0).tolist(),
                "smapeSum": rows.smapeSum.fillna(0).tolist(),
                "pinballSum": rows.pinballSum.fillna(0).tolist(),
                "crpsSum": rows.crpsSum.fillna(0).tolist(),
                "intervalHits": rows.intervalHits.fillna(0).astype(int).tolist(),
                "n": rows.n.fillna(0).astype(int).tolist(),
            }
            for name in ("33", "90"):
                if available_bands[name]:
                    by_model[model["id"]][f"coverage{name}Hits"] = rows[f"coverage{name}Hits"].fillna(0).astype(int).tolist()
        series.append({"key": key, "itemId": item, "target": target, "dates": dates,
                       "maseScale": mase_scales.get(key),
                       "actualMean": dates_frame.actualMean.round(3).tolist(),
                       "expected": dates_frame.expected.astype(int).tolist(), "models": by_model})

    output = public_dir / "data" / ds.dataset_id
    for month, month_fc in fc.groupby("month", sort=True):
        chunks = {}
        for key, group in month_fc.groupby("series_key", sort=True):
            actual = group[group.model_id == BASELINE].sort_values("target_time")
            times = actual.target_time.dt.strftime("%Y-%m-%dT%H:%M:%S").tolist()
            predictions = {}
            bands = {}
            for model in models:
                rows = group[group.model_id == model["id"]].set_index("target_time").reindex(actual.target_time)
                predictions[model["id"]] = [None if pd.isna(v) else round(float(v), 3) for v in rows.p50]
                if all(available_bands.values()):
                    bands[model["id"]] = {name: [None if pd.isna(v) else round(float(v), 3) for v in rows[name]]
                                          for name in ("p5", "p33", "p66", "p95")}
            chunks[key] = {"times": times, "actual": actual.actual.round(3).tolist(),
                           "predictions": predictions, "bands": bands}
        write_json(output / "months" / f"{month}.json", {"month": month, "series": chunks})

    summary = {
        "dataset": {"id": ds.dataset_id, "label": ds.dataset_id.replace("epf_", "EPF ").upper(),
                    "description": ds.raw.get("description", ""), "frequency": ds.freq,
                    "timezone": ds.schema.get("timezone", ""), "testStart": series[0]["dates"][0],
                    "testEnd": series[0]["dates"][-1], "datasetHash": manifest["dataset_spec_hash"],
                    "dataHash": manifest["data_sha256"], "gateAligned": False,
                    "note": ds.raw.get("benchmark", {}).get("publication_note", "")},
        "baseline": BASELINE, "models": models, "series": series,
        "availableBands": [name for name in ("33", "90") if available_bands[name]],
        "runId": run_dir.parent.name if run_dir.name == "combined" else run_dir.name,
        "months": sorted(fc.month.unique().tolist()),
    }
    write_json(output / "summary.json", summary)

    index_path = public_dir / "data" / "index.json"
    index = load_json(index_path) if index_path.is_file() else {"datasets": []}
    entry = {"id": ds.dataset_id, "label": summary["dataset"]["label"],
             "description": summary["dataset"]["description"], "testStart": summary["dataset"]["testStart"],
             "testEnd": summary["dataset"]["testEnd"], "models": len(models), "series": len(series),
             "lookbackSteps": ds.backtest["max_context_steps"]}
    index["datasets"] = sorted([v for v in index["datasets"] if v["id"] != ds.dataset_id] + [entry],
                                key=lambda v: v["id"])
    write_json(index_path, index)

    # 같은 정의의 전체 기간 MAE가 엔진 지표와 일치해야 한다.
    source_metrics = pd.read_parquet(run_dir / "metrics_common.parquet").set_index("model_id")
    if len(series) == 1:
        item = series[0]
        for model in models:
            values = item["models"][model["id"]]
            mae = sum(values["absSum"]) / sum(values["n"])
            if not np.isclose(mae, source_metrics.loc[model["id"], "mae"], atol=1e-9):
                raise ValueError(f"{model['id']}: 익스포트 MAE가 엔진 지표와 다릅니다")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--public-dir", default="dashboard/public")
    args = parser.parse_args()
    print(export(ROOT / args.dataset, ROOT / args.run, ROOT / args.public_dir))


if __name__ == "__main__":
    main()
