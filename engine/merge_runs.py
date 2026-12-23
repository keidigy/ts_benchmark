"""서로 다른 Python 환경에서 실행한 ML·FM 백테스트를 같은 관측치로 비교한다."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .adapters.base import ITEM
from .evaluate import relative_to_baseline, score
from .specs import DatasetSpec, canonical_hash, load_json


KEYS = ["forecast_origin", ITEM, "target_name", "target_time"]


def _forecasts(run_dir: Path) -> pd.DataFrame:
    parquet = run_dir / "forecasts.parquet"
    csv = run_dir / "forecasts.csv"
    if parquet.is_file():
        return pd.read_parquet(parquet)
    if csv.is_file():
        return pd.read_csv(csv, parse_dates=["forecast_origin", "target_time"])
    raise FileNotFoundError(f"예측 파일 없음: {run_dir}")


def merge(run_dirs: list[str | Path], dataset_path: str | Path, out_dir: str | Path,
          baseline_model: str | None = None, exclude_models: set[str] | None = None,
          replace_models: set[str] | None = None) -> Path:
    if len(run_dirs) < 2:
        raise ValueError("합칠 백테스트 결과가 최소 2개 필요")
    ds = DatasetSpec(load_json(dataset_path))
    excluded = exclude_models or set()
    replaceable = replace_models or set()
    manifests, frames, models = [], [], {}
    for path in map(Path, run_dirs):
        manifest = load_json(path / "manifest.json")
        if manifest.get("mode") != "backtest" or manifest.get("dataset_id") != ds.dataset_id:
            raise ValueError(f"{path}: 동일한 데이터셋의 backtest 결과가 아님")
        if manifest.get("dataset_spec_hash") != canonical_hash(ds.raw):
            raise ValueError(f"{path}: dataset JSON 해시가 다름")
        if manifests and (manifest.get("data_sha256") != manifests[0].get("data_sha256")
                          or manifest.get("origins") != manifests[0].get("origins")):
            raise ValueError(f"{path}: 데이터 해시 또는 예측 시점 목록이 다름")
        frame = _forecasts(path)
        frame = frame[~frame["model_id"].isin(excluded)].copy()
        predicted = set(frame["model_id"])
        unknown = predicted - set(manifest.get("models", {}))
        if unknown:
            raise ValueError(f"{path}: 실행 기록에 없는 예측 모델 {sorted(unknown)}")
        completed = {model: record for model, record in manifest.get("models", {}).items()
                     if model in predicted and record.get("status") in {"completed", "completed_with_failures"}}
        if predicted != set(completed):
            raise ValueError(f"{path}: 완료되지 않은 모델의 예측 포함 {sorted(predicted - set(completed))}")
        overlap = set(models) & set(completed)
        if overlap - replaceable:
            raise ValueError(f"{path}: 모델 ID 중복 {sorted(overlap)}")
        if overlap:
            # A later, explicitly selected rerun replaces only its own model rows.
            frames = [old[~old["model_id"].isin(overlap)].copy() for old in frames]
            for model_id in overlap:
                del models[model_id]
        models.update(completed)
        frame.insert(0, "source_run_id", frame["run_id"])
        frames.append(frame)
        manifests.append(manifest)
    fc = pd.concat(frames, ignore_index=True)
    if fc.duplicated(["model_id", *KEYS]).any():
        raise ValueError("모델·예측 시점·시계열·대상·시간이 중복됨")
    if baseline_model and baseline_model not in set(fc["model_id"]):
        raise ValueError(f"비교 기준 모델 예측 없음: {baseline_model}")
    scored = fc.dropna(subset=["actual"])
    if scored.empty:
        raise ValueError("실측과 짝지을 수 있는 예측이 없음")
    overall = score(scored, ds, ["model_id", "target_name"])
    if baseline_model:
        overall = relative_to_baseline(overall, baseline_model, ["target_name"])
    by_step = score(scored, ds, ["model_id", "target_name", "horizon_step"])
    compared = sorted(scored["model_id"].unique())
    shared = scored.groupby(KEYS)["model_id"].nunique()
    shared = shared[shared == len(compared)].index
    common = scored.set_index(KEYS).loc[shared].reset_index() if len(shared) else scored.iloc[0:0]
    if common.empty:
        raise ValueError("모든 성공 모델이 공통으로 예측한 관측치가 없음")
    common_metrics = score(common, ds, ["model_id", "target_name"])
    if baseline_model:
        common_metrics = relative_to_baseline(common_metrics, baseline_model, ["target_name"])
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("forecasts", fc), ("metrics", overall), ("metrics_by_step", by_step),
                        ("metrics_common", common_metrics)):
        frame.to_parquet(output / f"{name}.parquet", index=False)
    result = {"mode": "merged_backtest", "dataset_id": ds.dataset_id,
              "dataset_spec_hash": manifests[0]["dataset_spec_hash"],
              "data_sha256": manifests[0]["data_sha256"], "origins": manifests[0]["origins"],
              "source_runs": [str(Path(p)) for p in run_dirs], "excluded_models": sorted(excluded),
              "replaced_models": sorted(replaceable),
              "models": models,
              "baseline_model": baseline_model,
              "common_sample": {"models": compared, "rows_per_model": len(shared)},
              "metrics": overall.to_dict(orient="records"),
              "metrics_common": common_metrics.to_dict(orient="records")}
    (output / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), "utf-8")
    return output


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="동일한 평가에 사용한 dataset JSON")
    ap.add_argument("--runs", nargs="+", required=True, help="합칠 백테스트 결과 디렉터리 2개 이상")
    ap.add_argument("--out", required=True, help="병합 결과 디렉터리")
    ap.add_argument("--baseline-model")
    ap.add_argument("--exclude-models", nargs="*", default=[], help="이전 모델을 결과에서 제외하고 병합")
    ap.add_argument("--replace-models", nargs="*", default=[], help="뒤에 오는 재실행 결과로 동일 모델 ID 교체")
    args = ap.parse_args()
    print(merge(args.runs, args.dataset, args.out, args.baseline_model,
                set(args.exclude_models), set(args.replace_models)))


if __name__ == "__main__":
    main()
