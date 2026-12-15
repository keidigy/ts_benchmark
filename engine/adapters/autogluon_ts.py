"""AutoGluon TimeSeries 어댑터 (Naive·SeasonalNaive·DirectTabular 등 학습형 모델 공통).

- 학습: train.start ~ validation.end 데이터로 fit. validation 구간은 AutoGluon의 검증 창
  (num_val_windows × horizon)으로 바꿔 넘긴다. refit_full=true면 검증 후 전체 구간으로 재학습.
- 추론: 엔진이 준 컨텍스트 끝(=예측 시점)부터 horizon만큼 예측.
- target이 여러 개면 target별로 예측기를 따로 만든다 (AutoGluon은 단일 target).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from ..data import Slice
from .base import ITEM, TS, ForecastAdapter, rename_quantile_columns


def _safe(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]", "_", name)


class AutoGluonTSAdapter(ForecastAdapter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.predictors: dict[str, Any] = {}

    # ---- 내부 변환 --------------------------------------------------------
    def _tsdf(self, frame: pd.DataFrame, target: str, static: pd.DataFrame | None):
        from autogluon.timeseries import TimeSeriesDataFrame

        # 다른 target 컬럼을 넣으면 AutoGluon이 과거 공변량으로 해석하므로 선언된 컬럼만 넘긴다
        cols = [ITEM, TS, target, *self.known, *self.past]
        tsdf = TimeSeriesDataFrame.from_data_frame(frame[cols], id_column=ITEM, timestamp_column=TS)
        if self.static_cols and static is not None:
            items = frame[ITEM].unique()
            tsdf.static_features = static.loc[static.index.isin(items), self.static_cols]
        return tsdf

    def _validation_windows(self) -> tuple[int, int, dict[str, Any]]:
        h = self.ds.horizon
        val = self.ds.split("validation")
        if not val:
            return 1, h, {"validation": "미지정: 학습 구간 마지막 horizon을 검증에 사용"}
        steps = self.ds.steps_between(*val)
        n = max(1, (steps - h) // h + 1)
        cap = self.spec.get("train", {}).get("max_val_windows")
        if cap is not None:
            n = min(n, int(cap))
        unused = steps - n * h
        info = {"validation_steps": steps, "num_val_windows": n, "val_step_size": h}
        if unused:
            info["note"] = f"검증 구간 앞쪽 {unused}스텝은 검증 창에 들지 않고 학습에만 쓰임"
        return n, h, info

    # ---- 학습 / 로드 / 추론 -----------------------------------------------
    def fit(self, train_df, static, out_dir: Path) -> dict[str, Any]:
        from autogluon.timeseries import TimeSeriesPredictor

        tr, rt = self.spec["train"], self.spec.get("runtime", {})
        n_windows, step, info = self._validation_windows()
        out_dir.mkdir(parents=True, exist_ok=True)
        for target in self.ds.targets:
            predictor = TimeSeriesPredictor(
                target=target,
                prediction_length=self.ds.horizon,
                freq=self.ds.freq,
                known_covariates_names=self.known or None,
                eval_metric=tr.get("eval_metric", "WQL"),
                eval_metric_seasonal_period=self.ds.seasonal_period,
                quantile_levels=self.ds.quantile_levels,
                path=str(out_dir / _safe(target)),
            )
            predictor.fit(
                self._tsdf(train_df, target, static),
                hyperparameters=tr["hyperparameters"],      # 모델을 명시 → 프리셋의 파운데이션 모델 자동 다운로드 방지
                enable_ensemble=tr.get("enable_ensemble", False),
                num_val_windows=n_windows,
                val_step_size=step,
                refit_full=tr.get("refit_full", False),
                time_limit=rt.get("time_limit_sec"),
                random_seed=rt.get("random_seed", 123),
            )
            predictor.leaderboard().to_csv(out_dir / f"leaderboard_{_safe(target)}.csv", index=False)
            self.predictors[target] = predictor
        return info

    def load(self, trained_dir: Path | None = None) -> None:
        if trained_dir is None:
            return  # 백테스트에서는 fit()이 예측기를 만든다
        from autogluon.timeseries import TimeSeriesPredictor

        for target in self.ds.targets:
            self.predictors[target] = TimeSeriesPredictor.load(str(Path(trained_dir) / _safe(target)))

    def predict(self, sl: Slice, static) -> pd.DataFrame:
        from autogluon.timeseries import TimeSeriesDataFrame

        model_name = (self.spec.get("predict") or {}).get("model_name")
        known = None
        if self.known:
            known = TimeSeriesDataFrame.from_data_frame(
                sl.future_known[[ITEM, TS, *self.known]], id_column=ITEM, timestamp_column=TS)
        outs = []
        for target in self.ds.targets:
            pred = self.predictors[target].predict(
                self._tsdf(sl.context, target, static), known_covariates=known, model=model_name)
            df = pd.DataFrame(pred).reset_index()          # item_id, timestamp, mean, '0.1', ...
            df = rename_quantile_columns(df, self.ds.quantile_levels)
            df = df.rename(columns={TS: "target_time"})
            df["target_name"] = target
            outs.append(df)
        return pd.concat(outs, ignore_index=True)
