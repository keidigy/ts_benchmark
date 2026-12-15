"""AutoGluon·Chronos 없이 엔진 배선을 검증하기 위한 가짜 모듈.

공식 문서의 입출력 형식만 흉내 낸다:
- AutoGluon predict(): index=(item_id, timestamp), 컬럼 'mean', '0.1', ... (str(분위수))
- Chronos-2 predict_df(): id/timestamp 컬럼, 'target_name', 'predictions', '0.1', ...
실제 정확도·내부 동작 검증용이 아니다. 실제 검증은 대상 서버에 실 패키지를 설치한 뒤 수행한다.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

CALLS: dict[str, list] = {"ag_predict": [], "chronos_predict": []}
_SAVED: dict[str, object] = {}


class TimeSeriesDataFrame(pd.DataFrame):
    _metadata = ["static_features"]

    @property
    def _constructor(self):
        return TimeSeriesDataFrame

    @classmethod
    def from_data_frame(cls, df, id_column="item_id", timestamp_column="timestamp"):
        d = df.rename(columns={id_column: "item_id", timestamp_column: "timestamp"})
        obj = cls(d.set_index(["item_id", "timestamp"]).sort_index())
        obj.static_features = None
        return obj


class TimeSeriesPredictor:
    def __init__(self, target="target", known_covariates_names=None, prediction_length=1, freq=None,
                 eval_metric=None, eval_metric_seasonal_period=None, path=None, quantile_levels=None, **kw):
        self.target, self.known = target, list(known_covariates_names or [])
        self.h, self.freq, self.path = prediction_length, freq, path
        self.q = list(quantile_levels or [0.1, 0.5, 0.9])
        self.fit_args: dict = {}

    def fit(self, train_data, **kw):
        assert isinstance(train_data, TimeSeriesDataFrame)
        assert self.target in train_data.columns
        for k in self.known:
            assert k in train_data.columns, f"학습 데이터에 known covariate {k} 없음"
        self.fit_args = kw
        self.train_end = train_data.index.get_level_values("timestamp").max()
        Path(self.path).mkdir(parents=True, exist_ok=True)
        (Path(self.path) / "predictor.marker").write_text("fake")
        _SAVED[str(Path(self.path).resolve())] = self
        return self

    @classmethod
    def load(cls, path):
        return _SAVED[str(Path(path).resolve())]

    def leaderboard(self, data=None):
        return pd.DataFrame({"model": list(self.fit_args.get("hyperparameters", {"?": {}}).keys()), "score_val": [-1.0]})

    def predict(self, data, known_covariates=None, model=None):
        off = pd.tseries.frequencies.to_offset(self.freq)
        if self.known:
            assert known_covariates is not None, "known covariates 누락"
        rows = []
        for item, g in data.groupby(level="item_id"):
            g = g.droplevel("item_id")
            last_t, y = g.index.max(), g[self.target].astype(float)
            future = pd.date_range(last_t + off, periods=self.h, freq=self.freq)
            if self.known:
                kc = known_covariates.xs(item, level="item_id")
                assert list(kc.index) == list(future), "known covariates 시각이 예측 구간과 다름"
            sd = float(y.diff().std() or 1.0)
            for k, t in enumerate(future, 1):
                row = {"item_id": item, "timestamp": t, "mean": float(y.iloc[-1])}
                for q in self.q:
                    from statistics import NormalDist
                    row[str(q)] = row["mean"] + NormalDist().inv_cdf(q) * sd * np.sqrt(k)
                rows.append(row)
        CALLS["ag_predict"].append({"context_end": data.index.get_level_values("timestamp").max()})
        return TimeSeriesDataFrame(pd.DataFrame(rows).set_index(["item_id", "timestamp"]))


class Chronos2Pipeline:
    @classmethod
    def from_pretrained(cls, path, device_map="cpu"):
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        assert Path(path).is_dir(), "로컬 디렉터리에서만 로드해야 함"
        return cls()

    def predict_df(self, df, future_df=None, prediction_length=1, quantile_levels=(0.1, 0.5, 0.9),
                   id_column="item_id", timestamp_column="timestamp", target="target"):
        targets = [target] if isinstance(target, str) else list(target)
        if future_df is not None:
            assert set(future_df.columns) <= set(df.columns), "future_df에만 있는 컬럼"
            assert not set(targets) & set(future_df.columns), "future_df에 target 포함"
        rows = []
        for item, g in df.groupby(id_column):
            g = g.sort_values(timestamp_column)
            ts = pd.DatetimeIndex(g[timestamp_column])
            step = ts[-1] - ts[-2]
            future = [ts[-1] + step * k for k in range(1, prediction_length + 1)]
            if future_df is not None:
                f = future_df[future_df[id_column] == item]
                assert list(f[timestamp_column]) == future
            for t_name in targets:
                y = g[t_name].astype(float)
                for k, t in enumerate(future, 1):
                    r = {id_column: item, timestamp_column: t, "target_name": t_name, "predictions": float(y.iloc[-7:].mean())}
                    for q in quantile_levels:
                        r[str(q)] = r["predictions"] + (q - 0.5) * 4 * float(y.std()) * 0.5
                    rows.append(r)
        CALLS["chronos_predict"].append({"context_end": df[timestamp_column].max(), "targets": targets})
        return pd.DataFrame(rows)


class Chronos3Pipeline(Chronos2Pipeline):
    pass


def install() -> None:
    ag = types.ModuleType("autogluon")
    ag_ts = types.ModuleType("autogluon.timeseries")
    ag_ts.TimeSeriesDataFrame, ag_ts.TimeSeriesPredictor = TimeSeriesDataFrame, TimeSeriesPredictor
    ag.timeseries = ag_ts
    ch = types.ModuleType("chronos")
    ch.Chronos2Pipeline = Chronos2Pipeline
    ch.Chronos3Pipeline = Chronos3Pipeline
    sys.modules.update({"autogluon": ag, "autogluon.timeseries": ag_ts, "chronos": ch})
