"""로컬 Hugging Face 가중치를 쓰는 배열형 제로샷 FM의 공통 입출력 계약."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import Slice
from .base import ITEM, TS, ForecastAdapter, qcol

DECILES = tuple(round(i / 10, 1) for i in range(1, 10))


def project_quantile(values: np.ndarray, levels: tuple[float, ...], requested: float) -> np.ndarray:
    """Project a fixed quantile grid onto a requested level without using actuals.

    Interpolate within the grid and linearly extend its two outer segments at
    the tails. Fixed-decile models cannot directly emit p05 or p95; callers
    record this approximation in the model manifest.
    """
    if len(levels) < 2:
        raise ValueError("분위수 투영에는 최소 두 개의 원래 분위수가 필요")
    exact = next((index for index, level in enumerate(levels) if abs(level - requested) < 1e-8), None)
    if exact is not None:
        return values[..., exact]
    right = int(np.searchsorted(levels, requested))
    right = max(1, min(right, len(levels) - 1))
    left = right - 1
    fraction = (requested - levels[left]) / (levels[right] - levels[left])
    return values[..., left] + fraction * (values[..., right] - values[..., left])


def array(value) -> np.ndarray:
    """NumPy·PyTorch·MLX 결과를 CPU NumPy로 변환한다."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value)


def matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray | None:
    if not columns:
        return None
    values = frame[columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32).T
    return values


class ArrayFMAdapter(ForecastAdapter):
    native_quantiles: tuple[float, ...] | None = DECILES

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = None

    def local_dir(self) -> Path:
        if os.environ.get("HF_HUB_OFFLINE") != "1":
            raise RuntimeError("HF_HUB_OFFLINE=1 필요")
        path = self.base_dir / self.spec["artifact"]["local_dir"]
        if not path.is_dir():
            raise FileNotFoundError(f"로컬 모델 디렉터리 없음: {path}")
        return path

    def fit(self, train_df, static, out_dir: Path):
        raise RuntimeError("Hugging Face FM은 제로샷 추론만 지원")

    def forecast_array(self, targets: np.ndarray, past: np.ndarray | None,
                       known: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None, tuple[float, ...]]:
        """(V,H,Q), (V,H) 또는 None, 반환 분위수 수준을 돌려준다."""
        raise NotImplementedError

    def predict(self, sl: Slice, static) -> pd.DataFrame:
        cap = [v for v in (self.spec.get("predict", {}).get("max_context_steps"),
                           self.spec["capabilities"].get("max_context_steps")) if v]
        context = sl.context.sort_values([ITEM, TS])
        if cap:
            context = context.groupby(ITEM, group_keys=False).tail(min(cap))
        rows = []
        for item, g in context.groupby(ITEM, sort=True):
            g = g.sort_values(TS)
            future = None
            if self.known:
                future = sl.future_known[sl.future_known[ITEM] == item].sort_values(TS)
                if len(future) != self.ds.horizon:
                    raise ValueError(f"{item}: 미래 공변량 길이 오류")
            groups = [self.ds.targets] if self.spec["capabilities"].get("multivariate_targets") else [[t] for t in self.ds.targets]
            for target_cols in groups:
                targets = matrix(g, target_cols)
                past = matrix(g, self.past)
                known = None
                if self.known:
                    known = np.concatenate([matrix(g, self.known), matrix(future, self.known)], axis=1)
                quantiles, point, levels = self.forecast_array(targets, past, known)
                quantiles = array(quantiles)
                point = None if point is None else array(point)
                expected = (len(target_cols), self.ds.horizon, len(levels))
                if quantiles.shape != expected:
                    raise ValueError(f"FM 예측 텐서 형태 {quantiles.shape} ≠ {expected}")
                for vi, target in enumerate(target_cols):
                    for step in range(self.ds.horizon):
                        row = {ITEM: item, "target_name": target,
                               "target_time": sl.origin + (step + 1) * self.ds.offset}
                        values = {}
                        for q in self.ds.quantile_levels:
                            values[q] = float(project_quantile(quantiles[vi, step], levels, q))
                            row[qcol(q)] = values[q]
                        row["mean"] = float(point[vi, step]) if point is not None else values.get(0.5, float(np.median(quantiles[vi, step])))
                        rows.append(row)
        return pd.DataFrame(rows)
