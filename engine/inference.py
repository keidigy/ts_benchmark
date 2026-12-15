"""ML·FM이 동일한 시점 분할 및 분위수 품질 게이트로 추론하는 경로."""
from __future__ import annotations

import pandas as pd

from .data import Prepared, Slice, slice_at
from .evaluate import quality_gate
from .specs import DatasetSpec


def infer_origin(adapter, prepared: Prepared, ds: DatasetSpec, origin: pd.Timestamp,
                 trained_items: list[str] | None = None) -> tuple[pd.DataFrame, Slice, list[str]]:
    sl = slice_at(prepared, ds, origin, ds.backtest.get("max_context_steps"),
                  require_future_known=bool(adapter.known), eligible_items=trained_items)
    if sl.context.empty:
        return pd.DataFrame(), sl, ["예측 가능한 시계열 없음"]
    pred, errors = quality_gate(adapter.predict(sl, prepared.static), sl, ds)
    return pred, sl, errors
