"""예측 품질 게이트와 평가 지표 (MAE, Pinball loss, 구간 포함률)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .adapters.base import ITEM, qcol
from .data import Slice
from .specs import DatasetSpec


def quality_gate(pred: pd.DataFrame, sl: Slice, ds: DatasetSpec) -> tuple[pd.DataFrame, list[str]]:
    """오류가 하나라도 있으면 해당 시점 결과를 게시하지 않는다. 음수 불가 target은 0으로 자르고 기록한다."""
    errors, qs = [], [qcol(q) for q in ds.quantile_levels]
    need = {"item_id", "target_name", "target_time", "mean", *qs}
    if need - set(pred.columns):
        return pred, [f"필수 컬럼 누락: {sorted(need - set(pred.columns))}"]

    expected_times = set(pd.date_range(sl.origin + ds.offset, periods=ds.horizon, freq=ds.freq))
    items = set(sl.context[ITEM])
    expected_pairs = {(item, target) for item in items for target in ds.targets}
    got_pairs = set(zip(pred[ITEM], pred["target_name"]))
    if got_pairs != expected_pairs:
        errors.append(f"예측 대상 누락/초과: 누락 {sorted(expected_pairs - got_pairs)[:3]}, 초과 {sorted(got_pairs - expected_pairs)[:3]}")
    for (item, target), g in pred.groupby([ITEM, "target_name"]):
        if set(g["target_time"]) != expected_times or len(g) != ds.horizon:
            errors.append(f"{item}/{target}: 예측 시각이 예측 구간과 다름")
    got = set(pred[ITEM])
    if got != items:
        errors.append(f"예측 누락/초과 시계열: 누락 {sorted(items - got)[:3]}, 초과 {sorted(got - items)[:3]}")

    vals = pred[["mean", *qs]].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        errors.append("NaN 또는 무한대 예측값")
    pred = pred.copy()
    # 일부 확률 예측기는 분위수를 독립적으로 산출해 드물게 순서가 뒤집힌다.
    # 행별 단조 재배열은 실측값을 사용하지 않으며, 보정한 행 수를 실행 기록에 남긴다.
    if len(qs) > 1 and np.isfinite(vals).all():
        quantiles = pred[qs].to_numpy(dtype=float)
        crossed = (np.diff(quantiles, axis=1) < -1e-9).any(axis=1)
        if crossed.any():
            pred.loc[:, qs] = np.sort(quantiles, axis=1)
            pred.attrs["quantile_rearranged_rows"] = int(crossed.sum())
    for t in ds.targets:
        if ds.target_meta(t).get("non_negative"):
            m = pred["target_name"] == t
            neg = int((pred.loc[m, ["mean", *qs]] < 0).sum().sum())
            if neg:
                pred.loc[m, ["mean", *qs]] = pred.loc[m, ["mean", *qs]].clip(lower=0)
                pred.attrs.setdefault("notes", []).append(f"{t}: 음수 예측 {neg}개를 0으로 보정")
    return pred, errors


def score(fc: pd.DataFrame, ds: DatasetSpec, by: list[str]) -> pd.DataFrame:
    """fc: 예측 + actual 컬럼. 점 예측은 p50(없으면 mean)."""
    qs = ds.quantile_levels
    point = qcol(0.5) if 0.5 in qs else "mean"
    df = fc.copy()
    err = df["actual"] - df[point]
    df["_abs"] = err.abs()
    pin_cols = []
    for q in qs:
        d = df["actual"] - df[qcol(q)]
        df[f"_pin{q}"] = np.maximum(q * d, (q - 1) * d)
        pin_cols.append(f"_pin{q}")
    lo, hi = ("p10", "p90") if {0.1, 0.9} <= set(qs) else (qcol(min(qs)), qcol(max(qs)))
    df["_cover"] = (df["actual"] >= df[lo]) & (df["actual"] <= df[hi])
    for name, low, high in (("33", 0.33, 0.66), ("90", 0.05, 0.95)):
        if {low, high} <= set(qs):
            df[f"_cover{name}"] = (df["actual"] >= df[qcol(low)]) & (df["actual"] <= df[qcol(high)])
    g = df.groupby(by)
    out = pd.DataFrame({
        "n": g.size(),
        "mae": g["_abs"].mean(),
        "mean_pinball": g[pin_cols].mean().mean(axis=1),
        "interval_coverage": g["_cover"].mean(),
    })
    out["interval_nominal"] = round(float(hi[1:]) / 100 - float(lo[1:]) / 100, 6)
    for name, nominal in (("33", 0.33), ("90", 0.90)):
        if f"_cover{name}" in df:
            out[f"coverage_{name}"] = g[f"_cover{name}"].mean()
            out[f"coverage_dev_{name}"] = (out[f"coverage_{name}"] - nominal).abs()
    return out.reset_index()


def relative_to_baseline(metrics: pd.DataFrame, baseline: str, keys: list[str]) -> pd.DataFrame:
    base = metrics[metrics["model_id"] == baseline][[*keys, "mae", "mean_pinball"]] \
        .rename(columns={"mae": "_mae_base", "mean_pinball": "_pin_base"})
    m = metrics.merge(base, on=keys, how="left")
    m["mae_vs_baseline"] = m["mae"] / m["_mae_base"]
    m["pinball_vs_baseline"] = m["mean_pinball"] / m["_pin_base"]
    return m.drop(columns=["_mae_base", "_pin_base"])
