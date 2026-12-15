"""데이터 적재·검증·시점 분할. 모든 모델이 같은 컨텍스트와 같은 예측 시점을 쓰도록 여기서만 자른다."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .specs import DatasetSpec, SpecError, file_sha256

ITEM, TS = "item_id", "timestamp"


@dataclass
class Prepared:
    frame: pd.DataFrame                  # item_id, timestamp, targets, known_future, past_only
    static: pd.DataFrame | None          # index=item_id, static 컬럼
    id_map: pd.DataFrame                 # item_id ↔ 원본 시계열 ID 컬럼
    last_observed: pd.Series             # item_id별 마지막 실측 시각
    report: dict = field(default_factory=dict)
    target_fill_limit: int = 0
    mask_outliers: bool = False


@dataclass
class Slice:
    origin: pd.Timestamp
    context: pd.DataFrame
    future_known: pd.DataFrame | None
    skipped: dict[str, str]


def load_and_prepare(ds: DatasetSpec, base_dir: str | Path, processed_path: Path | None = None) -> Prepared:
    sc, q = ds.schema, ds.quality.copy()
    if processed_path is not None:
        q.update(missing_timestamp_policy="error", missing_target_policy="keep", missing_covariate_policy="keep")
    path = processed_path or Path(base_dir) / ds.raw["source"]["path"]
    expected_sha256 = None if processed_path is not None else ds.raw["source"].get("sha256")
    if expected_sha256 and file_sha256(path) != expected_sha256:
        raise SpecError(ds.dataset_id, [f"원본 데이터 SHA-256 불일치: {path}"])
    if processed_path is None and ds.raw["source"]["format"] == "csv":
        raw = pd.read_csv(path, encoding=ds.raw["source"].get("encoding", "utf-8"))
    else:
        raw = pd.read_parquet(path)

    tcol, ids = sc["timestamp_column"], ds.series_id_columns
    needed = [tcol, *ids, *ds.targets, *ds.known_future, *ds.past_only, *ds.static]
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise SpecError(ds.dataset_id, [f"데이터에 없는 컬럼: {missing}"])
    flags = [f"__prep_outlier__{t}" for t in ds.targets if f"__prep_outlier__{t}" in raw]
    df = raw[[*needed, *flags]].copy()
    report: dict = {"rows_read": len(df)}

    ts = pd.to_datetime(df[tcol], format=sc.get("timestamp_format"))
    if ts.dt.tz is not None:                      # 시간대가 붙어 있으면 데이터셋 시간대로 바꾼 뒤 벽시계 시각으로 통일
        ts = ts.dt.tz_convert(ds.timezone).dt.tz_localize(None)
    df[TS] = ts
    df[ITEM] = df[ids].astype(str).agg("|".join, axis=1) if ids else "__all__"
    id_map = df[[ITEM, *ids]].drop_duplicates(ITEM).reset_index(drop=True)

    dup = df.duplicated([ITEM, TS], keep="last")
    if dup.any():
        if q["duplicate_policy"] == "error":
            raise SpecError(ds.dataset_id, [f"(시계열, 시각) 중복 {int(dup.sum())}건"])
        df = df[~dup]
    report["duplicates_dropped"] = int(dup.sum())

    static = None
    if ds.static:
        nunique = df.groupby(ITEM)[ds.static].nunique(dropna=True)
        bad = nunique[(nunique > 1).any(axis=1)].index.tolist()
        if bad:
            raise SpecError(ds.dataset_id, [f"static 값이 시계열 안에서 변함: {bad[:5]}"])
        static = df.groupby(ITEM)[ds.static].first()
        for c in ds.schema["covariates"]["static"]:
            if c.get("dtype") == "category":
                static[c["column"]] = static[c["column"]].astype("category")

    cols = [*ds.targets, *ds.known_future, *ds.past_only, *flags]
    parts, inserted = [], 0
    for item, g in df.sort_values(TS).groupby(ITEM, sort=True):
        grid = pd.date_range(g[TS].min(), g[TS].max(), freq=ds.freq)
        off_grid = set(g[TS]) - set(grid)
        if off_grid:
            raise SpecError(ds.dataset_id, [f"{item}: 주기({ds.freq})에 맞지 않는 시각 {sorted(off_grid)[:3]}"])
        n_new = len(grid) - len(g)
        g = g.set_index(TS)[cols].reindex(grid)
        if n_new and q["missing_timestamp_policy"] == "error":
            raise SpecError(ds.dataset_id, [f"{item}: 누락 시각 {n_new}개"])
        inserted += n_new
        g.index.name = TS
        g = g.reset_index()
        g.insert(0, ITEM, item)
        parts.append(g)
    frame = pd.concat(parts, ignore_index=True)
    report["timestamps_inserted"] = inserted

    # 마지막 실측 시각: 이후 행은 미래 공변량만 있는 행으로 보고 결측 보정하지 않는다
    observed = frame[ds.targets].notna().all(axis=1)
    last_observed = frame[observed].groupby(ITEM)[TS].max()
    frame = frame[frame[ITEM].isin(last_observed.index)]
    is_hist = frame[TS] <= frame[ITEM].map(last_observed)

    filled = 0
    for t in ds.targets:
        hist_nan = is_hist & frame[t].isna()
        if not hist_nan.any():
            continue
        policy = q["missing_target_policy"]
        if policy == "error":
            raise SpecError(ds.dataset_id, [f"target '{t}' 과거 구간 결측 {int(hist_nan.sum())}건"])
        if policy == "keep":
            continue
        g = frame.loc[is_hist].groupby(ITEM)[t]
        if policy == "interpolate":
            vals = g.transform(lambda s: s.interpolate(limit_area="inside"))
        elif policy == "ffill":
            vals = g.ffill()
        else:  # zero
            vals = frame.loc[is_hist, t].fillna(0.0)
        frame.loc[is_hist, t] = vals
        filled += int((hist_nan & frame[t].notna()).sum())
    report["target_values_filled"] = filled

    # 과거 구간의 공변량 결측만 보정한다. 미래 구간의 known_future 결측은 채우지 않고 예측 시 해당 시계열을 제외한다.
    for c in [*ds.known_future, *ds.past_only]:
        nan = is_hist & frame[c].isna()
        if nan.any():
            if q["missing_covariate_policy"] == "error":
                raise SpecError(ds.dataset_id, [f"공변량 '{c}' 과거 구간 결측 {int(nan.sum())}건"])
            if q["missing_covariate_policy"] == "keep":
                continue
            frame.loc[is_hist, c] = frame.loc[is_hist].groupby(ITEM)[c].ffill()

    report["series"] = int(frame[ITEM].nunique())
    gap = ds.raw.get("preprocess", {}).get("gaps", {}).get("target", {}) if processed_path is not None else {}
    fill_limit = gap.get("max_gap_steps", 0) if gap.get("method") == "ffill" else 0
    mask = ds.raw.get("preprocess", {}).get("outliers", {}).get("action") == "mask_model" if processed_path is not None else False
    return Prepared(frame.reset_index(drop=True), static, id_map, last_observed, report, fill_limit, mask)


def _model_targets(f: pd.DataFrame, p: Prepared, ds: DatasetSpec) -> pd.DataFrame:
    """모델 입력에만 인과적 보정 적용. 평가용 p.frame의 실측은 그대로 둔다."""
    if not p.target_fill_limit and not p.mask_outliers:
        return f
    f = f.copy().sort_values([ITEM, TS])
    for col in ds.targets:
        flag = f"__prep_outlier__{col}"
        if p.mask_outliers and flag in f:
            f.loc[f[flag].fillna(False), col] = float("nan")
        if p.target_fill_limit:
            f[col] = f.groupby(ITEM)[col].ffill(limit=p.target_fill_limit)
    return f


def train_slice(p: Prepared, ds: DatasetSpec) -> pd.DataFrame:
    """ML 학습용: 선언된 train·validation 기간의 실측 행만."""
    start, end = ds.split("train")
    f = p.frame
    selected = (f[TS] >= start) & (f[TS] <= end)
    if ds.split("validation"):
        val_start, val_end = ds.split("validation")
        selected |= (f[TS] >= val_start) & (f[TS] <= val_end)
    f = f[selected & (f[TS] <= f[ITEM].map(p.last_observed))]
    counts = f.groupby(ITEM)[TS].count()
    keep = counts[counts >= ds.quality["min_history_steps"]].index
    return _model_targets(f[f[ITEM].isin(keep)], p, ds)[[ITEM, TS, *ds.targets, *ds.known_future, *ds.past_only]].reset_index(drop=True)


def test_origins(ds: DatasetSpec) -> list[pd.Timestamp]:
    """test 구간 전체를 덮는 예측 시점. 각 시점의 예측 대상 (origin, origin+h]가 test 안에 들어간다."""
    start, end = ds.split("test")
    off, h = ds.offset, ds.horizon
    first, last = start - off, end - h * off
    if last < first:
        return []
    return list(pd.date_range(first, last, freq=off * int(ds.backtest["origin_step"])))


def latest_origin(p: Prepared, as_of: str | None) -> pd.Timestamp:
    return pd.Timestamp(as_of) if as_of else p.last_observed.max()


def slice_at(p: Prepared, ds: DatasetSpec, origin: pd.Timestamp,
             max_context_steps: int | None = None, history_start: pd.Timestamp | None = None,
             require_future_known: bool = True, eligible_items: list[str] | None = None) -> Slice:
    """origin 시점에 실제로 알 수 있었던 정보만 잘라 준다 (누수 방지의 단일 지점)."""
    f, off, h, skipped = p.frame, ds.offset, ds.horizon, {}
    ctx = f[f[TS] <= origin]
    if history_start is not None:
        ctx = ctx[ctx[TS] >= history_start]
    at_origin = ctx[ctx[TS] == origin].set_index(ITEM)[ds.targets].notna().all(axis=1)
    items = set(at_origin[at_origin].index)
    if eligible_items is not None:
        allowed = set(eligible_items)
        for item in items - allowed:
            skipped[item] = "학습 산출물에 없는 시계열"
        items &= allowed
    for item in set(f[ITEM]) - items:
        skipped.setdefault(item, "예측 시점에 실측값 없음")
    counts = ctx[ctx[ITEM].isin(items)].groupby(ITEM)[TS].count()
    for item, n in counts.items():
        if n < ds.quality["min_history_steps"]:
            items.discard(item)
            skipped[item] = f"이력 {n} < 최소 {ds.quality['min_history_steps']}"

    future = None
    if ds.known_future and require_future_known:
        fut = f[(f[TS] > origin) & (f[TS] <= origin + h * off) & f[ITEM].isin(items)]
        sizes = fut.groupby(ITEM).size()
        has_nan = set(fut.loc[fut[ds.known_future].isna().any(axis=1), ITEM])
        ok = set(sizes[sizes == h].index) - has_nan
        for item in items - ok:
            skipped[item] = "예측 구간의 known_future 공변량이 불완전"
        items &= ok
        future = fut[fut[ITEM].isin(items)][[ITEM, TS, *ds.known_future]].reset_index(drop=True)

    ctx = _model_targets(ctx[ctx[ITEM].isin(items)], p, ds)[[ITEM, TS, *ds.targets, *ds.known_future, *ds.past_only]]
    if max_context_steps:
        ctx = ctx.groupby(ITEM, group_keys=False).tail(int(max_context_steps))
    sl = Slice(origin, ctx.reset_index(drop=True), future, skipped)
    assert_no_leakage(sl, ds)
    return sl


def assert_no_leakage(sl: Slice, ds: DatasetSpec) -> None:
    if len(sl.context) and sl.context[TS].max() > sl.origin:
        raise AssertionError("컨텍스트에 예측 시점 이후 데이터가 포함됨")
    if sl.future_known is not None:
        leaked = set(sl.future_known.columns) - {ITEM, TS, *ds.known_future}
        if leaked:
            raise AssertionError(f"미래 입력에 허용되지 않은 컬럼: {leaked}")


def actuals_after(p: Prepared, ds: DatasetSpec, origin: pd.Timestamp) -> pd.DataFrame:
    f = p.frame
    a = f[(f[TS] > origin) & (f[TS] <= origin + ds.horizon * ds.offset)]
    a = a[a[TS] <= a[ITEM].map(p.last_observed)]
    return a.melt(id_vars=[ITEM, TS], value_vars=ds.targets, var_name="target_name", value_name="actual") \
            .rename(columns={TS: "target_time"}).dropna(subset=["actual"])
