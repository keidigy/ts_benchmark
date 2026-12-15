"""원본 → 정제 Parquet와 품질 기록. 원본과 설정 해시가 같으면 캐시를 재사용한다."""
from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

import pandas as pd
from pandas.tseries.frequencies import to_offset

from ..specs import DatasetSpec, SpecError, canonical_hash, file_sha256

VERSION = "1"
AGG = {"mean", "sum", "last", "first", "min", "max"}


def _duration(value: str, where: str) -> pd.Timedelta:
    try:
        result = pd.Timedelta(to_offset(value))
        if result <= pd.Timedelta(0):
            raise ValueError(value)
        return result
    except (ValueError, TypeError) as exc:
        raise SpecError(where, [f"고정 길이 주기가 아님: {value}"]) from exc


def validate_preprocess(ds: DatasetSpec) -> None:
    cfg = ds.raw.get("preprocess")
    if cfg is None:
        return
    where = f"dataset {ds.dataset_id}.preprocess"
    if not isinstance(cfg, dict):
        raise SpecError(where, ["객체여야 함"])
    allowed = {"raw_frequency", "timestamp", "dedupe", "resample", "gaps", "outliers", "covariate_alignment"}
    bad = set(cfg) - allowed
    if bad:
        raise SpecError(where, [f"지원하지 않는 항목: {sorted(bad)}"])
    raw_freq = cfg.get("raw_frequency")
    raw_step = _duration(raw_freq, where)
    out_step = _duration(ds.freq, where)
    if out_step < raw_step or out_step % raw_step:
        raise SpecError(where, ["schema.frequency는 raw_frequency의 정수배여야 함"])
    stamp = cfg.get("timestamp", {})
    if stamp.get("label") not in {"start", "end"}:
        raise SpecError(where, ["timestamp.label은 start 또는 end 필수"])
    try:
        tol = pd.Timedelta(stamp.get("snap_tolerance", "0s"))
    except ValueError as exc:
        raise SpecError(where, ["timestamp.snap_tolerance 형식 오류"]) from exc
    if tol < pd.Timedelta(0) or tol >= raw_step / 2:
        raise SpecError(where, ["snap_tolerance는 0 이상, 원본 주기의 절반 미만"])
    if cfg.get("dedupe", "error") not in {"error", "first", "last"}:
        raise SpecError(where, ["dedupe는 error, first, last 중 하나"])
    res = cfg.get("resample")
    if raw_step != out_step and not res:
        raise SpecError(where, ["주기 변경 시 resample 블록 필수"])
    if res:
        if res.get("to") != ds.freq:
            raise SpecError(where, ["resample.to와 schema.frequency가 같아야 함"])
        cols = set(ds.targets + ds.known_future + ds.past_only)
        if set(res.get("agg", {})) != cols or set(res["agg"].values()) - AGG:
            raise SpecError(where, [f"resample.agg에 동적 컬럼 {sorted(cols)}의 집계 방식을 모두 지정"])
        ratio = res.get("min_valid_ratio", 1.0)
        if not isinstance(ratio, (int, float)) or not 0 < ratio <= 1:
            raise SpecError(where, ["min_valid_ratio는 (0, 1] 범위"])
    gaps = cfg.get("gaps", {})
    if set(gaps) - {"target", "long_gap"} or gaps.get("long_gap", "keep_nan") != "keep_nan":
        raise SpecError(where, ["gaps.long_gap은 keep_nan만 지원"])
    target = gaps.get("target", {})
    if target and (target.get("method") not in {"ffill", "none"} or
                   not isinstance(target.get("max_gap_steps", 0), int) or target.get("max_gap_steps", 0) < 0):
        raise SpecError(where, ["gaps.target은 method=ffill|none, max_gap_steps>=0"])
    out = cfg.get("outliers")
    if out:
        if (out.get("method") != "train_mad" or out.get("fit_on") != "train" or
                out.get("action") not in {"flag", "mask_model"} or
                not isinstance(out.get("threshold"), (int, float)) or out["threshold"] <= 0):
            raise SpecError(where, ["outliers는 method=train_mad, fit_on=train, action=flag|mask_model, threshold>0 지원"])
        if not ds.split("train"):
            raise SpecError(where, ["train_mad에는 train 분할이 필요"])
    alignment = cfg.get("covariate_alignment", {})
    if set(alignment) - set(ds.past_only):
        raise SpecError(where, ["covariate_alignment는 past_only 컬럼만 지원 (미래 값 누수 방지)"])
    for col, spec in alignment.items():
        if spec.get("method") != "ffill" or not isinstance(spec.get("max_gap_steps", 0), int) or spec["max_gap_steps"] < 0:
            raise SpecError(where, [f"{col}: method=ffill, max_gap_steps>=0만 지원"])


def preprocess_dataset(ds: DatasetSpec, base_dir: str | Path) -> tuple[Path, dict]:
    """정제본 경로와 manifest를 반환한다. preprocess가 없으면 호출하지 않는다."""
    validate_preprocess(ds)
    cfg = ds.raw["preprocess"]
    base = Path(base_dir)
    src = base / ds.raw["source"]["path"]
    source_hash = file_sha256(src)
    expected = ds.raw["source"].get("sha256")
    if expected and source_hash != expected:
        raise SpecError(ds.dataset_id, [f"원본 데이터 SHA-256 불일치: {src}"])
    code_hash = file_sha256(__file__)
    config_hash = canonical_hash([ds.schema, ds.raw.get("splits"), cfg])
    key = canonical_hash([VERSION, code_hash, source_hash, config_hash])
    directory = base / "processed" / ds.dataset_id / key
    target = directory / "data.parquet"
    manifest_path = directory / "prep_manifest.json"
    if target.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text("utf-8"))
        if manifest.get("processed_sha256") != file_sha256(target):
            raise SpecError(ds.dataset_id, [f"정제본 SHA-256 불일치: {target}"])
        return target, manifest

    raw = pd.read_csv(src, encoding=ds.raw["source"].get("encoding", "utf-8")) if ds.raw["source"]["format"] == "csv" else pd.read_parquet(src)
    tcol, ids = ds.schema["timestamp_column"], ds.series_id_columns
    dynamics = ds.targets + ds.known_future + ds.past_only
    needed = [tcol, *ids, *dynamics, *ds.static]
    absent = set(needed) - set(raw)
    if absent:
        raise SpecError(ds.dataset_id, [f"원본에 없는 컬럼: {sorted(absent)}"])
    df = raw[needed].copy()
    ts = pd.to_datetime(df[tcol], format=ds.schema.get("timestamp_format"), errors="raise")
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert(ds.timezone).dt.tz_localize(None)
    rounded = ts.dt.round(cfg["raw_frequency"])
    distance = (ts - rounded).abs()
    tolerance = pd.Timedelta(cfg.get("timestamp", {}).get("snap_tolerance", "0s"))
    if (distance > tolerance).any():
        raise SpecError(ds.dataset_id, [f"원본 주기에서 허용 오차 초과: {int((distance > tolerance).sum())}행"])
    df[tcol] = rounded
    report = {"rows_read": len(df), "timestamps_snapped": int((distance > pd.Timedelta(0)).sum())}
    dup = df.duplicated([*ids, tcol], keep=False)
    report["duplicate_rows"] = int(dup.sum())
    policy = cfg.get("dedupe", "error")
    if dup.any() and policy == "error":
        raise SpecError(ds.dataset_id, [f"시각 중복 {int(dup.sum())}행"])
    if dup.any():
        df = df.drop_duplicates([*ids, tcol], keep=policy)
    report["duplicates_dropped"] = len(raw) - len(df)
    df = df.sort_values([*ids, tcol]).reset_index(drop=True)
    for col in ds.static:
        varying = (df.groupby(ids, dropna=False)[col].nunique(dropna=False) > 1).any() if ids else df[col].nunique(dropna=False) > 1
        if varying:
            raise SpecError(ds.dataset_id, [f"static 컬럼이 시계열 안에서 변함: {col}"])

    res = cfg.get("resample")
    if res:
        parts = []
        groups = df.groupby(ids, dropna=False, sort=False) if ids else [((), df)]
        expected_count = int(_duration(ds.freq, ds.dataset_id) / _duration(cfg["raw_frequency"], ds.dataset_id))
        for key_ids, g in groups:
            g = g.set_index(tcol)
            closed = "left" if cfg["timestamp"]["label"] == "start" else "right"
            grouped = g[dynamics].resample(ds.freq, label="right", closed=closed)
            values = grouped.agg(res["agg"])
            counts = grouped.count()
            values = values.where(counts / expected_count >= res.get("min_valid_ratio", 1.0))
            for i, col in enumerate(ids):
                values[col] = key_ids[i] if isinstance(key_ids, tuple) else key_ids
            for col in ds.static:
                values[col] = g[col].iloc[0]
            parts.append(values.reset_index())
        df = pd.concat(parts, ignore_index=True)
        report["rows_after_resample"] = len(df)
    else:
        if _duration(ds.freq, ds.dataset_id) != _duration(cfg["raw_frequency"], ds.dataset_id):
            raise AssertionError("설정 검증 누락")

    parts, inserted = [], 0
    groups = df.groupby(ids, dropna=False, sort=False) if ids else [((), df)]
    for _, g in groups:
        g = g.sort_values(tcol)
        grid = pd.date_range(g[tcol].min(), g[tcol].max(), freq=ds.freq)
        if not g[tcol].isin(grid).all():
            raise SpecError(ds.dataset_id, ["출력 시각이 주기 격자에서 벗어남"])
        if len(grid) != len(g):
            inserted += len(grid) - len(g)
        re = g.set_index(tcol).reindex(grid)
        for col in [*ids, *ds.static]:
            re[col] = g[col].iloc[0]
        re.index.name = tcol
        parts.append(re.reset_index())
    df = pd.concat(parts, ignore_index=True)
    report["timestamps_inserted"] = inserted
    if inserted and ds.quality["missing_timestamp_policy"] == "error":
        raise SpecError(ds.dataset_id, [f"누락 시각 {inserted}개 (quality.missing_timestamp_policy=error)"])

    for col, spec in cfg.get("covariate_alignment", {}).items():
        limit = spec["max_gap_steps"]
        if limit:
            if ids:
                df[col] = df.groupby(ids, dropna=False)[col].ffill(limit=limit)
            else:
                df[col] = df[col].ffill(limit=limit)
    out = cfg.get("outliers")
    report["outliers_flagged"] = {}
    if out:
        start, end = ds.split("train")
        grouped = df.groupby(ids, dropna=False, sort=False) if ids else [((), df)]
        for col in ds.targets:
            flag = pd.Series(False, index=df.index)
            for _, g in grouped:
                train = pd.to_numeric(g.loc[g[tcol].between(start, end), col], errors="coerce").dropna()
                if train.empty:
                    continue
                med = train.median()
                mad = (train - med).abs().median()
                if mad > 0:
                    flag.loc[g.index] = (pd.to_numeric(g[col], errors="coerce") - med).abs() > float(out["threshold"]) * 1.4826 * mad
            df[f"__prep_outlier__{col}"] = flag
            report["outliers_flagged"][col] = int(flag.sum())
    report["target_missing"] = {col: int(df[col].isna().sum()) for col in ds.targets}
    report["rows_written"] = len(df)
    report["series"] = int(df.groupby(ids, dropna=False).ngroups) if ids else 1
    manifest = {"dataset_id": ds.dataset_id, "cache_key": key, "pipeline_version": VERSION,
                "pipeline_code_sha256": code_hash, "config_sha256": config_hash,
                "source_sha256": source_hash, "source_path": ds.raw["source"]["path"],
                "output_frequency": ds.freq, "start": str(df[tcol].min()), "end": str(df[tcol].max()),
                "report": report}
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / f"data.{uuid4().hex}.tmp.parquet"
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    manifest["processed_sha256"] = file_sha256(target)
    mtmp = directory / f"manifest.{uuid4().hex}.tmp"
    mtmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), "utf-8")
    os.replace(mtmp, manifest_path)
    return target, manifest
