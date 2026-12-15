"""데이터셋·모델·작업 JSON을 읽고 검증한다. 외부 패키지 없이 동작한다."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.tseries.frequencies import to_offset

SUPPORTED_SPEC_VERSIONS = {"1.0"}
QUALITY_DEFAULTS = {
    "duplicate_policy": "error",            # error | keep_last
    "missing_timestamp_policy": "error",    # error | insert_nan
    "missing_target_policy": "error",       # error | interpolate | ffill | zero | keep
    "missing_covariate_policy": "error",    # error | ffill
    "min_history_steps": 1,
}
ALLOWED = {
    "duplicate_policy": {"error", "keep_last"},
    "missing_timestamp_policy": {"error", "insert_nan"},
    "missing_target_policy": {"error", "interpolate", "ffill", "zero", "keep"},
    "missing_covariate_policy": {"error", "ffill"},
}


class SpecError(ValueError):
    """설정 오류. 발견한 문제를 모두 모아서 보여준다."""

    def __init__(self, where: str, problems: list[str]):
        self.problems = problems
        super().__init__(f"{where}: " + "; ".join(problems))


def load_json(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def canonical_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


class DatasetSpec:
    """데이터셋 JSON 래퍼. 날짜는 데이터셋 시간대의 벽시계 시각(구간 양끝 포함)으로 해석한다."""

    def __init__(self, raw: dict[str, Any], path: str | Path | None = None):
        self.raw = raw
        self.path = Path(path) if path else None
        self.warnings: list[str] = []
        self._validate()

    # ---- 편의 속성 -------------------------------------------------------
    @property
    def dataset_id(self) -> str:
        return self.raw["dataset_id"]

    @property
    def schema(self) -> dict[str, Any]:
        return self.raw["schema"]

    @property
    def freq(self) -> str:
        return self.schema["frequency"]

    @property
    def offset(self):
        return to_offset(self.freq)

    @property
    def timezone(self) -> str:
        return self.schema.get("timezone", "UTC")

    @property
    def targets(self) -> list[str]:
        return [t["column"] for t in self.schema["targets"]]

    def target_meta(self, column: str) -> dict[str, Any]:
        return next(t for t in self.schema["targets"] if t["column"] == column)

    def _cov(self, kind: str) -> list[str]:
        return [c["column"] for c in self.schema.get("covariates", {}).get(kind, [])]

    @property
    def known_future(self) -> list[str]:
        return self._cov("known_future")

    @property
    def past_only(self) -> list[str]:
        return self._cov("past_only")

    @property
    def static(self) -> list[str]:
        return self._cov("static")

    @property
    def series_id_columns(self) -> list[str]:
        return list(self.schema.get("series_id_columns", []))

    @property
    def horizon(self) -> int:
        return int(self.raw["forecast"]["horizon"])

    @property
    def quantile_levels(self) -> list[float]:
        return [float(q) for q in self.raw["forecast"]["quantile_levels"]]

    @property
    def seasonal_period(self) -> int | None:
        return self.raw["forecast"].get("seasonal_period")

    @property
    def quality(self) -> dict[str, Any]:
        return {**QUALITY_DEFAULTS, **self.raw.get("quality", {})}

    @property
    def backtest(self) -> dict[str, Any]:
        return {"origin_step": self.horizon, "max_context_steps": None, **self.raw.get("backtest", {})}

    def split(self, name: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        s = self.raw.get("splits", {}).get(name)
        if not s:
            return None
        return pd.Timestamp(s["start"]), pd.Timestamp(s["end"])

    def steps_between(self, start: pd.Timestamp, end: pd.Timestamp) -> int:
        """start~end(양끝 포함)에 들어가는 관측 시점 수."""
        return len(pd.date_range(start, end, freq=self.freq))

    # ---- 검증 ------------------------------------------------------------
    def _validate(self) -> None:
        r, p = self.raw, []
        if r.get("spec_version") not in SUPPORTED_SPEC_VERSIONS:
            p.append(f"지원하지 않는 spec_version: {r.get('spec_version')}")
        for key in ("dataset_id", "source", "schema", "forecast"):
            if key not in r:
                p.append(f"필수 항목 누락: {key}")
        if p:
            raise SpecError(f"dataset {r.get('dataset_id')}", p)

        src = r["source"]
        if src.get("type") != "file" or src.get("format") not in {"csv", "parquet"}:
            p.append("현재 source는 type=file, format=csv|parquet만 지원")
        sc = r["schema"]
        for key in ("timestamp_column", "frequency", "targets"):
            if key not in sc:
                p.append(f"schema.{key} 누락")
        try:
            to_offset(sc.get("frequency"))
        except Exception:
            p.append(f"pandas가 해석할 수 없는 frequency: {sc.get('frequency')}")
        if not sc.get("targets"):
            p.append("targets는 1개 이상 필요")

        # 컬럼 역할 중복 금지
        roles: dict[str, str] = {}
        def claim(col: str, role: str):
            if col in roles:
                p.append(f"컬럼 '{col}'이 {roles[col]}와 {role}에 중복 지정됨")
            roles[col] = role
        claim(sc.get("timestamp_column", ""), "timestamp")
        for c in sc.get("series_id_columns", []):
            claim(c, "series_id")
        for t in sc.get("targets", []):
            claim(t["column"], "target")
        for kind in ("known_future", "past_only", "static"):
            for c in sc.get("covariates", {}).get(kind, []):
                claim(c["column"], kind)
        for c in sc.get("covariates", {}).get("known_future", []):
            if not c.get("availability"):
                self.warnings.append(f"known_future '{c['column']}'에 availability(발행 시점 확보 근거)가 비어 있음")

        fc = r["forecast"]
        if int(fc.get("horizon", 0)) < 1:
            p.append("forecast.horizon은 1 이상")
        qs = [float(q) for q in fc.get("quantile_levels", [])]
        if not qs or any(not 0 < q < 1 for q in qs) or qs != sorted(set(qs)):
            p.append("quantile_levels는 (0,1) 범위의 오름차순·중복 없는 값")

        q = {**QUALITY_DEFAULTS, **r.get("quality", {})}
        for key, allowed in ALLOWED.items():
            if q[key] not in allowed:
                p.append(f"quality.{key}={q[key]} (허용: {sorted(allowed)})")

        p += self._validate_splits()
        if p:
            raise SpecError(f"dataset {r['dataset_id']}", p)
        if "preprocess" in r:
            from .preprocess import validate_preprocess
            validate_preprocess(self)

    def _validate_splits(self) -> list[str]:
        p: list[str] = []
        splits = self.raw.get("splits", {})
        try:  # 고정 길이 주기(시간·분)만 Timedelta로 바뀐다. 일·주·월 단위는 예외 → 일 단위 이상으로 본다
            sub_daily = pd.Timedelta(to_offset(self.freq)) < pd.Timedelta(days=1)
        except Exception:
            sub_daily = False
        parsed = {}
        for name in ("train", "validation", "test"):
            s = splits.get(name)
            if s is None:
                continue
            for edge in ("start", "end"):
                v = str(s.get(edge, ""))
                if sub_daily and len(v) <= 10:
                    p.append(f"splits.{name}.{edge}: 일 단위 미만 데이터는 시각까지 명시 (예: 2025-06-30T23:00)")
            start, end = pd.Timestamp(s["start"]), pd.Timestamp(s["end"])
            if start > end:
                p.append(f"splits.{name}: start > end")
            parsed[name] = (start, end)

        if "test" not in parsed:
            p.append("splits.test는 필수 (모든 모델의 공통 평가 구간)")
        h = int(self.raw["forecast"].get("horizon", 1))
        if "validation" in parsed and "train" not in parsed:
            p.append("validation을 쓰려면 train도 지정")
        if "train" in parsed and "validation" in parsed:
            tr, va = parsed["train"], parsed["validation"]
            if va[0] <= tr[1]:
                p.append("validation.start는 train.end 이후여야 함")
            elif va[0] != tr[1] + to_offset(self.freq):
                self.warnings.append("train.end와 validation.start 사이에 공백 구간이 있음")
            if self.steps_between(*va) < h:
                p.append(f"validation 구간이 horizon({h})보다 짧음")
        if "test" in parsed:
            te = parsed["test"]
            last_fit = parsed.get("validation", parsed.get("train"))
            if last_fit and te[0] <= last_fit[1]:
                p.append("test.start는 학습·검증 구간 종료 이후여야 함 (누수 방지)")
            if self.steps_between(*te) < h:
                p.append(f"test 구간이 horizon({h})보다 짧음")
        return p


MODEL_REQUIRED = ("model_id", "version", "status", "backend", "adapter", "requires_training", "capabilities")
MODEL_STATUS = {"candidate", "approved", "retired"}
AG_TRAIN_MODELS = {
    "Naive", "SeasonalNaive", "Average", "SeasonalAverage", "Zero", "ETS", "AutoARIMA",
    "AutoETS", "AutoCES", "Theta", "NPTS", "ADIDA", "Croston", "IMAPA", "DeepAR",
    "DLinear", "PatchTST", "SimpleFeedForward", "TemporalFusionTransformer", "TiDE",
    "WaveNet", "DirectTabular", "PerStepTabular", "RecursiveTabular",
}


def validate_model_spec(spec: dict[str, Any]) -> dict[str, Any]:
    p = [f"필수 항목 누락: {k}" for k in MODEL_REQUIRED if k not in spec]
    if spec.get("spec_version") not in SUPPORTED_SPEC_VERSIONS:
        p.append(f"지원하지 않는 spec_version: {spec.get('spec_version')}")
    if spec.get("status") not in MODEL_STATUS:
        p.append(f"status는 {sorted(MODEL_STATUS)} 중 하나")
    if ":" not in str(spec.get("adapter", "")):
        p.append("adapter는 'module:Class' 형식")
    backend = spec.get("backend")
    if backend == "autogluon_timeseries":
        hp = (spec.get("train") or {}).get("hyperparameters") or {}
        if not spec.get("requires_training") or not hp or set(hp) - AG_TRAIN_MODELS:
            p.append("AutoGluon은 학습형 모델의 허용된 hyperparameters만 사용 (FM 제외)")
        max_windows = (spec.get("train") or {}).get("max_val_windows")
        if max_windows is not None and (not isinstance(max_windows, int) or max_windows < 1):
            p.append("train.max_val_windows는 1 이상의 정수")
    if backend == "huggingface" and (spec.get("requires_training") or spec.get("train")):
        p.append("Hugging Face FM은 제로샷만 지원: requires_training=false, train=null")
    art = spec.get("artifact")
    if spec.get("backend") == "huggingface":
        if not art:
            p.append("huggingface 모델은 artifact 블록 필수")
        else:
            rev = str(art.get("revision", ""))
            if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
                p.append("artifact.revision은 40자리 전체 커밋 해시로 고정")
            if not art.get("files"):
                p.append("artifact.files에 파일별 sha256 필요")
    if p:
        raise SpecError(f"model {spec.get('model_id')}", p)
    return spec


def check_model_vs_dataset(model: dict[str, Any], ds: DatasetSpec) -> list[str]:
    """모델이 처리하지 못하는 입력은 오류가 아니라 '해당 모델에서 제외'로 기록한다."""
    cap, notes = model["capabilities"], []
    if ds.known_future and not cap.get("known_future_covariates"):
        notes.append(f"known_future {ds.known_future} 미사용")
    if ds.past_only and not cap.get("past_covariates"):
        notes.append(f"past_only {ds.past_only} 미사용")
    if ds.static and not cap.get("static_features"):
        notes.append(f"static {ds.static} 미사용")
    max_h = cap.get("max_horizon")
    if max_h and ds.horizon > max_h:
        raise SpecError(f"model {model['model_id']}", [f"horizon {ds.horizon} > 모델 최대 {max_h}"])
    return notes


JOB_MODES = {"backtest", "train", "predict"}


def validate_job_spec(job: dict[str, Any]) -> dict[str, Any]:
    p = []
    if job.get("mode") not in JOB_MODES:
        p.append(f"mode는 {sorted(JOB_MODES)} 중 하나")
    for key in ("job_id", "dataset", "model_registry_dir", "models"):
        if key not in job:
            p.append(f"필수 항목 누락: {key}")
    if job.get("mode") == "backtest" and job.get("baseline_model") is not None \
            and job["baseline_model"] not in job.get("models", []):
        p.append("baseline_model은 models에 포함돼야 함")
    if "require_trained_models" in job and not isinstance(job["require_trained_models"], bool):
        p.append("require_trained_models는 boolean이어야 함")
    if p:
        raise SpecError(f"job {job.get('job_id')}", p)
    return job
