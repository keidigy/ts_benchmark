"""모든 모델 어댑터의 공통 인터페이스.

어댑터는 엔진이 잘라 준 Slice(컨텍스트·미래 공변량)만 받아 예측하고,
아래 '표준 예측 형식'으로 돌려준다. 모델별 호출 방식 차이는 어댑터 안에서만 처리한다.

표준 예측 형식 컬럼: item_id, target_name, target_time, mean, p5, p10, p33, p50, p66, p90, p95 ...
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd

from ..data import Slice
from ..specs import DatasetSpec

ITEM, TS = "item_id", "timestamp"


def qcol(q: float) -> str:
    """0.1 -> 'p10', 0.025 -> 'p2.5'"""
    return f"p{q * 100:g}"


def rename_quantile_columns(df: pd.DataFrame, levels: list[float]) -> pd.DataFrame:
    """'0.1' 같은 분위수 컬럼명을 표준명으로 바꾼다. 요청하지 않은 분위수는 버린다."""
    mapping, wanted = {}, {round(q, 6) for q in levels}
    for c in df.columns:
        try:
            v = round(float(c), 6)
        except (TypeError, ValueError):
            continue
        if v in wanted:
            mapping[c] = qcol(v)
    missing = wanted - {round(float(c), 6) for c in mapping}
    if missing:
        raise ValueError(f"모델 출력에 요청한 분위수가 없음: {sorted(missing)}")
    keep = [c for c in df.columns if c in mapping or not _is_number(c)]
    return df[keep].rename(columns=mapping)


def _is_number(c: Any) -> bool:
    try:
        float(c)
        return True
    except (TypeError, ValueError):
        return False


class ForecastAdapter(ABC):
    def __init__(self, model_spec: dict[str, Any], ds: DatasetSpec, base_dir: Path):
        self.spec, self.ds, self.base_dir = model_spec, ds, Path(base_dir)
        cap = model_spec["capabilities"]
        # 모델이 처리할 수 있는 공변량만 사용 (못 쓰는 항목은 check_model_vs_dataset에서 기록)
        self.known = ds.known_future if cap.get("known_future_covariates") else []
        self.past = ds.past_only if cap.get("past_covariates") else []
        self.static_cols = ds.static if cap.get("static_features") else []

    def load(self, trained_dir: Path | None = None) -> None:
        """가중치 로드 또는 학습된 모델 복원. 학습이 필요 없는 모델은 여기서 가중치를 읽는다."""

    def fit(self, train_df: pd.DataFrame, static: pd.DataFrame | None, out_dir: Path) -> dict[str, Any]:
        raise NotImplementedError(f"{self.spec['model_id']}는 학습을 지원하지 않음")

    @abstractmethod
    def predict(self, sl: Slice, static: pd.DataFrame | None) -> pd.DataFrame:
        """표준 예측 형식으로 반환."""
