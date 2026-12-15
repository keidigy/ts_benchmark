"""Hugging Face Hub에서 반입한 Chronos-2 가중치로 제로샷 예측하는 어댑터.

- 운영 서버는 인터넷이 없으므로 모델 ID가 아니라 반입한 로컬 디렉터리에서만 읽는다.
- HF_HUB_OFFLINE=1은 huggingface_hub가 import되기 전에 설정돼야 하므로 run_job.py 맨 앞에서 설정하고,
  여기서는 설정 여부만 확인한다.
- predict_df: context에만 있는 공변량은 과거 공변량, future_df에도 있는 공변량은 미래 확정 공변량으로 처리된다.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

from ..data import Slice
from .base import ITEM, TS, ForecastAdapter, rename_quantile_columns


class Chronos2Adapter(ForecastAdapter):
    pipeline: Any = None
    pipeline_class_name = "Chronos2Pipeline"

    def load(self, trained_dir: Path | None = None) -> None:
        if os.environ.get("HF_HUB_OFFLINE") != "1":
            raise RuntimeError("HF_HUB_OFFLINE=1이 설정되지 않음: 외부 접속 없이 로컬 가중치만 읽도록 설정 후 실행")
        local_dir = self.base_dir / self.spec["artifact"]["local_dir"]
        if not local_dir.is_dir():
            raise FileNotFoundError(f"반입된 모델 디렉터리 없음: {local_dir}")
        seed = self.spec.get("runtime", {}).get("random_seed")
        if seed is not None:
            try:
                import torch
                torch.manual_seed(int(seed))
            except ImportError:
                pass
        import chronos

        device = self.spec.get("runtime", {}).get("device", "cpu")
        pipeline_class = getattr(chronos, self.pipeline_class_name)
        self.pipeline = pipeline_class.from_pretrained(str(local_dir), device_map=device)

    def fit(self, train_df, static, out_dir: Path) -> dict[str, Any]:
        raise RuntimeError("Hugging Face 파운데이션 모델은 제로샷 추론만 지원")

    def predict(self, sl: Slice, static) -> pd.DataFrame:
        p = self.spec.get("predict") or {}
        caps = [v for v in (p.get("max_context_steps"), self.spec["capabilities"].get("max_context_steps")) if v]
        ctx = sl.context
        if caps:
            ctx = ctx.groupby(ITEM, group_keys=False).tail(min(caps))
        future = sl.future_known[[ITEM, TS, *self.known]] if self.known else None
        groups = [self.ds.targets] if p.get("multivariate") else [[t] for t in self.ds.targets]

        outs = []
        for targets in groups:
            cols = [ITEM, TS, *targets, *self.known, *self.past]
            out = self.pipeline.predict_df(
                ctx[cols],
                future_df=future,
                prediction_length=self.ds.horizon,
                quantile_levels=self.ds.quantile_levels,
                id_column=ITEM,
                timestamp_column=TS,
                target=targets if len(targets) > 1 else targets[0],
                **p.get("extra_kwargs", {}),
            )
            # 출력: item_id, timestamp, target_name, predictions(평균), '0.1', '0.5', ...
            out = rename_quantile_columns(out, self.ds.quantile_levels)
            out = out.rename(columns={TS: "target_time", "predictions": "mean"})
            outs.append(out)
        return pd.concat(outs, ignore_index=True)
