"""Hugging Face에서 고정 커밋으로 반입한 Chronos-3의 제로샷 추론 어댑터."""
from __future__ import annotations

from .hf_chronos2 import Chronos2Adapter


class Chronos3Adapter(Chronos2Adapter):
    pipeline_class_name = "Chronos3Pipeline"
