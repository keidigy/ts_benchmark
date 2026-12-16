"""모델 관리 JSON 로드, 어댑터 해석, 반입 아티팩트·패키지 버전 확인."""
from __future__ import annotations

import importlib
import importlib.metadata as md
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .specs import SpecError, file_sha256, load_json, validate_model_spec

ALLOWED_ADAPTERS = {
    "autogluon_timeseries": {"engine.adapters.autogluon_ts:AutoGluonTSAdapter"},
    "huggingface": {
        "engine.adapters.hf_chronos2:Chronos2Adapter",
        "engine.adapters.hf_chronos3:Chronos3Adapter",
        "engine.adapters.hf_additional:TiRex2Adapter",
        "engine.adapters.hf_additional:T0GammaAdapter",
        "engine.adapters.hf_additional:TimestralAdapter",
        "engine.adapters.hf_additional:TimesFM3Adapter",
        "engine.adapters.hf_additional:Toto2Adapter",
        "engine.adapters.hf_additional:Moirai2Adapter",
    },
}


def load_registry(model_dir: str | Path) -> dict[str, dict[str, Any]]:
    reg: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(model_dir).glob("*.json")):
        spec = validate_model_spec(load_json(path))
        if spec["model_id"] in reg:
            raise SpecError("registry", [f"model_id 중복: {spec['model_id']}"])
        reg[spec["model_id"]] = spec
    return reg


def get_model(reg: dict[str, dict[str, Any]], model_id: str, allowed_status: list[str]) -> dict[str, Any]:
    if model_id not in reg:
        raise SpecError("registry", [f"등록되지 않은 모델: {model_id}"])
    spec = reg[model_id]
    if spec["status"] not in allowed_status:
        raise SpecError("registry", [f"{model_id} 상태 {spec['status']}는 이 작업에서 허용되지 않음 {allowed_status}"])
    return spec


def adapter_class(spec: dict[str, Any]):
    if spec["adapter"] not in ALLOWED_ADAPTERS.get(spec["backend"], set()):
        raise SpecError(spec["model_id"], [f"허용되지 않은 어댑터: {spec['adapter']}"])
    module, cls = spec["adapter"].split(":")
    return getattr(importlib.import_module(module), cls)


def verify_artifact(spec: dict[str, Any], base_dir: Path) -> list[dict[str, str]]:
    """반입 시 기록한 sha256과 실제 파일이 같은지 확인. 다르면 로드하지 않는다."""
    art = spec.get("artifact")
    if not art:
        return []
    root, checked = Path(base_dir) / art["local_dir"], []
    for f in art["files"]:
        path = root / f["path"]
        if not path.is_file():
            raise FileNotFoundError(f"{spec['model_id']}: 반입 파일 없음 {path}")
        actual = file_sha256(path)
        if actual != f["sha256"]:
            raise SpecError(spec["model_id"], [f"해시 불일치 {f['path']}: 기록 {f['sha256'][:12]}…, 실제 {actual[:12]}…"])
        checked.append({"path": f["path"], "sha256": actual})
    return checked


def ensure_artifact(spec: dict[str, Any], base_dir: Path, auto_fetch_missing: bool = True,
                    model_registry_dir: str = "configs/models") -> list[dict[str, str]]:
    """누락 파일만 별도 온라인 프로세스에서 받은 뒤 오프라인으로 재검증한다."""
    try:
        return verify_artifact(spec, base_dir)
    except FileNotFoundError:
        if not auto_fetch_missing or spec.get("backend") != "huggingface":
            raise
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "0"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    subprocess.run(
        [sys.executable, "-m", "tools.fetch_missing_models", "--model-id", spec["model_id"],
         "--base-dir", str(Path(base_dir).resolve()), "--model-registry-dir", model_registry_dir],
        cwd=Path(__file__).resolve().parents[1], env=env, check=True,
    )
    return verify_artifact(spec, base_dir)


def check_packages(spec: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
    """'==버전'으로 고정한 패키지가 설치 버전과 같은지 확인."""
    installed, warnings = {}, []
    for name, pin in (spec.get("runtime", {}).get("python_packages") or {}).items():
        try:
            ver = md.version(name)
        except md.PackageNotFoundError:
            raise SpecError(spec["model_id"], [f"패키지 미설치: {name}"])
        installed[name] = ver
        if not pin.startswith("==") or "<" in pin:
            raise SpecError(spec["model_id"], [f"{name} 버전 고정값이 비어 있음 ({pin})"])
        if ver != pin[2:]:
            raise SpecError(spec["model_id"], [f"{name} 설치 {ver} ≠ 고정 {pin[2:]}"])
    return installed, warnings
