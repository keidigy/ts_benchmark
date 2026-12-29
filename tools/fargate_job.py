"""One-shot Fargate benchmark: stage S3 inputs, run all models, publish outputs."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from engine.specs import DatasetSpec, load_json
from tools.export_dashboard import ROOT, export

DATASET_ID = re.compile(r"[a-z0-9_]+")


def s3_uri(value: str, prefix: bool = False) -> str:
    parsed = urlparse(value)
    if parsed.scheme != "s3" or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError(f"유효하지 않은 S3 URI: {value}")
    if not prefix and not parsed.path.strip("/"):
        raise ValueError(f"S3 객체 경로가 필요합니다: {value}")
    return value.rstrip("/") + ("/" if prefix else "")


def aws(*args: str) -> None:
    subprocess.run(["aws", *args, "--only-show-errors"], check=True)


def download_prefix(uri: str, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    aws("s3", "sync", s3_uri(uri, True), str(target))


def upload_prefix(source: Path, uri: str) -> None:
    if source.is_dir():
        aws("s3", "sync", str(source), s3_uri(uri, True))


def run(config_path: Path) -> Path:
    cfg = load_json(config_path)
    required = ("dataset_spec_s3_uri", "hf_weights_s3_prefix", "ml_weights_s3_prefix",
                "train_runs_s3_prefix", "runs_s3_prefix", "web_exports_s3_prefix")
    missing = [key for key in required if not cfg.get(key)]
    if missing:
        raise ValueError(f"S3 설정 누락: {missing}")
    for key in required:
        s3_uri(cfg[key], key.endswith("_prefix"))
    hf_missing_policy = cfg.get("hf_missing_policy", "s3_then_hub")
    if hf_missing_policy not in {"s3_only", "s3_then_hub"}:
        raise ValueError("hf_missing_policy는 s3_only 또는 s3_then_hub여야 합니다")

    with tempfile.TemporaryDirectory(prefix="tsb-spec-") as directory:
        downloaded = Path(directory) / "dataset.json"
        aws("s3", "cp", cfg["dataset_spec_s3_uri"], str(downloaded))
        ds = DatasetSpec(load_json(downloaded), downloaded)
        if not DATASET_ID.fullmatch(ds.dataset_id):
            raise ValueError("dataset_id는 영문 소문자·숫자·밑줄만 허용합니다")
        if not ds.raw["source"].get("s3_uri") or not ds.raw["source"].get("sha256"):
            raise ValueError("Fargate 데이터셋 JSON에는 source.s3_uri와 sha256이 필요합니다")
        dataset_path = ROOT / "configs/datasets" / f"{ds.dataset_id}.json"
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        dataset_path.write_bytes(downloaded.read_bytes())

    download_prefix(cfg["hf_weights_s3_prefix"], ROOT / "model_store/hf")
    resume = cfg.get("resume_train_s3_prefix")
    if resume:
        download_prefix(cfg["ml_weights_s3_prefix"], ROOT / "model_store/trained")
        download_prefix(resume, ROOT / "runs/imported_train")

    existing = set((ROOT / "runs/full38").glob(f"{ds.dataset_id}_*"))
    train_existing = {name: set((ROOT / "runs" / name).glob("*"))
                      for name in ("full38_ml_train", "full38_ml_resume_train")}
    train_outputs: list[str] = []
    command = [os.environ.get("TSB_PYTHON_ML", str(ROOT / ".venv-ml/bin/python")),
               "-m", "tools.run_all_models", "--run",
               "--dataset", str(dataset_path.relative_to(ROOT))]
    if hf_missing_policy == "s3_only":
        command.append("--no-auto-fetch")
    if resume:
        command += ["--resume-train-dir", "runs/imported_train"]
    completed = subprocess.run(command, cwd=ROOT, check=False)
    for name, old in train_existing.items():
        for train_dir in set((ROOT / "runs" / name).glob("*")) - old:
            if train_dir.is_dir():
                prefix = s3_uri(cfg["train_runs_s3_prefix"], True)
                if name == "full38_ml_resume_train":
                    prefix += "resume/"
                train_prefix = prefix + train_dir.name + "/"
                upload_prefix(train_dir, train_prefix)
                train_outputs.append(train_prefix)
    created = set((ROOT / "runs/full38").glob(f"{ds.dataset_id}_*")) - existing
    if len(created) != 1:
        raise RuntimeError(f"새 실행 디렉터리 식별 실패: {sorted(map(str, created))}")
    run_dir = created.pop()
    result_prefix = s3_uri(cfg["runs_s3_prefix"], True) + run_dir.name + "/"
    upload_prefix(run_dir, result_prefix)
    upload_prefix(ROOT / "model_store/trained" / ds.dataset_id,
                  s3_uri(cfg["ml_weights_s3_prefix"], True) + ds.dataset_id + "/")
    if completed.returncode:
        raise RuntimeError(f"모델 작업 실패(exit={completed.returncode}); 로그: {result_prefix}")

    if hf_missing_policy == "s3_then_hub":
        # fetch_missing_models only installs files matching the pinned SHA-256.
        # Cache the complete verified tree so later tasks can use S3 alone.
        aws("s3", "sync", str(ROOT / "model_store/hf"),
            s3_uri(cfg["hf_weights_s3_prefix"], True), "--exclude", "*.fetch.lock")

    combined = run_dir / "combined"
    manifest = load_json(combined / "manifest.json")
    if len(manifest.get("models", {})) != 38 or any(
            record.get("status") != "completed" for record in manifest["models"].values()):
        raise RuntimeError("38개 모델이 모두 완료되지 않아 웹 결과를 게시하지 않습니다")
    with tempfile.TemporaryDirectory(prefix="tsb-web-") as directory:
        web = Path(directory)
        export(dataset_path, combined, web)
        web_prefix = s3_uri(cfg["web_exports_s3_prefix"], True) + ds.dataset_id + "/"
        upload_prefix(web / "data" / ds.dataset_id, web_prefix + run_dir.name + "/")
        pointer = {"dataset_id": ds.dataset_id, "run_id": run_dir.name,
                   "index_entry": load_json(web / "data/index.json")["datasets"][0]}
        pointer_path = web / "LATEST.json"
        pointer_path.write_text(json.dumps(pointer, ensure_ascii=False, indent=2) + "\n")
        receipt = {
            "dataset_id": ds.dataset_id,
            "run_id": run_dir.name,
            "input": {"dataset_spec_s3_uri": cfg["dataset_spec_s3_uri"],
                      "source_s3_uri": ds.raw["source"]["s3_uri"],
                      "source_sha256": ds.raw["source"]["sha256"],
                      "hf_missing_policy": hf_missing_policy},
            "output": {"run_s3_prefix": result_prefix,
                       "forecasts_s3_uri": result_prefix + "combined/forecasts.parquet",
                       "metrics_s3_uri": result_prefix + "combined/metrics_common.parquet",
                       "manifest_s3_uri": result_prefix + "combined/manifest.json",
                       "ml_weights_s3_prefix": s3_uri(cfg["ml_weights_s3_prefix"], True)
                                                + ds.dataset_id + "/",
                       "train_runs_s3_prefixes": train_outputs,
                       "web_summary_s3_uri": web_prefix + run_dir.name + "/summary.json",
                       "web_latest_s3_uri": web_prefix + "LATEST.json"},
        }
        receipt_path = web / "OUTPUT.json"
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        aws("s3", "cp", str(receipt_path), result_prefix + "OUTPUT.json")
        aws("s3", "cp", str(pointer_path), web_prefix + "LATEST.json")
    print(json.dumps({"run": result_prefix, "web_run": run_dir.name}, ensure_ascii=False), flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="컨테이너 내부의 S3 경로 JSON")
    parser.add_argument("--config-s3-uri", default=os.getenv("TSB_STORAGE_CONFIG_S3_URI"),
                        help="설정 JSON의 S3 URI")
    args = parser.parse_args()
    if bool(args.config) == bool(args.config_s3_uri):
        parser.error("--config 또는 --config-s3-uri 중 하나만 지정하세요")
    if args.config_s3_uri:
        with tempfile.TemporaryDirectory(prefix="tsb-config-") as directory:
            path = Path(directory) / "storage.json"
            aws("s3", "cp", s3_uri(args.config_s3_uri), str(path))
            run(path)
    else:
        run(Path(args.config))


if __name__ == "__main__":
    main()
