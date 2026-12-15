"""[인터넷 가능한 승인 환경 전용] Hugging Face Hub 모델을 커밋 고정으로 내려받고 반입용 해시 목록을 만든다.

  python tools/fetch_hf_model.py --repo amazon/chronos-2 --revision main --out transfer/models \
      --model-spec configs/models/hf_chronos2.json

1) revision(브랜치/태그)을 40자리 커밋 해시로 고정
2) 필요한 파일만 snapshot_download
3) 파일별 sha256을 계산해 artifact_manifest.json 작성, --model-spec이 있으면 artifact 블록 갱신
운영 서버에서는 이 스크립트를 쓰지 않는다 (engine.registry.verify_artifact가 해시만 재검증).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

DEFAULT_PATTERNS = ["config.json", "*.safetensors", "*.json", "*.yaml", "README.md", "LICENSE*"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--out", default="transfer/models")
    ap.add_argument("--patterns", nargs="*", default=DEFAULT_PATTERNS)
    ap.add_argument("--model-spec")
    a = ap.parse_args()

    commit = HfApi().model_info(a.repo, revision=a.revision).sha          # 커밋 해시로 고정
    rel_dir = Path("model_store/hf") / a.repo.replace("/", "__") / commit
    local = Path(snapshot_download(repo_id=a.repo, revision=commit, local_dir=Path(a.out) / rel_dir,
                                   allow_patterns=a.patterns))
    files = [{"path": p.relative_to(local).as_posix(), "sha256": sha256(p), "bytes": p.stat().st_size}
             for p in sorted(local.rglob("*")) if p.is_file() and ".cache" not in p.parts]
    manifest = {"source": "huggingface_hub", "repo_id": a.repo, "revision": commit, "local_dir": rel_dir.as_posix(),
                "files": files}
    (local / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2), "utf-8")

    if a.model_spec:
        spec_path = Path(a.model_spec)
        weights = [f for f in files if f["path"].endswith((".json", ".safetensors", ".yaml")) and f["path"] != "artifact_manifest.json"]
        stem = spec_path.stem.removesuffix("_cov")
        for pair_path in (spec_path.with_name(stem + ".json"), spec_path.with_name(stem + "_cov.json")):
            if not pair_path.exists():
                continue
            spec = json.loads(pair_path.read_text("utf-8"))
            if spec.get("artifact", {}).get("repo_id") != a.repo:
                raise ValueError(f"{pair_path}: artifact.repo_id와 --repo가 다름")
            spec["artifact"].update(revision=commit, local_dir=rel_dir.as_posix(),
                                    files=[{"path": f["path"], "sha256": f["sha256"]} for f in weights])
            pair_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
