"""Create the minimal Docker build context without data or model weights."""
from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def package(output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as archive:
        archive.add(ROOT / "deploy/compute.Dockerfile", "ts_benchmark_compute/Dockerfile")
        for name in ("deploy/README.md", "deploy/INFERENCE_RUNBOOK.md",
                     "deploy/submit_fargate.py", "deploy/run.sample.json",
                     "deploy/ecs-task.sample.json",
                     "configs/deployment/storage.sample.json"):
            archive.add(ROOT / name, Path("ts_benchmark_compute") / name)
        for folder in ("engine", "tools", "requirements", "configs/models"):
            for path in (ROOT / folder).rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                    archive.add(path, Path("ts_benchmark_compute") / path.relative_to(ROOT))
        archive.add(ROOT / "configs/fm_training_data.json",
                    "ts_benchmark_compute/configs/fm_training_data.json")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/ts_benchmark_compute_context.tar.gz")
    args = parser.parse_args()
    print(package(ROOT / args.output))


if __name__ == "__main__":
    main()
