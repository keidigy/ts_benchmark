"""Package only the dashboard and its deployment helpers for a web EC2."""
from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def package(output: Path) -> Path:
    dashboard = ROOT / "dashboard"
    files = [dashboard / name for name in ("index.html", "package.json", "package-lock.json",
                                           "vite.config.js")]
    files += list((dashboard / "src").rglob("*"))
    files += [path for path in (dashboard / "public").rglob("*")
              if "data" not in path.relative_to(dashboard / "public").parts]
    files += list((ROOT / "web").glob("*"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for path in files:
            if path.is_file():
                name = path.relative_to(dashboard) if path.is_relative_to(dashboard) else path.name
                archive.write(path, Path("ts_benchmark_web") / name)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/ts_benchmark_web.zip")
    args = parser.parse_args()
    print(package(ROOT / args.output))


if __name__ == "__main__":
    main()
