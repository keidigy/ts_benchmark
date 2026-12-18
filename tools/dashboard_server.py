"""Serve the latest completed benchmark runs to the React dashboard.

Forecast Parquet remains the source of truth. JSON is generated once per run in
the ignored runs/dashboard_cache directory and never needs a manual export.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pandas as pd

from engine.specs import DatasetSpec, canonical_hash, load_json
from tools.export_dashboard import EXPORT_VERSION, ROOT, export

DATASET_ID = re.compile(r"^[a-z0-9_]+$")
MONTH = re.compile(r"^\d{4}-\d{2}$")


class DashboardData:
    def __init__(self, root: Path = ROOT):
        self.root = root
        self.lock = threading.Lock()

    def latest(self, dataset_id: str) -> tuple[DatasetSpec, Path, dict] | None:
        if not DATASET_ID.fullmatch(dataset_id):
            return None
        ds_path = self.root / "configs/datasets" / f"{dataset_id}.json"
        if not ds_path.is_file():
            return None
        ds = DatasetSpec(load_json(ds_path), ds_path)
        candidates = sorted((self.root / "runs/full38").glob(f"{dataset_id}_*/combined/manifest.json"),
                            key=lambda path: path.stat().st_mtime, reverse=True)
        for path in candidates:
            manifest = load_json(path)
            if (manifest.get("mode") == "merged_backtest"
                    and manifest.get("dataset_id") == dataset_id
                    and manifest.get("dataset_spec_hash") == canonical_hash(ds.raw)
                    and manifest.get("models")
                    and all(m.get("status") == "completed" for m in manifest["models"].values())
                    and (path.parent / "forecasts.parquet").is_file()):
                return ds, path.parent, manifest
        return None

    def index(self) -> dict:
        entries = []
        for path in sorted((self.root / "configs/datasets").glob("*.json")):
            found = self.latest(path.stem)
            if not found:
                continue
            ds, run_dir, manifest = found
            test = ds.split("test")
            ids = pd.read_parquet(run_dir / "forecasts.parquet", columns=["item_id", "target_name"])
            entries.append({"id": ds.dataset_id,
                            "label": ds.dataset_id.replace("epf_", "EPF ").upper(),
                            "description": ds.raw.get("description", ""),
                            "testStart": str(test[0])[:10], "testEnd": str(test[1])[:10],
                            "models": len(manifest["models"]),
                            "series": len(ids.drop_duplicates()),
                            "lookbackSteps": ds.backtest["max_context_steps"]})
        return {"datasets": entries}

    def cached_file(self, dataset_id: str, parts: list[str]) -> Path | None:
        found = self.latest(dataset_id)
        if not found:
            return None
        ds, run_dir, manifest = found
        cache_key = canonical_hash([EXPORT_VERSION, manifest["dataset_spec_hash"], manifest["data_sha256"],
                                    str(run_dir.resolve())])[:16]
        cache_root = self.root / "runs/dashboard_cache" / cache_key
        target = cache_root / "data" / dataset_id / Path(*parts)
        if not target.is_file():
            with self.lock:
                if not target.is_file():
                    export(ds.path, run_dir, cache_root)
        return target if target.is_file() else None


def handler(data: DashboardData):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            if path == "/api/data/index.json":
                self._json(data.index())
                return
            match = re.fullmatch(r"/api/data/([a-z0-9_]+)/(summary\.json|months/(\d{4}-\d{2})\.json)", path)
            if not match:
                self.send_error(404)
                return
            dataset_id, relative, month = match.groups()
            if month and not MONTH.fullmatch(month):
                self.send_error(404)
                return
            target = data.cached_file(dataset_id, relative.split("/"))
            if not target:
                self.send_error(404)
                return
            body = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), handler(DashboardData()))
    print(f"Dashboard data API listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
