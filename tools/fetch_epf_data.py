"""고정된 AutoGluon/fev EPF 배포본 5개를 받아 엔진용 긴 형식 Parquet으로 변환한다.

    python tools/fetch_epf_data.py

원본은 data/epf/source/, 변환본은 data/epf/에 보관한다. 이미 받은 원본은
SHA-256을 재검사하고 재사용한다. 원본과 변환본은 라이선스가 'other-open'인
외부 데이터이므로 Git에 넣지 않는다.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "epf"
REPO = "autogluon/fev_datasets"
REVISION = "721e58aad9b2d524327f3b8ec5a6b938d00da24f"
MARKETS = {
    "be": {
        "sha256": "bc2510dbd25ba670253a36810c30b6c7f1dde033234398b2f8ba9c24734974d8",
        "columns": {"target": "price", "System load forecast": "fr_load_forecast", "Generation forecast": "fr_generation_forecast"},
    },
    "de": {
        "sha256": "2c05a5f455cb4be0069e99fe279d8b2d51b5ec265c2eb47c92f228e4c2fc1f04",
        "columns": {"target": "price", "Ampirion Load Forecast": "amprion_load_forecast", "PV+Wind Forecast": "wind_solar_forecast"},
    },
    "fr": {
        "sha256": "ad38ffd01a834b781b640f224f7460d0112a3ca0c419b9043cda196a20efb9ac",
        "columns": {"target": "price", "System load forecast": "load_forecast", "Generation forecast": "generation_forecast"},
    },
    "np": {
        "sha256": "16c7722e8fc3905cccf3652e2a3982133dc0f7ba99d1c83782fe0a8c84de0a7c",
        "columns": {"target": "price", "Grid load forecast": "grid_load_forecast", "Wind power forecast": "wind_forecast"},
    },
    "pjm": {
        "sha256": "1209b817dff293cfbef895e1dc0deced044f1a7b227bbce2711f1697e0b2d947",
        "columns": {"target": "price", "System load forecast": "system_load_forecast", "Zonal COMED load foecast": "comed_load_forecast"},
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_source(market: str, expected: str) -> tuple[Path, str]:
    source_dir = OUT / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    path = source_dir / f"epf_{market}.parquet"
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/epf_{market}/train-00000-of-00001.parquet"
    if not path.exists():
        temp = path.with_suffix(".download")
        request = urllib.request.Request(url, headers={"User-Agent": "ts_benchmark/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=90) as response, temp.open("wb") as output:
                shutil.copyfileobj(response, output)
            if sha256(temp) != expected:
                raise ValueError(f"{market}: 다운로드 파일의 SHA-256이 고정값과 다름")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{market}: 원본 SHA-256 불일치: {actual}")
    return path, url


def convert(market: str, path: Path, column_map: dict[str, str]) -> dict:
    source = pd.read_parquet(path)
    expected_columns = {"id", "timestamp", *column_map}
    if len(source) != 1 or set(source.columns) != expected_columns or source.iloc[0]["id"] != market.upper():
        raise ValueError(f"{market}: 예상한 단일 시계열 또는 컬럼 계약과 다름")
    row = source.iloc[0]
    timestamps = pd.DatetimeIndex(pd.to_datetime(row["timestamp"]))
    if len(timestamps) != 52416 or timestamps.has_duplicates or timestamps.tz is not None:
        raise ValueError(f"{market}: 시각 수, 중복 또는 시간대 형식이 예상과 다름")
    if not (timestamps[1:] - timestamps[:-1] == pd.Timedelta(hours=1)).all():
        raise ValueError(f"{market}: 시간 단위 격자가 불규칙함")
    normalized = pd.DataFrame({"timestamp": timestamps, "market": market.upper()})
    for old, new in column_map.items():
        values = np.asarray(row[old], dtype="float64")
        if len(values) != len(timestamps) or not np.isfinite(values).all():
            raise ValueError(f"{market}: {old} 길이 또는 결측·무한대 값 오류")
        normalized[new] = values
    ordered = ["timestamp", "market", "price", *[v for v in column_map.values() if v != "price"]]
    normalized = normalized[ordered]
    output = OUT / f"epf_{market}.parquet"
    temp = output.with_suffix(".parquet.tmp")
    normalized.to_parquet(temp, index=False)
    temp.replace(output)
    return {
        "market": market.upper(), "rows": len(normalized),
        "start": str(timestamps.min()), "end": str(timestamps.max()),
        "columns": ordered, "negative_price_rows": int((normalized["price"] < 0).sum()),
        "source_sha256": sha256(path), "normalized_sha256": sha256(output),
        "source_file": path.relative_to(ROOT).as_posix(),
        "normalized_file": output.relative_to(ROOT).as_posix(),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for market, spec in MARKETS.items():
        source, url = get_source(market, spec["sha256"])
        entry = convert(market, source, spec["columns"])
        entry["source_url"] = url
        entries.append(entry)
        print(f"{market.upper()}: {entry['rows']:,} rows, {entry['start']} – {entry['end']}")
    manifest = {
        "source": f"https://huggingface.co/datasets/{REPO}",
        "source_revision": REVISION,
        "upstream": "https://zenodo.org/records/4624805",
        "license_note": "Zenodo/FEV 표기 other-open; 원본 파일을 저장소에 재배포하지 않음",
        "timestamp_note": "원 벤치마크가 DST 변경일도 하루 24개가 되도록 만든 현지 벽시계 라벨",
        "datasets": entries,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
