"""예시용 합성 데이터 생성 (일별 수요, 3개 시계열, 미래 공변량 행 포함)."""
from pathlib import Path

import numpy as np
import pandas as pd


def make(path: str = "data/sample_daily_demand.csv", seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", "2026-01-14", freq="D")     # 2026-01-01 이후는 미래 공변량만 존재
    rows = []
    for plant, item, region, base in [("P1", "A", "KR-S", 120), ("P1", "B", "KR-S", 60), ("P2", "A", "KR-C", 90)]:
        t = np.arange(len(dates))
        holiday = ((dates.day_of_week == 6) | (dates.day_of_year % 45 == 0)).astype(int)
        promo = (rng.random(len(dates)) < 0.08).astype(float)
        demand = (base + 0.02 * t + 15 * np.sin(2 * np.pi * dates.day_of_week / 7)
                  - 25 * holiday + 30 * promo + rng.normal(0, 6, len(dates)))
        inventory = 500 - np.cumsum(rng.normal(0, 3, len(dates)))
        df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "plant": plant, "item": item, "region": region,
                           "demand": np.round(np.maximum(demand, 0), 1), "is_holiday": holiday,
                           "promo_plan": promo, "inventory": np.round(inventory, 1)})
        future = dates > "2025-12-31"
        df.loc[future, ["demand", "inventory"]] = np.nan
        df = df.drop(index=rng.choice(np.where(~future)[0], 3, replace=False))   # 누락 시각 예시
        df.loc[rng.choice(df.index[~future[df.index]], 4, replace=False), "demand"] = np.nan  # 결측 예시
        rows.append(df)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(out, index=False)
    return out


if __name__ == "__main__":
    print(make())
