"""Extended quantile projection and interval calibration checks."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from engine.adapters.hf_array import DECILES, project_quantile
from engine.evaluate import score
from engine.specs import DatasetSpec


ROOT = Path(__file__).resolve().parents[1]


class QuantileExtensionTests(unittest.TestCase):
    def test_fixed_deciles_interpolate_and_extend_tails(self):
        values = np.arange(10, 100, 10, dtype=float)
        self.assertAlmostEqual(float(project_quantile(values, DECILES, 0.05)), 5)
        self.assertAlmostEqual(float(project_quantile(values, DECILES, 0.33)), 33)
        self.assertAlmostEqual(float(project_quantile(values, DECILES, 0.66)), 66)
        self.assertAlmostEqual(float(project_quantile(values, DECILES, 0.95)), 95)
        self.assertAlmostEqual(float(project_quantile(values, DECILES, 0.5)), 50)

    def test_coverage_deviation_uses_absolute_percentage_point_error(self):
        raw = json.loads((ROOT / "configs/datasets/sample_daily_demand.json").read_text())
        raw["forecast"]["quantile_levels"] = [0.05, 0.1, 0.33, 0.5, 0.66, 0.9, 0.95]
        ds = DatasetSpec(raw)
        frame = pd.DataFrame({"model_id": ["test"] * 4, "target_name": ["demand"] * 4,
                              "actual": [0, 1, 2, 3], "mean": [1.5] * 4,
                              "p5": [-1] * 4, "p10": [-0.5] * 4,
                              "p33": [1] * 4, "p50": [1.5] * 4,
                              "p66": [2] * 4, "p90": [3] * 4, "p95": [4] * 4})
        row = score(frame, ds, ["model_id", "target_name"]).iloc[0]
        self.assertAlmostEqual(row.coverage_33, 0.5)
        self.assertAlmostEqual(row.coverage_dev_33, 0.17)
        self.assertAlmostEqual(row.coverage_90, 1.0)
        self.assertAlmostEqual(row.coverage_dev_90, 0.10)
        self.assertAlmostEqual(row.interval_coverage, 1.0)
        self.assertAlmostEqual(row.interval_nominal, 0.8)


if __name__ == "__main__":
    unittest.main()
