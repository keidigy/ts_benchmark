"""전처리의 집계·캐시·시점별 입력 보정·평가값 보존을 검증한다."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from engine.data import actuals_after, load_and_prepare, slice_at, train_slice
from engine.evaluate import quality_gate
from engine.preprocess import preprocess_dataset
from engine.specs import DatasetSpec, SpecError
from engine.run_job import run
from tests import fakes
from tools.make_sample_data import make


class PreprocessTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        (self.base / "data").mkdir()
        times = pd.date_range("2025-01-01 00:00", periods=72, freq="5min")
        raw = pd.DataFrame({"ts": times, "site": "A", "load": [10 + i / 10 for i in range(72)],
                            "energy": 1.0, "past": 30.0})
        raw.loc[raw.ts.between("2025-01-01 01:00", "2025-01-01 01:10"), "load"] = 200
        raw = raw[~raw.ts.between("2025-01-01 03:15", "2025-01-01 03:25")]
        raw.to_csv(self.base / "data/raw.csv", index=False)
        self.raw = raw
        self.spec = {
            "spec_version": "1.0", "dataset_id": "five_min_demo",
            "source": {"type": "file", "format": "csv", "path": "data/raw.csv"},
            "schema": {"timestamp_column": "ts", "timezone": "Asia/Seoul", "frequency": "15min",
                       "series_id_columns": ["site"],
                       "targets": [{"column": "load"}, {"column": "energy"}],
                       "covariates": {"known_future": [], "past_only": [{"column": "past"}], "static": []}},
            "quality": {"missing_timestamp_policy": "insert_nan", "missing_target_policy": "keep"},
            "forecast": {"horizon": 2, "quantile_levels": [0.1, 0.5, 0.9]},
            "splits": {"train": {"start": "2025-01-01T00:15", "end": "2025-01-01T02:00"},
                       "validation": {"start": "2025-01-01T02:15", "end": "2025-01-01T03:00"},
                       "test": {"start": "2025-01-01T03:15", "end": "2025-01-01T06:00"}},
            "preprocess": {"raw_frequency": "5min", "timestamp": {"label": "start", "snap_tolerance": "30s"},
                           "dedupe": "error",
                           "resample": {"to": "15min", "agg": {"load": "mean", "energy": "sum", "past": "last"},
                                        "min_valid_ratio": 1.0},
                           "gaps": {"target": {"method": "ffill", "max_gap_steps": 1}, "long_gap": "keep_nan"},
                           "outliers": {"method": "train_mad", "fit_on": "train", "threshold": 6,
                                        "action": "mask_model"},
                           "covariate_alignment": {"past": {"method": "ffill", "max_gap_steps": 1}}}}

    def tearDown(self):
        self.temp.cleanup()

    def test_resample_cache_and_causal_inputs(self):
        ds = DatasetSpec(self.spec)
        path, manifest = preprocess_dataset(ds, self.base)
        df = pd.read_parquet(path)
        self.assertEqual(len(df), 24)
        first = df.loc[df.ts == pd.Timestamp("2025-01-01 00:15")].iloc[0]
        self.assertAlmostEqual(first.load, 10.1)
        self.assertEqual(first.energy, 3)
        missing = df.loc[df.ts == pd.Timestamp("2025-01-01 03:30")].iloc[0]
        self.assertTrue(pd.isna(missing.load))
        self.assertEqual(missing.past, 30)
        self.assertEqual(manifest["report"]["target_missing"]["load"], 1)
        self.assertGreaterEqual(manifest["report"]["outliers_flagged"]["load"], 1)
        self.assertEqual(preprocess_dataset(ds, self.base)[0], path)

        prepared = load_and_prepare(ds, self.base, path)
        origin = pd.Timestamp("2025-01-01 03:45")
        context = slice_at(prepared, ds, origin).context.set_index("timestamp")
        self.assertEqual(context.loc[pd.Timestamp("2025-01-01 03:30"), "load"],
                         context.loc[pd.Timestamp("2025-01-01 03:15"), "load"])
        self.assertNotEqual(context.loc[pd.Timestamp("2025-01-01 01:15"), "load"], 200)
        self.assertEqual(prepared.frame.loc[prepared.frame.timestamp == pd.Timestamp("2025-01-01 01:15"), "load"].iloc[0], 200)
        self.assertEqual(len(actuals_after(prepared, ds, pd.Timestamp("2025-01-01 03:15")).query("target_name == 'load'")), 1)

        changed = self.raw.copy()
        changed.loc[changed.ts == pd.Timestamp("2025-01-01 05:00"), "load"] = 999
        changed.to_csv(self.base / "data/raw.csv", index=False)
        path2, _ = preprocess_dataset(ds, self.base)
        self.assertNotEqual(path2, path)
        before = context.loc[context.index <= origin, "load"].tolist()
        after = slice_at(load_and_prepare(ds, self.base, path2), ds, origin).context.set_index("timestamp")["load"].tolist()
        self.assertEqual(before, after)

    def test_rejects_future_covariate_alignment(self):
        bad = copy.deepcopy(self.spec)
        bad["preprocess"]["covariate_alignment"] = {"future_weather": {"method": "interpolate"}}
        with self.assertRaisesRegex(SpecError, "past_only"):
            DatasetSpec(bad)

    def test_snap_dedupe_and_long_gap(self):
        duplicate = self.raw.iloc[[0]].copy()
        duplicate["ts"] = pd.Timestamp("2025-01-01 00:00:20")
        duplicate["load"] = 77.0
        raw = pd.concat([self.raw, duplicate], ignore_index=True)
        raw = raw[~raw.ts.between("2025-01-01 03:30", "2025-01-01 03:40")]
        raw.to_csv(self.base / "data/raw.csv", index=False)
        spec = copy.deepcopy(self.spec)
        spec["preprocess"]["dedupe"] = "last"
        ds = DatasetSpec(spec)
        path, manifest = preprocess_dataset(ds, self.base)
        self.assertEqual(manifest["report"]["timestamps_snapped"], 1)
        self.assertEqual(manifest["report"]["duplicates_dropped"], 1)
        first = pd.read_parquet(path).iloc[0]
        self.assertAlmostEqual(first.load, (77 + 10.1 + 10.2) / 3)
        prepared = load_and_prepare(ds, self.base, path)
        ctx = slice_at(prepared, ds, pd.Timestamp("2025-01-01 04:15")).context.set_index("timestamp")
        self.assertFalse(pd.isna(ctx.loc[pd.Timestamp("2025-01-01 03:30"), "load"]))
        self.assertTrue(pd.isna(ctx.loc[pd.Timestamp("2025-01-01 03:45"), "load"]))

    def test_run_job_records_preprocess(self):
        (self.base / "configs" / "datasets").mkdir(parents=True)
        (self.base / "configs" / "models").mkdir()
        (self.base / "configs" / "jobs").mkdir()
        (self.base / "configs" / "datasets" / "five_min_demo.json").write_text(json.dumps(self.spec), "utf-8")
        job = {"spec_version": "1.0", "job_id": "prep_smoke", "mode": "train",
               "dataset": "configs/datasets/five_min_demo.json", "model_registry_dir": "configs/models", "models": []}
        (self.base / "configs" / "jobs" / "prep_smoke.json").write_text(json.dumps(job), "utf-8")
        output = run("configs/jobs/prep_smoke.json", self.base)
        manifest = json.loads((output / "manifest.json").read_text("utf-8"))
        self.assertEqual(manifest["preprocess"]["report"]["rows_written"], 24)
        self.assertEqual(manifest["data_sha256"], manifest["preprocess"]["processed_sha256"])

    def test_backtest_uses_processed_data(self):
        fakes.install()
        root = Path(__file__).resolve().parents[1]
        (self.base / "configs" / "datasets").mkdir(parents=True)
        (self.base / "configs" / "models").mkdir()
        (self.base / "configs" / "jobs").mkdir()
        (self.base / "configs" / "datasets" / "five_min_demo.json").write_text(json.dumps(self.spec), "utf-8")
        model = json.loads((root / "configs/models/ag_seasonal_naive.json").read_text("utf-8"))
        model["runtime"]["python_packages"] = {}
        (self.base / "configs" / "models" / "ag_seasonal_naive.json").write_text(json.dumps(model), "utf-8")
        job = {"spec_version": "1.0", "job_id": "prep_backtest", "mode": "backtest",
               "dataset": "configs/datasets/five_min_demo.json", "model_registry_dir": "configs/models",
               "models": ["ag_seasonal_naive"], "baseline_model": "ag_seasonal_naive"}
        (self.base / "configs" / "jobs" / "prep_backtest.json").write_text(json.dumps(job), "utf-8")
        output = run("configs/jobs/prep_backtest.json", self.base)
        manifest = json.loads((output / "manifest.json").read_text("utf-8"))
        self.assertIn(manifest["models"]["ag_seasonal_naive"]["status"], {"completed", "completed_with_failures"})
        self.assertTrue((output / "forecasts.csv").exists())

    def test_missing_target_forecast_is_rejected(self):
        ds = DatasetSpec(self.spec)
        path, _ = preprocess_dataset(ds, self.base)
        sl = slice_at(load_and_prepare(ds, self.base, path), ds, pd.Timestamp("2025-01-01 04:00"))
        times = pd.date_range("2025-01-01 04:15", periods=2, freq="15min")
        pred = pd.DataFrame({"item_id": ["A"] * 2, "target_name": ["load"] * 2,
                             "target_time": times, "mean": [11.0] * 2, "p10": [10.0] * 2,
                             "p50": [11.0] * 2, "p90": [12.0] * 2})
        _, errors = quality_gate(pred, sl, ds)
        self.assertTrue(any("예측 대상 누락" in e for e in errors))

    def test_crossed_quantiles_are_rearranged_and_counted(self):
        ds = DatasetSpec(self.spec)
        path, _ = preprocess_dataset(ds, self.base)
        sl = slice_at(load_and_prepare(ds, self.base, path), ds, pd.Timestamp("2025-01-01 04:00"))
        times = pd.date_range("2025-01-01 04:15", periods=2, freq="15min")
        pred = pd.DataFrame([
            {"item_id": "A", "target_name": target, "target_time": timestamp,
             "mean": 11.0, "p10": 11.2 if target == "load" and i == 0 else 10.0,
             "p50": 11.0, "p90": 12.0}
            for target in ds.targets for i, timestamp in enumerate(times)
        ])
        fixed, errors = quality_gate(pred, sl, ds)
        self.assertEqual(errors, [])
        self.assertEqual(fixed.attrs["quantile_rearranged_rows"], 1)
        self.assertEqual(fixed.loc[0, ["p10", "p50", "p90"]].tolist(), [11.0, 11.2, 12.0])
        self.assertEqual(pred.loc[0, "p10"], 11.2)

    def test_sample_missing_targets_preserve_actuals_and_past_context(self):
        root = Path(__file__).resolve().parents[1]
        make(str(self.base / "data/sample_daily_demand.csv"))
        ds = DatasetSpec(json.loads((root / "configs/datasets/sample_daily_demand.json").read_text("utf-8")))
        path, manifest = preprocess_dataset(ds, self.base)
        prepared = load_and_prepare(ds, self.base, path)
        self.assertEqual(manifest["report"]["timestamps_inserted"], 9)
        self.assertEqual(prepared.report["target_values_filled"], 0)
        missing_date = pd.Timestamp("2023-03-05")
        source_row = prepared.frame[(prepared.frame.item_id == "P1|A") & (prepared.frame.timestamp == missing_date)]
        model_frame = train_slice(prepared, ds)
        model_row = model_frame[(model_frame.item_id == "P1|A") & (model_frame.timestamp == missing_date)]
        self.assertTrue(pd.isna(source_row.demand.iloc[0]))
        self.assertFalse(pd.isna(model_row.demand.iloc[0]))
        actuals = actuals_after(prepared, ds, pd.Timestamp("2025-07-07"))
        self.assertFalse(((actuals.item_id == "P1|A") & (actuals.target_time == pd.Timestamp("2025-07-08"))).any())

        origin = pd.Timestamp("2025-06-29")
        before = slice_at(prepared, ds, origin).context
        raw_path = self.base / "data/sample_daily_demand.csv"
        raw = pd.read_csv(raw_path)
        raw.loc[(raw.plant == "P1") & (raw.item == "A") & (raw.date == "2025-07-01"), "demand"] = 9999.0
        raw.to_csv(raw_path, index=False)
        changed_path, _ = preprocess_dataset(ds, self.base)
        self.assertNotEqual(changed_path, path)
        after = slice_at(load_and_prepare(ds, self.base, changed_path), ds, origin).context
        pd.testing.assert_frame_equal(before, after)


if __name__ == "__main__":
    unittest.main()
