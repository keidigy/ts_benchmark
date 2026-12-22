"""공변량 분리와 6개 HF FM의 공개 API 입출력 계약을 경량 모의 객체로 확인."""
from __future__ import annotations

import contextlib
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from engine.adapters.hf_additional import (
    Moirai2Adapter, T0GammaAdapter, TiRex2Adapter, TimesFM3Adapter, TimestralAdapter, Toto2Adapter,
)
from engine.data import Prepared, Slice, slice_at
from engine.registry import adapter_class, load_registry
from engine.specs import DatasetSpec, SpecError

ROOT = Path(__file__).resolve().parents[1]
REG = load_registry(ROOT / 'configs/models')
DS = DatasetSpec(json.loads((ROOT / 'configs/datasets/sample_daily_demand.json').read_text()))


def adapter(mid, cls):
    return cls(REG[mid], DS, ROOT)


class TestVariants(unittest.TestCase):
    def test_registry_pairs_and_covariates(self):
        paired = ['ag_direct_tabular', 'ag_recursive_tabular', 'ag_deepar', 'ag_tft',
                  'ag_per_step_tabular', 'ag_patch_tst', 'ag_tide', 'ag_wavenet',
                  'hf_chronos2', 'hf_chronos3_small', 'hf_tirex2', 'hf_t0_gamma',
                  'hf_timestral_209m', 'hf_timesfm3', 'hf_toto2']
        for mid in paired:
            plain, cov = REG[mid], REG[mid + '_cov']
            adapter_class(plain); adapter_class(cov)
            for key in ('known_future_covariates', 'past_covariates', 'static_features'):
                self.assertFalse(plain['capabilities'][key], mid)
            self.assertTrue(any(cov['capabilities'][k] for k in
                                ('known_future_covariates', 'past_covariates', 'static_features')), mid)
            self.assertEqual(plain['adapter'], cov['adapter'])
        for mid in ('ag_seasonal_naive', 'ag_dlinear', 'ag_simple_feed_forward',
                    'ag_ets', 'ag_auto_arima', 'ag_auto_ets', 'ag_theta', 'hf_moirai2'):
            self.assertNotIn(mid + '_cov', REG)
        self.assertFalse(REG['hf_toto2_cov']['capabilities']['past_covariates'])
        job = json.loads((ROOT / 'configs/examples/epf_de_all_models_backtest.sample.json').read_text())
        self.assertEqual(len(job['models']), 38)
        self.assertEqual(set(job['models']), set(REG))

    def test_plain_slice_survives_missing_future_covariates(self):
        times = pd.date_range('2025-01-01', periods=121, freq='D')
        frame = pd.DataFrame({'item_id': 'a', 'timestamp': times,
                              'demand': [1.0] * 120 + [np.nan],
                              'is_holiday': [0.0] * 120 + [np.nan],
                              'promo_plan': [0.0] * 120 + [np.nan],
                              'inventory': [2.0] * 120 + [np.nan]})
        origin = times[119]
        p = Prepared(frame, None, pd.DataFrame({'item_id': ['a']}), pd.Series({'a': origin}))
        plain = slice_at(p, DS, origin, require_future_known=False)
        cov = slice_at(p, DS, origin, require_future_known=True)
        self.assertEqual(set(plain.context.item_id), {'a'})
        self.assertIsNone(plain.future_known)
        self.assertTrue(cov.context.empty)

    def test_training_uses_train_history_not_validation_to_meet_minimum(self):
        from engine.training import training_frame
        raw = json.loads((ROOT / 'configs/datasets/sample_daily_demand.json').read_text())
        raw['quality']['min_history_steps'] = 12
        raw['forecast']['horizon'] = 7
        raw['splits'] = {'train': {'start': '2023-01-01', 'end': '2023-01-10'},
                         'validation': {'start': '2023-01-11', 'end': '2023-01-24'},
                         'test': {'start': '2023-01-25', 'end': '2023-02-07'}}
        ds = DatasetSpec(raw)
        times = pd.date_range('2023-01-01', periods=38, freq='D')
        frame = pd.DataFrame({'item_id': 'a', 'timestamp': times, 'demand': 1.0,
                              'is_holiday': 0.0, 'promo_plan': 0.0, 'inventory': 3.0})
        prepared = Prepared(frame, None, pd.DataFrame({'item_id': ['a']}),
                            pd.Series({'a': times[-1]}))
        with self.assertRaises(SpecError):
            training_frame(prepared, ds, REG['ag_direct_tabular'])
        raw['splits']['validation']['start'] = '2023-01-12'
        gap_ds = DatasetSpec(raw)
        with self.assertRaisesRegex(SpecError, '연속이어야'):
            training_frame(prepared, gap_ds, REG['ag_direct_tabular'])

    def test_common_array_adapter_sends_only_selected_covariates(self):
        from engine.adapters.hf_array import ArrayFMAdapter, DECILES
        class Capture(ArrayFMAdapter):
            def forecast_array(self, targets, past, known):
                self.inputs = (targets, past, known)
                return np.ones((1, DS.horizon, 9)), None, DECILES
        times = pd.date_range('2025-01-01', periods=120, freq='D')
        context = pd.DataFrame({'item_id': 'a', 'timestamp': times, 'demand': 1.0,
                                'is_holiday': 0.0, 'promo_plan': 0.0, 'inventory': 3.0})
        future = pd.DataFrame({'item_id': 'a', 'timestamp': pd.date_range(times[-1] + DS.offset,
                                periods=DS.horizon, freq=DS.freq), 'is_holiday': 1.0, 'promo_plan': 2.0})
        for mid in ('hf_tirex2', 'hf_tirex2_cov'):
            a = Capture(REG[mid], DS, ROOT)
            out = a.predict(Slice(times[-1], context, future if a.known else None, {}), None)
            self.assertEqual(len(out), DS.horizon)
            self.assertEqual(set(out.columns), {'item_id', 'target_name', 'target_time', 'mean', 'p10', 'p50', 'p90'})
            self.assertEqual(a.inputs[1] is not None, mid.endswith('_cov'))
            self.assertEqual(a.inputs[2] is not None, mid.endswith('_cov'))

    def test_native_tensor_shapes(self):
        h = DS.horizon
        y = np.ones((1, 120), dtype=np.float32)
        past = np.ones((1, 120), dtype=np.float32)
        known = np.ones((2, 120 + h), dtype=np.float32)
        decile = np.ones((1, h, 9), dtype=np.float32)
        torch = types.ModuleType('torch')
        torch.from_numpy = lambda v: v
        torch.as_tensor = lambda v, device=None: np.asarray(v)
        torch.isfinite = np.isfinite
        torch.nan_to_num = np.nan_to_num
        torch.zeros = lambda shape, dtype=None, device=None: np.zeros(shape, dtype=dtype)
        torch.long = np.int64
        torch.no_grad = contextlib.nullcontext
        tirex = types.ModuleType('tirex2')
        tirex.TimeseriesType = lambda **kw: types.SimpleNamespace(**kw)
        with patch.dict(sys.modules, {'torch': torch, 'tirex2': tirex}):
            a = adapter('hf_tirex2_cov', TiRex2Adapter)
            def tirex_forecast(batch, **kw):
                self.assertEqual(batch[0].target.shape, y.shape)
                self.assertEqual(batch[0].future_covariates.shape, known.shape)
                return [np.ones((1, 9, h))]
            a.model = types.SimpleNamespace(forecast=tirex_forecast)
            self.assertEqual(a.forecast_array(y, past, known)[0].shape, decile.shape)

            a = adapter('hf_toto2_cov', Toto2Adapter)
            def toto_forecast(inputs, **kw):
                self.assertEqual(inputs['known_dynamic'].shape, (1, 2, 120 + h))
                return np.ones((9, 1, 1, h))
            a.model = types.SimpleNamespace(forecast=toto_forecast)
            self.assertEqual(a.forecast_array(y, None, known)[0].shape, decile.shape)

        a = adapter('hf_t0_gamma_cov', T0GammaAdapter)
        def t0_predict(ctx, **kw):
            self.assertEqual(ctx.shape, (1, 2, 120))
            self.assertEqual(kw['future_covariates'].shape, (1, 2, 120 + h))
            return types.SimpleNamespace(quantiles=np.ones((1, 2, h, 3)), median=np.ones((1, 2, h)))
        a.model = types.SimpleNamespace(predict=t0_predict)
        self.assertEqual(a.forecast_array(y, past, known)[0].shape, (1, h, 3))

        a = adapter('hf_timestral_209m_cov', TimestralAdapter)
        a.model = types.SimpleNamespace(forecast=lambda *args, **kw: types.SimpleNamespace(
            quantile=lambda q: np.ones((1, 1, h)), median=np.ones((1, 1, h)),
            quantile_levels=TimestralAdapter.native_quantiles))
        self.assertEqual(a.forecast_array(y, past, known)[0].shape, (1, h, 21))

        a = adapter('hf_timesfm3_cov', TimesFM3Adapter)
        a.model = types.SimpleNamespace(predict_batch=lambda **kw: iter([
            types.SimpleNamespace(quantiles=decile, forecast=np.ones((1, h)))]))
        self.assertEqual(a.forecast_array(y, past, known)[0].shape, decile.shape)

        moirai = types.ModuleType('uni2ts.model.moirai2')
        class FakeMoirai:
            def __init__(self, **kw):
                pass
            def to(self, device):
                return self
            def predict(self, data):
                return np.ones((1, 9, h))
        moirai.Moirai2Forecast = FakeMoirai
        with patch.dict(sys.modules, {'uni2ts': types.ModuleType('uni2ts'),
                                      'uni2ts.model': types.ModuleType('uni2ts.model'),
                                      'uni2ts.model.moirai2': moirai}):
            a = adapter('hf_moirai2', Moirai2Adapter)
            a.module = object()
            self.assertEqual(a.forecast_array(y, None, None)[0].shape, decile.shape)


if __name__ == '__main__':
    unittest.main()
