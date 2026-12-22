"""Chronos 외 시계열 FM 6종의 제로샷 로컬 추론 연결."""
from __future__ import annotations

import numpy as np

from .hf_array import ArrayFMAdapter, DECILES, array


class TiRex2Adapter(ArrayFMAdapter):
    def load(self, trained_dir=None):
        from tirex2 import load_model
        self.model = load_model(str(self.local_dir()), device=self.spec["runtime"].get("device", "cpu"))

    def forecast_array(self, targets, past, known):
        import torch
        from tirex2 import TimeseriesType
        ts = TimeseriesType(target=torch.from_numpy(targets),
                            past_covariates=None if past is None else torch.from_numpy(past),
                            future_covariates=None if known is None else torch.from_numpy(known))
        result = self.model.forecast([ts], prediction_length=self.ds.horizon, output_type="numpy")[0]
        return np.transpose(result, (0, 2, 1)), None, DECILES


class T0GammaAdapter(ArrayFMAdapter):
    native_quantiles = None

    def load(self, trained_dir=None):
        from t0 import T0Forecaster
        self.model = T0Forecaster.from_pretrained(str(self.local_dir())).eval()
        device = self.spec["runtime"].get("device", "cpu")
        if hasattr(self.model, "to"):
            self.model = self.model.to(device)

    def forecast_array(self, targets, past, known):
        context = targets if past is None else np.concatenate([targets, past], axis=0)
        result = self.model.predict(context[None], horizon=self.ds.horizon,
                                    quantile_levels=self.ds.quantile_levels,
                                    future_covariates=None if known is None else known[None])
        q = array(result.quantiles)
        m = array(result.median)
        n = targets.shape[0]
        if q.ndim == 3:  # 단일 target 응답 (B,H,Q)
            q, m = q[:, None], m[:, None]
        return q[0, :n], m[0, :n], tuple(self.ds.quantile_levels)


class TimestralAdapter(ArrayFMAdapter):
    native_quantiles = (0.01, *(round(i * 0.05, 2) for i in range(1, 20)), 0.99)

    def load(self, trained_dir=None):
        from timestral import TimestralForecaster
        self.model = TimestralForecaster.from_pretrained(str(self.local_dir()),
                                                         device=self.spec["runtime"].get("device", "cpu"))

    def forecast_array(self, targets, past, known):
        result = self.model.forecast(targets[None], prediction_length=self.ds.horizon,
                                     past_covariates=None if past is None else past[None],
                                     known_covariates=None if known is None else known[None])
        levels = tuple(result.quantile_levels)
        quantiles = np.stack([array(result.quantile(q))[0] for q in levels], axis=-1)
        return quantiles, array(result.median)[0], levels


class TimesFM3Adapter(ArrayFMAdapter):
    def load(self, trained_dir=None):
        from timesfm3.torch import TimesFM3Forecaster
        self.model = TimesFM3Forecaster.from_pretrained(
            str(self.local_dir()), device=self.spec["runtime"].get("device", "cpu"),
            per_core_batch_size=1, local_files_only=True)

    def forecast_array(self, targets, past, known):
        result = next(iter(self.model.predict_batch(
            contexts=[targets], horizon=self.ds.horizon,
            past_only_covariates=None if past is None else [past],
            past_future_covariates=None if known is None else [known],
            return_quantiles=True, use_symmetric_averaging=False)))
        q, point = array(result.quantiles), array(result.forecast)
        if q.ndim == 2:
            q, point = q[None], point[None]
        return q, point, DECILES


class Toto2Adapter(ArrayFMAdapter):
    def load(self, trained_dir=None):
        from toto2 import Toto2Model
        self.model = Toto2Model.from_pretrained(str(self.local_dir())).to(
            self.spec["runtime"].get("device", "cpu")).eval()

    def forecast_array(self, targets, past, known):
        import torch
        if past is not None:
            raise ValueError("Toto 2.0 연결은 과거 전용 공변량을 지원하지 않음")
        device = self.spec["runtime"].get("device", "cpu")
        target = torch.as_tensor(targets[None], device=device)
        mask = torch.isfinite(target)
        ids = torch.zeros((1, targets.shape[0]), dtype=torch.long, device=device)
        inputs = {"target": torch.nan_to_num(target), "target_mask": mask, "series_ids": ids}
        if known is not None:
            dynamic = torch.as_tensor(known[None], device=device)
            inputs.update(known_dynamic=torch.nan_to_num(dynamic), known_dynamic_mask=torch.isfinite(dynamic),
                          known_dynamic_series_ids=torch.zeros((1, known.shape[0]), dtype=torch.long, device=device))
        with torch.no_grad():
            result = self.model.forecast(inputs,
                                         horizon=self.ds.horizon, decode_block_size=None,
                                         has_missing_values=not bool(mask.all()))
        q = array(result)[:, 0].transpose(1, 2, 0)
        return q, None, DECILES


class Moirai2Adapter(ArrayFMAdapter):
    def load(self, trained_dir=None):
        from uni2ts.model.moirai2 import Moirai2Module
        self.module = Moirai2Module.from_pretrained(str(self.local_dir()))
        self.model = None

    def forecast_array(self, targets, past, known):
        from uni2ts.model.moirai2 import Moirai2Forecast
        if targets.shape[0] != 1 or past is not None or known is not None:
            raise ValueError("Moirai 2.0 연결은 대상별 단변량 예측만 지원")
        model = Moirai2Forecast(module=self.module, prediction_length=self.ds.horizon,
                                context_length=min(targets.shape[1], self.spec["predict"].get("max_context_steps", 2048)),
                                target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
        model = model.to(self.spec["runtime"].get("device", "cpu"))
        result = array(model.predict([targets[0]]))  # (B,Q,H)
        return result.transpose(0, 2, 1), None, DECILES
