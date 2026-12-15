# 벤치마크 모델 목록

[모델 목록 JSON](../configs/examples/model_roster.sample.json)의 `enabled`는 실행 후보를 뜻하며 패키지 설치, 가중치 반입, 실모델 검증 완료를 뜻하지 않는다. 모든 FM은 Hugging Face에서 고정 커밋의 가중치를 가져와 **제로샷**으로 추론한다. AutoGluon은 ML 및 기준선에만 사용한다.

| 모델 ID 접두사 | 모델 | 공변량 버전 | 연결에서 사용하는 공변량 |
| --- | --- | --- | --- |
| `ag_seasonal_naive` | AutoGluon SeasonalNaive | 없음 | 없음 |
| `ag_direct_tabular` | AutoGluon DirectTabular | `_cov` | 미래 확정, 정적 |
| `ag_recursive_tabular` | AutoGluon RecursiveTabular | `_cov` | 미래 확정, 정적 |
| `ag_deepar` | AutoGluon DeepAR | `_cov` | 미래 확정, 정적 |
| `ag_tft` | AutoGluon TemporalFusionTransformer | `_cov` | 미래 확정, 과거 전용, 정적 |
| `ag_per_step_tabular` | AutoGluon PerStepTabular | `_cov` | 미래 확정, 정적 |
| `ag_patch_tst` | AutoGluon PatchTST | `_cov` | 미래 확정 |
| `ag_tide` | AutoGluon TiDE | `_cov` | 미래 확정, 정적 |
| `ag_wavenet` | AutoGluon WaveNet | `_cov` | 미래 확정, 정적 |
| `ag_dlinear`, `ag_simple_feed_forward` | AutoGluon DLinear, SimpleFeedForward | 없음 | 없음 |
| `ag_ets`, `ag_auto_arima`, `ag_auto_ets`, `ag_theta` | AutoGluon 통계 모델 | 없음 | 없음 |
| `hf_chronos2` | Chronos-2 | `_cov` | 미래 확정, 과거 전용 |
| `hf_chronos3_mini` | Chronos-3 mini | `_cov` | 미래 확정, 과거 전용 |
| `hf_tirex2` | TiRex-2 | `_cov` | 미래 확정, 과거 전용 |
| `hf_t0_gamma` | t0-gamma | `_cov` | 미래 확정, 과거 전용 |
| `hf_timestral_209m` | Timestral-209M | `_cov` | 미래 확정, 과거 전용 |
| `hf_timesfm3` | TimesFM-3 | `_cov` | 미래 확정, 과거 전용 |
| `hf_toto2` | Toto 2.0 22m | `_cov` | 미래 확정 |
| `hf_moirai2` | Moirai 2.0 R-small | 없음 | 없음 |

같은 접두사의 `xxx`는 선언된 공변량을 모두 끄고, `xxx_cov`는 위 표의 지원 공변량만 전달한다. 미래 확정 공변량이 비어 있는 시계열도 `xxx` 예측에는 남는다. `metrics.csv`는 모델별 모든 유효 예측을, `metrics_common.csv` 또는 Parquet는 성공한 모델 모두가 예측한 동일한 행만 평가한다. 예측 대상 수와 모델 목록은 `manifest.json`의 `common_sample`에 기록한다.

[전체 모델 목록 예시](../configs/examples/epf_de_all_models_backtest.sample.json)에 38개 설정을 모두 넣었다. 실제 실행은 AutoGluon과 Chronos-3의 패키지 의존성 충돌 때문에 [ML 작업](../configs/jobs/epf_de_train_all_ml.json)과 [FM 작업](../configs/jobs/epf_de_backtest_zero_shot_fm.json)을 별도 환경에서 실행해 병합한다. 절차는 [실행 방법](EXECUTION.md)을 따른다. AutoGluon 통계 모델은 학습형 신경망과 구분해 비교한다.

위 표의 `_cov`는 모델이 직접 처리하는 공변량만 사용한다. AutoGluon의 `covariate_regressor`를 쓰면 다른 모델에도 미래 확정·정적 공변량을 결합할 수 있지만, 이는 별도 회귀 단계를 추가하는 방식이므로 현재 비교 설정에는 포함하지 않았다. [AutoGluon 1.6 모델 목록과 공변량 지원표](https://auto.gluon.ai/1.6/tutorials/timeseries/forecasting-model-zoo.html)를 기준으로 등록했다.

추가 FM은 모두 `candidate` 상태다. Chronos-3 mini는 고정 커밋 가중치와 해시를 로컬에 반입해 실제 추론을 확인했다. 다른 FM은 패키지 버전을 실제 실행 환경에서 검증해 모델 JSON의 `python_packages`에 고정하고, [`tools/fetch_hf_model.py`](../tools/fetch_hf_model.py)로 가중치와 SHA-256을 채워야 한다. 반입 전이나 버전 미기재 상태에서는 실행을 차단한다. 실제 EPF 전체 모델의 추론 속도와 정확도는 아직 검증되지 않았다.

TimesFM-3 가중치는 [비상업적 사용 조건](https://huggingface.co/google/timesfm-3.0-pytorch), Moirai 2.0 가중치는 [CC BY-NC 4.0](https://huggingface.co/Salesforce/moirai-2.0-R-small), Timestral 가중치는 [Modified MIT](https://huggingface.co/mistralai/Timestral-209M)를 따른다. 사용 환경에 맞는 라이선스를 확인해야 한다.

연결 API 근거: [TiRex-2](https://github.com/NX-AI/tirex-2/blob/main/docs/how-to/forecasting.md), [t0-gamma](https://huggingface.co/theforecastingcompany/t0-gamma), [Timestral](https://github.com/mistralai/timestral), [TimesFM-3](https://github.com/google-research/timesfm), [Toto 2.0](https://github.com/DataDog/toto/blob/main/toto2/README.md), [Moirai 2.0](https://github.com/SalesforceAIResearch/uni2ts/blob/main/src/uni2ts/model/moirai2/forecast.py).
