# 모델 목록과 실행 기준

[샘플 JSON](../configs/examples/model_roster.sample.json)의 `enabled`는 비교 실험의 시작 목록입니다. 설치·가중치 반입·실제 성능 검증 완료 여부와는 구별합니다.

| 분류 | 시작 모델 | 사용 방식 |
| --- | --- | --- |
| 기준선 | AutoGluon SeasonalNaive | 학습 데이터로 적합하고 비교 기준으로 사용 |
| ML | AutoGluon DirectTabular, RecursiveTabular | 대상 데이터로 학습 후 예측 |
| 추가 ML 후보 | AutoGluon DeepAR, TemporalFusionTransformer | 비용과 단일 시계열 성능 확인 후 실험에 추가 |
| FM | Hugging Face `amazon/chronos-3-mini` | 로컬에 반입한 고정 가중치로 제로샷 추론 |
| FM 비교 후보 | Hugging Face `amazon/chronos-2` | 별도 로컬 가중치로 제로샷 추론 |

AutoGluon 1.6의 학습형 추가 선택지는 `PerStepTabular`, `PatchTST`, `TiDE`, `DLinear`, `WaveNet`, `ETS`, `AutoARIMA` 등입니다. 모델별 외생변수 지원이 다릅니다. 특히 DirectTabular·RecursiveTabular·DeepAR는 정적·미래 확정 공변량을 지원하지만 과거 전용 공변량은 직접 지원하지 않습니다. `TemporalFusionTransformer`는 세 종류를 모두 지원합니다. EPF의 하루 전 발행 예보는 JSON상 미래 확정 공변량이지만 개별 발행 시각이 없어 실험 결과를 해석할 때 주의해야 합니다.

Hugging Face 제로샷 후보로 Chronos-3의 `tiny`, `mini`, `small`, `base`, `large`와 Chronos-2를 사용할 수 있습니다. 크기별 가중치와 모델 JSON을 따로 등록합니다. Chronos-3는 컨텍스트 최대 32,768스텝과 분위수 예측을 지원합니다. CPU 시작 후보는 mini입니다. 현재 환경에는 AutoGluon, Chronos, Torch와 FM 가중치가 설치돼 있지 않아 실모델 성능은 아직 측정하지 않았습니다. 코드 계약 테스트에는 모의 구현을 사용합니다.

근거: [AutoGluon 1.6 모델 목록](https://auto.gluon.ai/1.6/tutorials/timeseries/forecasting-model-zoo.html), [Chronos 공식 저장소](https://github.com/amazon-science/chronos-forecasting), [Chronos-3 mini 모델 카드](https://huggingface.co/amazon/chronos-3-mini).

## 실행 예시

- 비교 작업: `configs/examples/epf_de_backtest_models.sample.json`
- ML 학습: `configs/examples/epf_de_train_ml.sample.json`
- FM 제로샷 최신 예측: `configs/examples/epf_de_predict_fm.sample.json`

실제 실행 전 해당 환경에 `autogluon.timeseries==1.6.1`, `chronos-forecasting==3.0.0`과 각 의존 패키지를 설치합니다. AutoGluon 학습 모델은 `configs/models/ag_*.json`의 `train.hyperparameters`에서 한 종류씩 지정하며 파운데이션 모델을 AutoGluon 목록에 넣으면 설정 검증에서 차단합니다. 검증 창은 모델별 `train.max_val_windows`로 제한하고, 사용하지 않은 검증 구간 앞부분은 실행 기록에 남깁니다.

Chronos-3 mini는 Hugging Face [고정 커밋](https://huggingface.co/amazon/chronos-3-mini/commit/5cb6b99d5bc3d8c2817dd54045e683835aba4746)의 가중치를 반입한 뒤 실행합니다. 인터넷 연결 환경에서 `huggingface_hub`를 설치하고 아래 명령을 실행하면 파일 해시가 모델 JSON에 기록됩니다.

```bash
python tools/fetch_hf_model.py --repo amazon/chronos-3-mini --revision 5cb6b99d5bc3d8c2817dd54045e683835aba4746 --out . --model-spec configs/models/hf_chronos3_mini.json
```

운영 추론은 로컬 디렉터리와 파일 해시를 확인한 후 `Chronos3Pipeline.predict_df`를 호출합니다. FM에는 `fit`을 호출하지 않습니다. 설치 전이거나 가중치 해시가 비어 있으면 실행이 실패하도록 했습니다. 본 저장소에는 가중치 파일을 넣지 않습니다.
