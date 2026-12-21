# 학습과 제로샷 추론 실행

## 실행 계약

1. `dataset JSON`의 `splits.train`과 `splits.validation`만 AutoGluon 학습에 사용한다. 내부 검증 창을 정확히 해당 기간에 놓기 위해 두 기간은 연속이어야 한다. 검증 창은 validation 끝에서 `horizon` 길이로 잡으며 `model JSON`의 `max_val_windows`로 상한을 둔다. 학습 기록에는 사용한 기간, 창 개수, 제외된 시계열과 데이터·모델 해시를 저장한다. AutoGluon의 내부 검증 창과 `refit_full` 호출은 [공식 `fit` API](https://auto.gluon.ai/1.6/api/autogluon.timeseries.TimeSeriesPredictor.fit.html)를 따른다.
2. `train` 작업은 FM의 `fit`이나 가중치 로드를 호출하지 않는다. FM 파일이 없으면 실행 준비 단계에서 모델 JSON의 고정 커밋으로 누락 파일만 내려받고 SHA-256을 검증한다. 실제 추론은 로컬 가중치를 오프라인으로 읽고, test 구간의 `backtest.origin_step` 간격으로 생성한 **모든 예측 시점**에 제로샷 추론한다. `--no-auto-fetch`는 네트워크 다운로드를 끈다.
3. ML 백테스트도 같은 test 예측 시점을 사용한다. `--trained-models-file`을 주면 앞서 저장한 ML을 검증 후 재로드한다. `require_trained_models=true`이면 학습 산출물이 빠진 모델을 재학습하지 않고 실패 처리한다. 백테스트 재사용 시 원본·전처리 데이터 해시도 학습 기록과 같아야 한다.
4. 각 예측 시점의 입력은 그 시점까지의 target·과거 공변량 및 그때 확보 가능한 미래 확정 공변량으로 제한한다. `xxx`는 공변량을 제외하고 `xxx_cov`만 지원 공변량을 전달한다. `p10`, `p50`, `p90` 등 분위수는 `dataset JSON`의 `forecast.quantile_levels`로 요청하고, 누락되거나 순서가 뒤집힌 예측은 품질 게이트에서 차단한다.

AutoGluon은 일부 점 예측 모델의 분위수를 잔차 기반 가정 등으로 생성한다. 출력 컬럼이 같더라도 모델의 분위수 산출 방식이 같다는 뜻은 아니다. `metrics`의 Pinball loss와 구간 포함률로 함께 비교한다.

`engine/training.py`가 학습 입력과 저장 기록을 담당하고, `engine/inference.py`가 공통 분할·추론·품질 게이트를 담당한다. `engine/run_job.py`가 작업 모드별로 이를 조율하며 `engine/adapters/`가 실제 패키지 API를 호출한다.

## 실행 예시

저장소 루트에서 패키지를 설치한 Python 환경으로 실행한다. **AutoGluon 1.6.1은 `chronos-forecasting>=2.3.1,<2.4`에 의존하지만 Chronos-3는 `chronos-forecasting==3.0.0`을 요구한다.** 따라서 ML과 FM은 다른 Python 환경에서 실행하고 `engine.merge_runs`로 합친다. 현재 로컬에는 `.venv-ml`(AutoGluon 1.6.1)과 `.venv-fm`(Chronos 3.0.0)을 설치했다. [AutoGluon 의존성](https://pypi.org/project/autogluon.timeseries/1.6.1/)과 [Chronos-3 사용법](https://huggingface.co/amazon/chronos-3-small)을 참고한다.

다른 환경에서 설치하려면 Python 3.13과 `uv`를 준비한 뒤 다음처럼 나눈다.

```bash
uv venv .venv-ml --python 3.13
uv pip install --python .venv-ml/bin/python -r requirements/ml.txt
uv venv .venv-fm --python 3.13
uv pip install --python .venv-fm/bin/python -r requirements/fm-chronos3.txt
```

FM 8종의 고정 커밋 가중치와 SHA-256을 로컬에 반입했다. Moirai-2와 TiRex-2는 의존성·런타임 충돌로 별도 환경을 사용한다. 전체 환경과 실행 방법은 [38개 모델 실행 준비](FULL_38_SETUP.md)를 따른다.

새 체크아웃에는 가중치 파일이 포함되지 않는다. 모델 JSON에 등록된 리비전과 해시가 있으면 `engine.run_job` 또는 `tools.run_all_models --run`의 첫 실행이 누락 파일을 자동으로 받는다. 새로운 리비전을 반입하여 모델 JSON의 해시도 갱신하려면 다음 수동 명령을 사용한다.

```bash
.venv-fm/bin/python tools/fetch_hf_model.py --repo amazon/chronos-3-small --revision 970fce788f2d59b637d65c748afc6e6ee580a14c --out . --model-spec configs/models/hf_chronos3_small.json
```

```bash
.venv-ml/bin/python -m engine.run_job --job configs/jobs/epf_de_train_start_ml.json
# 위 결과 경로의 trained_models.json을 다음 명령에 넘긴다.
.venv-ml/bin/python -m engine.run_job --job configs/jobs/epf_de_backtest_start_ml.json --trained-models-file runs/epf_de_train_start_ml/<train_run_id>/trained_models.json
.venv-fm/bin/python -m engine.run_job --job configs/jobs/epf_de_backtest_chronos3.json
python -m engine.merge_runs --dataset configs/datasets/epf_de.json --runs runs/epf_de_backtest_start_ml/<ml_run_id> runs/epf_de_backtest_chronos3/<fm_run_id> --out runs/epf_de_combined --baseline-model ag_seasonal_naive
```

전체 후보는 `python -m tools.run_all_models --run --dataset configs/datasets/epf_de.json`으로 환경을 나눠 실행한다. EPF DE test에는 728개 예측 시점이 있다. 백테스트 결과는 `runs/<job_id>/<run_id>/`의 `forecasts.parquet`, `metrics.parquet`, `metrics_common.parquet`, `manifest.json`에 저장된다. ML 학습 산출물은 `model_store/trained/<dataset_id>/<model_id>/<run_id>/`에 저장된다. 병합기는 데이터셋·원본 해시와 예측 시점이 같은 실행만 합친다.

## 검증 범위

합성 데이터의 모의 모델 테스트는 학습 구간 제한, ML 저장·재로드, FM의 전체 test 시점 추론, 환경별 결과 병합, 분위수 출력 계약을 확인한다. 실제 AutoGluon 1.6.1 DirectTabular `_cov`로 작은 합성 데이터에서 train·validation 학습 후 저장 모델을 재로드해 test의 4개 예측 시점을 실행했다. FM 설정 15개도 로컬 가중치로 샘플 데이터의 첫 시점에서 추론해 `p10`, `p50`, `p90`을 확인했다. EPF 전체 학습·백테스트는 아직 실행하지 않았다. EPF 배포 파일에는 예보 발행 시각이 없어, 전기가격 공변량을 사용하는 EPF 점수는 경매 전 실제 정보만 사용한 성능으로 해석할 수 없다.
