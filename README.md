# ts_benchmark

시계열 예측 모델 비교와 운영 예측 대시보드를 위한 프로젝트입니다. 첨부된 `ts_forecast_kit-1.zip`의 실행 코드를 출발점으로 가져왔고, [구현 계획](docs/IMPLEMENTATION_PLAN.md)에 다음 단계의 계약과 작업 순서를 정리했습니다.

## 현재 상태

- EPF 데이터셋 5종, 전처리, AutoGluon 학습형·통계 모델 및 Hugging Face 제로샷 FM 8종을 등록했습니다. 공변량을 직접 지원하는 모델은 `xxx`와 `xxx_cov`로 나누어 비교합니다. [모델 목록](docs/MODEL_ROSTER.md)을 참고하세요.
- 실제 AutoGluon DirectTabular 학습·재로드와 FM 15개 설정의 한 시점 제로샷 추론을 확인했습니다. EPF 전체 성능 검증은 아직 하지 않았습니다. [38개 모델 실행 준비](docs/FULL_38_SETUP.md)를 참고하세요.
- 대시보드는 아직 구현되지 않았습니다.
- 샘플과 EPF 데이터의 학습·검증·평가 기간, 전처리 점검 결과는 [데이터 분할·전처리 점검](docs/PREPROCESS_AUDIT.md)에 정리했습니다.

## 폴더

```text
configs/{datasets,models,jobs,examples}/  데이터·모델·작업 계약과 예시
engine/{adapters,preprocess}/         실행 엔진, 모델 연결 코드, 전처리 모듈
dashboard/                           조회 화면 예정 위치
data/                                원본 예시 데이터
processed/                           정제 Parquet와 전처리 기록 (실행 산출물)
model_store/{hf,trained}/            반입 가중치와 학습 모델 (실행 산출물)
runs/                                예측·지표·게시 포인터 (실행 산출물)
tools/                               예시 데이터와 HF 모델 반입 도구
tests/                               가짜 모델을 통한 엔진·FM 계약 검증
docs/                                구현 계획과 원본 설계 문서
```

## EPF 전기가격 벤치마크 데이터

5개 시장(NP, PJM, BE, FR, DE)의 데이터셋 JSON은 `configs/datasets/epf_*.json`에 있습니다. 로컬 데이터는 `data/epf/`에 받았으며 Git에는 원본과 변환본을 제외하고 [출처·검증 기록](data/epf/README.md)만 넣습니다. 다른 환경에서는 `pandas`, `numpy`, `pyarrow`를 설치한 뒤 `python tools/fetch_epf_data.py`로 고정 리비전의 파일을 다시 받을 수 있습니다.

이 설정의 test 기간은 원 논문의 마지막 104주이고, 그 직전 42주를 이 프로젝트의 validation으로 정했습니다. 현재 실행 엔진에는 경매 전 가격 공표 시각을 재현하는 기능이 없으므로 **이 JSON으로 얻은 백테스트 점수를 EPF 시장 예측 성능으로 해석하면 안 됩니다.** 데이터 구조 검증과 모델 입력 준비에 사용할 수 있습니다.

## 기존 키트의 연결 흐름 확인

Python 환경에 `pandas`, `numpy`가 준비되어 있다면 `python -m tests.test_kit`으로 배선 테스트를 실행할 수 있습니다. 이 테스트는 모의 모델을 사용합니다.

실제 패키지가 없거나, 인터넷이 없는 환경에서 가중치도 없으면 모델별 실패가 실행 기록에 남습니다. `python -m unittest tests.test_fm_variants tests.test_preprocess tests.test_model_autofetch`로 모델 계약을 확인할 수 있습니다. ML과 FM은 패키지 버전 충돌 때문에 별도 환경에서 실행한 뒤 결과를 병합합니다.

## 참고

- [상세 구현 계획](docs/IMPLEMENTATION_PLAN.md)
- [기존 프레임워크 명세](docs/reference/legacy_framework_spec.md) — 첨부 문서의 보관본이며 현재 구현 지침으로 자동 적용하지 않습니다.
- [Chronos-3 공식 저장소](https://github.com/amazon-science/chronos-forecasting)
- [Chronos-3 small 모델 카드](https://huggingface.co/amazon/chronos-3-small)

---

## 원본 키트 README (참고)

데이터셋마다 **데이터셋 JSON**을, 모델마다 **모델 관리 JSON**을 두고, 둘을 묶는 **작업 JSON**으로 실행합니다.
엔진 코드는 바꾸지 않고 JSON만 추가해 새 데이터와 새 모델을 붙이는 구조입니다.

```
configs/
  datasets/<dataset_id>.json   # 데이터 계약: 컬럼 역할, 주기, 예측 기간, TVT·Test 구간
  models/<model_id>.json       # 모델 계약: 호출 어댑터, 지원 기능, 학습·추론 인자, 반입 가중치 해시
  jobs/<job_id>.json           # 실행 단위: 어떤 데이터에 어떤 모델을 어떤 모드로
engine/
  specs.py      설정 검증 (역할 중복, 구간 겹침, 분위수, 모델 상태 등)
  data.py       적재·결측 처리·시점 분할 — 누수 방지 로직은 여기 한 곳에만 있음
  adapters/     모델별 호출 차이를 흡수 (autogluon_ts.py, hf_chronos2.py)
  registry.py   모델 JSON 로드, 어댑터 허용 경로 제한, 가중치 해시·패키지 버전 확인
  evaluate.py   품질 게이트, MAE·Pinball loss·구간 포함률, 기준 모델 대비 비율
  run_job.py    backtest / train / predict 실행
tools/
  fetch_hf_model.py   [인터넷 가능한 승인 환경 전용] 커밋 고정 다운로드 + sha256 목록 생성
  fetch_missing_models.py   실행 시 누락된 고정 리비전 파일만 자동 다운로드·검증
  make_sample_data.py 예시 데이터 생성
tests/
  test_kit.py   가짜 모델 모듈로 배선 확인 (python -m tests.test_kit)
```

## 1. 데이터셋 JSON

| 항목 | 설명 |
|---|---|
| `source` | `type=file`, `format=csv/parquet`, `path`. DB 연계는 읽기 권한 승인 후 추가 |
| `schema.timestamp_column` / `timestamp_format` / `timezone` | 시각 컬럼과 해석 기준. 시간대가 붙은 값은 `timezone`으로 바꾼 뒤 벽시계 시각으로 통일 |
| `schema.frequency` | pandas 주기 문자열 (`D`, `h`, `15min`, `W`, `MS` …) |
| `schema.series_id_columns` | 시계열을 구분하는 컬럼들. 비우면 단일 시계열 |
| `schema.targets[]` | 예측 대상. `non_negative=true`면 음수 예측을 0으로 보정하고 기록 |
| `covariates.known_future[]` | 예측 발행 시점에 **미래 값까지 확정된** 변수 (캘린더, 발행된 예보, 확정 계획). `availability`에 근거 기재 |
| `covariates.past_only[]` | 과거 값만 아는 변수 (재고, 실측 센서값 등) |
| `covariates.static[]` | 시계열별 고정 속성 (지역, 품목군) |
| `quality` | 중복·누락 시각·target 결측·공변량 결측 처리 정책, 최소 이력 길이 |
| `forecast` | `horizon`(스텝 수), `quantile_levels`, `seasonal_period` |
| `splits` | `train`, `validation`, `test` 구간. **양끝 포함**, 일 단위 미만 데이터는 시각까지 명시 |
| `backtest` | `origin_step`(Test 예측 시점 간격, 스텝), `max_context_steps` |

### TVT와 Test 구간 해석

```
|──── train ────|── validation ──|──────────── test ────────────|
                                 ↑ o1 ↑ o2 ↑ o3 …  (origin_step 간격의 예측 시점)
ML  : train으로 학습, validation으로 검증 → (refit_full이면 train+validation 재학습) → 고정
FM  : 학습 없음. train/validation은 쓰지 않고 각 예측 시점까지의 이력만 컨텍스트로 사용
공통: 모든 모델이 같은 예측 시점 o에서, o까지의 데이터만 보고 (o, o+horizon]을 예측
```

- 첫 예측 시점은 `test.start` 직전 스텝, 마지막은 예측 대상이 `test.end`를 넘지 않는 시점입니다.
- AutoGluon에는 validation 구간을 `num_val_windows × horizon` 검증 창으로 바꿔 넘깁니다.
  구간 길이가 horizon의 배수가 아니면 앞쪽 남는 스텝은 학습에만 쓰이고, manifest의 `fit.note`에 기록됩니다.
- Test 구간 안에서 재학습하지 않습니다. 운영 재학습 주기는 별도 `train` 작업으로 관리합니다.
- 검증 규칙: 구간 겹침 금지, validation·test 길이 ≥ horizon, 컬럼 역할 중복 금지.

## 2. 모델 관리 JSON

| 항목 | 설명 |
|---|---|
| `model_id`, `version`, `status` | `candidate` → 비교 실험, `approved` → 운영 작업 허용, `retired` → 사용 중지 |
| `backend`, `adapter` | `engine.adapters.<모듈>:<클래스>`. 이 경로 밖의 코드는 로드하지 않음 |
| `requires_training` | ML은 true, 제로샷 파운데이션 모델은 false |
| `capabilities` | 공변량·static·다변량 지원 여부, 최대 컨텍스트·예측 길이. 지원하지 않는 입력은 해당 모델에서 빼고 기록 |
| `runtime` | 장치, 시드, 시간 제한, **검증한 패키지 버전(`==x.y.z`)**. 설치 버전이 다르면 실행 거부 |
| `train` | AutoGluon `fit()` 인자 (모델을 명시해 프리셋의 자동 다운로드를 피함) |
| `predict` | 추론 인자. Chronos-2는 `multivariate`, `max_context_steps`, `extra_kwargs` |
| `artifact` | HF 모델만: `repo_id`, 40자리 `revision`, `local_dir`, 파일별 `sha256`. 해시가 다르면 로드하지 않음 |

새 모델 추가 절차: ① `engine/adapters/`에 어댑터 클래스 추가(표준 출력 형식만 지키면 됨) ② 모델 JSON 등록(`candidate`)
③ 백테스트로 기준 모델과 비교 ④ 합의 기준 통과 시 `approved`로 변경.

## 3. 표준 예측 출력

`run_id, dataset_id, model_id, model_version, forecast_origin, item_id, <series_id 컬럼>, target_name,
target_time, horizon_step, mean, p10, p50, p90` (백테스트는 `actual` 추가)

## 4. 실행

```bash
python tools/make_sample_data.py
python -m engine.run_job --job configs/jobs/sample_daily_demand_backtest.json   # 모델 비교
python -m engine.run_job --job configs/jobs/<train 작업>.json                    # 운영 모델 학습·저장
python -m engine.run_job --job configs/jobs/sample_daily_demand_predict.json     # 최신 시점 예측
```

- `backtest` 결과: `runs/<job>/<run_id>/forecasts.csv, metrics.csv, metrics_by_step.csv, manifest.json`
- `predict`는 입력·설정·모델이 같으면 다시 게시하지 않고(`--force`로 강제), 주 모델 실패 시 `fallback_models`로 게시합니다.
  모두 실패하면 `LATEST.json`을 바꾸지 않아 화면은 마지막 성공 결과를 '갱신 지연'으로 표시할 수 있습니다.
- 예시 predict 작업은 `allowed_status=["approved"]`입니다. `ag_direct_tabular`를 백테스트 후 `approved`로 바꾸고,
  `trained_models`에 train 작업 결과 경로를 넣어야 실행됩니다.

## 5. Hugging Face 모델 다운로드·반입 (Docker 없이)

일반 실행에서는 모델 JSON에 기록된 고정 커밋의 파일이 없을 때만 자동으로 내려받습니다. 다운로드한 파일의 SHA-256을 확인하고 실제 추론은 오프라인으로 수행합니다. 기존 파일의 해시가 다르면 자동 교체하지 않습니다. 네트워크가 없는 환경에서는 `--no-auto-fetch`를 지정하고 아래 수동 반입 절차를 사용할 수 있습니다.

1. 인터넷 가능한 승인 환경: `python tools/fetch_hf_model.py --repo amazon/chronos-2 --revision main --out transfer/models --model-spec configs/models/hf_chronos2.json`
   → 커밋 해시 고정, 필요한 파일만 다운로드, sha256 기록, 모델 JSON의 `artifact` 갱신
2. 보안 검토 후 `transfer/models/model_store/...`를 운영 서버의 같은 상대 경로로 반입
3. 운영 서버: `--no-auto-fetch`로 실행해 반입 파일의 해시를 재검증한 뒤 로컬 경로에서만 로드

Python 패키지는 운영 서버와 같은 OS·CPU·Python 버전으로 wheel을 받아 반입하고, 인터넷 없는 서버에서 새 가상환경에 설치합니다.

## 6. 확인 범위와 주의

- `tests/test_kit.py`는 **가짜 AutoGluon·Chronos 모듈**로 설정 검증, 시점 분할, 누수 방지, 출력 형식, 해시 검증,
  멱등 재실행, 대체 모델 게시만 확인합니다. 실제 모델 호출과 성능은 대상 서버에 실 패키지와 가중치를 설치한 뒤 확인해야 합니다.
- 개발 환경은 pandas 3.1에서 확인했습니다. 운영 버전은 AutoGluon이 지원하는 pandas 버전으로 고정하세요.
- 일광절약시간이 있는 시간대의 시간 단위 데이터는 벽시계 시각에 중복·누락이 생기므로 `timezone`을 UTC로 두는 것을 권장합니다.
- Chronos-3와 추가 제로샷 모델은 전용 어댑터와 모델 JSON으로 등록했습니다. 텍스트로 예측을 조정하는 기능은 외부 LLM 호출이 필요해 이 구성에서는 제외합니다.

## 전처리

데이터셋 JSON에 `preprocess` 블록을 넣으면 작업 실행 전 정제 Parquet과 품질 기록을 생성합니다. EPF 5개 JSON에는 원본 시간 주기를 확인하는 설정을 추가했습니다. 독립 실행은 `python -m tools.preprocess_dataset --dataset configs/datasets/epf_de.json`입니다. 설정·지원 범위·누수 방지 규칙은 [전처리 계약](engine/preprocess/README.md)을 참고하세요.

## 모델 학습·제로샷 추론

[모델 목록](docs/MODEL_ROSTER.md)에 AutoGluon 학습형 모델과 Hugging Face 제로샷 FM의 선택 목록, JSON 샘플, 설치·가중치 반입 절차를 정리했습니다. FM은 AutoGluon을 거치지 않고 로컬 HF 가중치를 검증해 호출합니다.
