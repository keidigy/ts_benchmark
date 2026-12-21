# ts_benchmark 상세 모듈 구현 계획

작성 기준: 2026-12-15. 제공된 ZIP과 [원본 설계 문서](reference/legacy_framework_spec.md)를 검토해 작성했다. 문서 안의 제안과 지시는 참고 자료이며 현재 코드의 구현 사실로 간주하지 않는다. 기존 키트는 AutoGluon·Chronos-2를 가짜 모델로 연결 검증했을 뿐이다. 새 기준 파운데이션 모델은 **Chronos-3**이고, AutoGluon과 추가 범용 모델을 같은 평가 계약으로 수용한다.

## 1. 목표와 실행 계약

```mermaid
flowchart LR
  R[원본 CSV·Parquet·DB 스냅샷] --> P[전처리·시점별 가용성 확인]
  P --> S[정제 Parquet + prep_manifest]
  S --> D[공통 Slice 생성]
  D --> A[모델 어댑터: Chronos-3·AutoGluon·기타]
  A --> E[예측 품질 게이트·평가]
  E --> O[runs: forecasts·metrics·manifest]
  O --> B[읽기 전용 대시보드]
  O --> L[LATEST 포인터]
  L --> B
```

설정은 `dataset`, `model`, `job` JSON으로 나눈다. 새 데이터는 데이터셋·작업 JSON만 추가한다. 이미 지원하는 모델 종류의 새 버전은 모델 JSON으로 등록한다. **새 백엔드나 모델 API는 어댑터 코드와 계약 테스트가 필요하다.** 실행 엔진이 예측 시점과 공통 입력을 결정하고, 어댑터는 모델별 호출만 담당한다.

모든 모델은 `item_id, target_name, target_time, mean, p{quantile}`을 반환한다. 엔진이 `run_id, dataset_id, model_id, model_version, forecast_origin, horizon_step` 및 원본 ID를 붙인다. `backtest`에는 `actual`을 결합한다. 키는 `(run_id, model_id, forecast_origin, item_id, target_name, target_time)`이며 중복을 금지한다. 분위수 목록은 데이터셋 설정에서 오고 모델이 지원하지 않는 분위수는 사전 검증 단계에서 실패시킨다. 비음수 목표의 보정 횟수는 기록한다.

## 2. 단계별 구현 순서와 완료 기준

| 순서 | 작업 | 주요 파일 | 완료 기준 |
|---|---|---|---|
| 0 | 기존 키트 기준선 고정 | `tests/`, `docs/` | 가짜 모델 테스트 결과와 알려진 한계를 기록. 실제 모델 성능으로 표현하지 않음 |
| 1 | 설정 계약과 실행 ID 정리 | `engine/specs.py`, `configs/` | JSON Schema 또는 동등한 엄격 검증, 5분 예시, 경로 안전성, 설정·데이터 해시 검증 |
| 2 (구현) | 독립 전처리 | `engine/preprocess/`, `engine/data.py` | 동일 입력의 캐시 재사용, 시점별 누수 방지, 품질 기록, 5분→15분 집계 테스트 |
| 3 | 범용 모델 연결 | `engine/adapters/`, `engine/registry.py` | Chronos-3 실제 추론, AutoGluon 및 기준 모델 동일 시점 비교, 추가 모델 등록 계약 |
| 4 | 평가·게시 | `engine/evaluate.py`, `engine/run_job.py` | 공통 표본의 지표, 모델 실패 격리, 원자적 결과 저장과 멱등 게시 |
| 5 | 대시보드 | `dashboard/` | 최신 예측·백테스트 비교·데이터 품질·실행 상태 조회, 지연 및 실패 표시 |
| 6 | 운영 검증 | `tools/`, `tests/` | 오프라인 반입, 패키지 고정, 실제 서버의 메모리·속도·정확도 확인 |

### 단계 0: 현재 코드에서 먼저 고칠 점

- `engine/data.py`의 전체 기간 `interpolate()`는 백테스트 원점 뒤의 실측값으로 원점 앞 결측을 채울 수 있다. 전처리 결과에 원점별로 달라지는 값이 있으면 `slice_at` 전에 전체 기간에 적용하지 않는다. 학습 구간의 결측 처리와 백테스트 원점의 결측 처리를 별도 상태로 계산한다. 선형 보간은 양쪽 값이 **그 원점에 이미 관측된 경우에만** 허용한다.
- 현재 `known_future`는 컬럼 역할과 값의 존재만 확인한다. 예보의 발행 시점(`issued_at`) 또는 계획의 확정 시점이 없으면 과거 백테스트에서 그 값을 미래 확정값으로 간주할 근거가 없다. 데이터셋 계약에 가용성 출처를 추가하고, 원점마다 `issued_at <= origin`인 가장 최신 버전만 조인한다.
- 패키지 고정값이 `<검증한 버전>`이면 실행 단계에서 오류로 차단한다. 실행에는 완성된 `==x.y.z` 고정값이 필요하다. 모델 파일의 해시와 승인 상태도 실행 전에 확인한다.
- `item_id`를 `|`로 이어 만드는 방식은 원본 값에 `|`가 있으면 충돌한다. 안정적인 튜플 인코딩과 `id_map` 유일성 검사를 도입한다.

## 3. 설정 모듈: `engine/specs.py`

**입력:** dataset / model / job JSON. **출력:** 검증된 불변 설정 객체, 오류 목록, 정규화된 설정 해시.

1. dataset: `source`, `schema`, `quality`, `preprocess`, `forecast`, `splits`, `backtest`를 검증한다. `schema.frequency`는 전처리 **후** 주기, `preprocess.raw_frequency`는 원본 주기다. `preprocess.resample.to`와 `schema.frequency`가 같아야 한다. 원본 간격이 출력 간격을 나눌 수 있어야 한다.
2. 컬럼 역할은 timestamp, series ID, target, known future, past only, static 간 중복 금지. `known_future`에는 `availability`와 유형(`calendar`, `issued_forecast`, `committed_plan`)을 요구하고, 예보형에는 버전 시각 컬럼을 요구한다.
3. `train`, `validation`, `test`는 양끝 포함, 단위 미만 데이터는 시각 필수. 겹침·짧은 검증/테스트·잘못된 분위수·예측 길이 초과를 실행 전에 거부한다. 일광절약시간 지역은 UTC 내부 시각과 원래 시간대를 함께 유지한다.
4. model: 상태, 어댑터 허용 목록, 정확한 패키지 버전, 가중치 커밋·파일 해시, 실제 지원 기능을 검증한다. `max_horizon`은 확인된 값만 기록하고 미확인 값은 `null`로 두어 실행 어댑터의 검증 대상으로 남긴다.
5. job: mode별 필수 항목, 기준 모델 포함 여부, 중복 모델 ID, 경로가 프로젝트 밖으로 벗어나는지, predict에서 학습 모델 경로와 승인 상태를 검증한다.
6. 설정 버전 변경 시 명시적인 마이그레이션 함수를 둔다. 알 수 없는 핵심 필드는 조용히 무시하지 않는다.

**검증:** 잘못된 주기·컬럼 역할·기간·경로, 5분 구간 날짜만 입력, 예보 발행 시점 누락을 각각 거부한다.

## 4. 전처리: `engine/preprocess/`

| 모듈 | 책임 | 산출물 |
|---|---|---|
| `source.py` | CSV·Parquet 로드, 추후 읽기 전용 DB 스냅샷. 원본 파일 해시·행 수 기록 | 원본 표와 source fingerprint |
| `time.py` | timezone 파싱, 구간 시작/끝 라벨, 격자 맞춤, DST 중복·누락 정책 | 정규화된 UTC timestamp와 표시용 현지 시각 |
| `dedupe.py` | ID·시각 기준 중복 처리. `last`는 안정적인 원본 순서 또는 수신 시각으로 결정 | 중복·충돌 건수 |
| `resample.py` | 컬럼별 `mean/sum/last`와 유효 비율 적용 | 출력 주기별 표 |
| `gaps.py` | 결측 구간 길이 탐지, 원점 이전만 이용한 보간·ffill, 긴 공백 보존 | 채움·미해결·제외 건수 |
| `outliers.py` | train 구간으로 임계값 적합, 원점별 과거 이력으로 rolling 통계 계산 | 이상치 표식·처리 건수·적합 파라미터 |
| `covariates.py` | 이종 주기 공변량 조인, 발행 시점별 최신 예보 선택 | 원점별 가용성 표 |
| `pipeline.py` | 단계 순서, 캐시 해시, 원자적 Parquet·manifest 기록 | `processed/<dataset_id>/<hash>/data.parquet`, `prep_manifest.json` |

`prep_manifest.json`에는 `dataset_id`, 원본/설정/코드 해시, 출력 주기, 시작·끝 시각, 시계열 수, 결측·중복·이상치 처리 건수, 버린 구간과 이유, 각 단계의 파라미터를 저장한다. 캐시 키는 원본 내용·전처리 설정·전처리 코드 버전으로 만든다. 임시 디렉터리에 작성 후 검증이 끝나면 이동한다. 민감한 원본 경로·값은 기록하지 않는다.

**시점별 규칙:** 집계 버킷은 버킷 종료 시점에만 이용 가능하다. 예를 들어 `00:00–00:15` 평균은 `00:15` 이전 원점에서 사용할 수 없다. 실측 센서와 기상 **실측**은 `past_only`; 발행된 기상 **예보**는 발행 버전과 유효 시각을 가진 별도 `known_future`다. 전체 기간에서 미래 관측값을 이용하는 보간은 금지한다. 이상치의 전역 기준은 train으로 적합하고, 원점에서 계산하는 통계는 원점 이전으로 제한한다.

**5분 예시:** `raw_frequency=5min`, `timestamp.label=end`, `resample.to=15min`, `schema.frequency=15min`, `horizon=96`은 1일이다. 원본 5분 그대로 1일 예측 시 `horizon=288`. 순간 전력 `kW`는 평균, 구간 에너지 `kWh`는 합계를 사용한다. 사용자가 지정하지 않은 컬럼의 집계 방식은 추측하지 않고 설정 오류로 처리한다.

**검증:** 경계 버킷, 50분 누락, DST 전환, 5분↔15분 집계, `min_valid_ratio`, 긴 공백, 원점 뒤 값 변경에도 과거 원점의 입력·예측이 바뀌지 않는 성질을 테스트한다.

## 5. 데이터 분할: `engine/data.py`

전처리 완료본을 읽어 `Prepared`를 만들고 `test_origins`와 `slice_at`에서 모든 모델에 같은 원점을 준다. `Slice`는 `(origin, context, future_known, static, skipped, availability_proof)`로 확장한다. 각 시계열은 최소 이력, 원점의 실측, 미래 공변량 가용성 조건을 통과해야 한다. 원점별 사용 가능 시계열 집합을 먼저 확정해 모델 사이의 지표 분모를 맞춘다. 모델별 미지원 외생변수는 어댑터 입력에서 제외하고 manifest에 기록한다. 학습 모델은 train으로 적합하고 validation으로 선택하며, refit 후 test에서 고정한다.

**검증:** context 최대 시각 `<= origin`, 모든 future known 행의 발행 시각 `<= origin`, target 및 past only가 future 입력에 없음, 모든 모델의 평가 키 집합 동일.

## 6. 모델 레지스트리와 어댑터

`engine/adapters/base.py`의 공통 인터페이스를 `load`, `fit`, `predict`, `capabilities`로 정리한다. 어댑터 로드는 문자열 prefix만 검사하지 않고 등록된 클래스의 allowlist로 제한한다. 모델별 옵션은 JSON Schema로 허용 키를 검사한다. 새 모델이 공변량을 지원하지 않으면 명시적으로 제외하고 `unused_inputs`에 남긴다. 지원한다고 선언한 입력을 조용히 버리면 실패 처리한다.

### Chronos-3: `engine/adapters/hf_chronos3.py`

- 첫 대상은 CPU에서 시험 가능한 [`amazon/chronos-3-mini`](https://huggingface.co/amazon/chronos-3-mini). 5가지 크기는 모델 JSON을 각각 분리해 같은 어댑터에 연결한다. 실제 서버의 CPU/GPU와 예측 지연을 측정한 뒤 운영 크기를 고른다.
- 공식 API는 `Chronos3Pipeline.from_pretrained(local_dir, device_map=...)`와 `predict_df(context_df, future_df=..., prediction_length=..., quantile_levels=..., id_column=..., timestamp_column=..., target=...)`다. 운영 로드는 로컬 디렉터리로만 하고, 사전 반입한 커밋·해시·패키지 버전을 확인한다. 텍스트 조정 기능은 별도 LLM이 필요하므로 이 단계에서는 사용하지 않는다.
- 대상 컬럼별/다변량 호출, 공변량 역할, 출력 컬럼과 분위수 매핑, NaN 및 최대 컨텍스트, 배치 크기·메모리 사용을 실제 패키지에서 확인한다. 공식 자료에서 컨텍스트 상한 32,768 스텝은 확인했지만 `max_horizon`은 모델·설정별 검증 후 기입한다. 현재 템플릿은 미검증 파일·버전 placeholder이므로 실행 레지스트리에 두지 않는다.
- 반입 도구는 모델 repo, 정확한 40자리 revision, 실제 스냅샷 파일 목록의 sha256을 기록한다. 템플릿의 두 파일명만으로 전체 가중치 목록을 확정하지 않는다.

### AutoGluon 및 추가 모델

- `autogluon_ts.py`: 대상별 predictor, 지정한 `DirectTabular`/`SeasonalNaive`, train/validation 창 정보, refit, 예측 분위수, 학습 모델 재로드를 실제 버전으로 확인한다. 프리셋이 원치 않는 모델 다운로드를 유발하지 않도록 모델 목록을 직접 지정한다.
- 추가 모델(예: 통계 모델, 다른 FM)은 별도 어댑터와 모델 JSON으로 연결한다. 버전, 라이선스, 네트워크 필요 여부, 주기·horizon·공변량·분위수 지원을 각 모델 계약에 명시한다. 점 예측만 가능한 모델은 확률 지표를 `N/A`로 기록하고, 비교 화면에서 지표별 비교 가능 집합을 분리한다.
- 모델 도입 검증: 단일/다중 시계열, 다중 목표, 외생변수 없음/있음, 5분 및 일 단위, 오프라인 재로드, 파일 변조, 추론 실패 격리.

## 7. 평가·실행·게시

`evaluate.py`는 MAE, pinball loss, 예측구간 포함률, 기준 모델 대비 비율을 동일한 `(origin, item_id, target_name, target_time)` 키 집합에서 계산한다. 사용 건수·제외 건수·결측 실측 비율을 함께 저장한다. 모델 하나가 실패해도 다른 모델의 결과는 보존하지만, 공정 비교 지표에는 완전한 공통 표본만 사용한다. 지표별 유효 표본이 부족하면 `N/A`와 사유를 출력한다.

`run_job.py`는 `validate → preprocess → slice → adapter → quality gate → score → write` 순서로 실행한다. `backtest`, `train`, `predict`의 결과를 `runs/<job>/<run_id>/`에 기록한다. manifest는 설정·원본·정제본·모델·패키지 해시, 시점 목록, 제외 이유, 소요 시간, 실패 스택의 요약을 포함한다. `predict`의 `run_key`에는 정제 데이터와 모델 artifact 해시도 포함한다. 결과와 manifest를 임시 위치에 완성한 다음 원자적으로 게시하고, 성공 후에만 `LATEST.json`을 교체한다. 주 모델 실패 시 승인된 대체 모델을 순서대로 시도한다. 대시보드는 오래된 포인터와 최신 실패를 함께 표시한다.

## 8. 대시보드: `dashboard/`

초기 구현은 Streamlit + Plotly의 읽기 전용 화면으로 둔다. 데이터 원천은 `runs/`의 확정된 manifest·예측·지표와 `LATEST.json`, `prep_manifest.json`이다. 화면에서 모델을 직접 학습시키거나 파일을 수정하지 않는다.

| 화면 | 표시 내용 | 필터 |
|---|---|---|
| 개요 | 최신 예측 시각, 사용 모델, 대체 사용, 실행 성공·실패, 갱신 지연 | dataset, job |
| 예측 | 실측과 mean·분위수 밴드, 목표별 시계열, horizon | item, target, model, 기간 |
| 백테스트 | 공통 표본의 모델별 MAE·pinball·coverage·기준 대비, 원점별/스텝별 성능 | run, model, target |
| 데이터 품질 | 결측·중복·이상치·제외 구간·시계열 수, 전처리 해시 | dataset, run |
| 실행 기록 | 설정/모델 버전, 가중치 검증, 실패 사유, 소요 시간 | job, status |

큰 5분 데이터는 화면에서 원본 전체를 매번 읽지 않는다. 저장소에 시간 구간·시계열 기준으로 분할한 Parquet와 화면용 집계 표를 만들고 캐시한다. 최신 포인터의 경로는 허용된 `runs/` 하위인지 확인한다. 읽기 오류는 빈 성공 화면 대신 오류와 마지막 정상 갱신 시각을 표시한다.

## 9. 운영 준비와 검증 게이트

1. 개발 환경: 기존 가짜 모델 테스트를 통과시키고, 전처리·누수·원점별 가용성에 대한 독립 테스트를 추가한다. 5분 자료의 1일/7일 horizon을 별도로 측정한다.
2. 반입 환경: Chronos-3의 정확한 커밋, 파일 전체 해시, 패키지 wheel과 버전을 기록한다. 운영 서버에서 네트워크를 끈 상태로 로드와 추론을 확인한다.
3. 실제 모델 검증: AutoGluon, Chronos-3, 최소 1개 추가 범용 모델을 같은 원점·시계열·목표로 비교한다. CPU/GPU, 메모리 최대치, 모델 로드·원점당 추론 시간, 실패율을 남긴다.
4. 운영 승격: `candidate → approved`는 비교 지표, 데이터 품질, 지연 허용치, 재현 가능한 가중치·패키지 기록을 확인한 뒤 한다. 기준 미달이면 후보로 남긴다.
5. 배포: 스케줄러는 job JSON을 호출하고 종료 코드와 run_id를 기록한다. 대시보드는 완료된 산출물만 읽는다. DB 연결과 UI에서 작업 시작 기능은 파일 기반 MVP가 안정화된 뒤 추가한다.

## 10. 현재 스캐폴드의 범위

초기 골격 단계에는 프로젝트 폴더, 기존 키트 복사본, Chronos-3 mini 비활성 템플릿, 원본 설계 문서 보관본을 만들었다. 이후 전처리와 Chronos-3 호출 어댑터를 구현했다. 실제 모델 성능 검증과 대시보드는 남아 있다.

## 구현 업데이트 (2026-12-15)

`engine/preprocess/pipeline.py`에 CSV/Parquet 정제, 시각 스냅, 중복 처리, 5분 등 고정 주기 집계, 결측 격자, train MAD 이상치 표시, 원본·설정 기반 캐시, 품질 manifest를 구현했습니다. `run_job.py`가 자동으로 호출합니다. target 보정과 이상치 가리기는 모델 입력에만 적용하며 실측 평가는 보존합니다. EPF 5개 JSON은 전처리 단계를 사용합니다. 세부 지원 범위는 [전처리 계약](../engine/preprocess/README.md)에 기록했습니다. 기존 `preprocess` 미설정 JSON의 전체 기간 보간은 추후 이전 로더 이관 시 제거할 과제입니다.

## 모델 어댑터 업데이트 (2026-12-15)

AutoGluon DirectTabular·RecursiveTabular를 초기 ML 비교군으로 지정하고 DeepAR·TFT를 추가 후보로 등록했습니다. 모델별 지원하지 않는 공변량은 제외 이유를 기록합니다. `max_val_windows`로 AutoGluon 검증 횟수를 제한합니다. Hugging Face Chronos-3 mini 제로샷 어댑터와 고정 커밋 모델 JSON을 추가했습니다. 실제 패키지·가중치가 없는 개발 환경에서는 모의 계약 테스트만 실행했습니다. 상세 목록은 [모델 목록](MODEL_ROSTER.md)에 있습니다.

## 2026-12-15: 모델 비교군 확장

Hugging Face 제로샷 후보에 TiRex-2, t0-gamma, Timestral-209M, TimesFM-3, Toto 2.0, Moirai 2.0을 등록했다. 공변량을 지원하는 모델은 기본 ID와 `_cov` ID를 분리했다. 전체 설정과 지원 범위는 [모델 목록](MODEL_ROSTER.md)을 따른다. 공통 평가 행 지표를 추가했고, 패키지·가중치가 없는 환경에서는 모의 객체 계약 테스트만 통과했다. 실모델 실행 검증은 계속 남아 있다.

AutoGluon 학습형 모델에 PerStepTabular, PatchTST, TiDE, WaveNet, DLinear, SimpleFeedForward를 추가했다. 통계 비교군 ETS, AutoARIMA, AutoETS, Theta도 등록했다. 공변량 직접 지원 모델 4종은 `_cov` 설정을 함께 만들었고 전체 비교 작업 예시는 38개 모델 설정을 참조한다.

학습 입력·저장 산출물 검증은 `engine/training.py`, 공통 추론은 `engine/inference.py`로 분리했다. AutoGluon과 Chronos-3의 의존성 충돌로 별도 환경에서 실행한 예측은 `engine/merge_runs.py`로 병합한다. 실제 DirectTabular 학습·재로드와 Chronos-3 mini 제로샷 추론을 작은 합성 데이터에서 확인했다. [실행 방법](EXECUTION.md)을 따른다.

## 현재 벤치마크 모델 교체

Chronos-3 mini 일반형·공변량형을 같은 패키지와 어댑터를 사용하는 Chronos-3 small로 교체했다. 새 모델은 Hugging Face의 고정 커밋 가중치와 파일 SHA-256을 모델 JSON에 기록한다. 이전 mini 설정은 `configs/archive/models/`에 보관한다. 5개 EPF 데이터셋의 이전 36개 모델 결과는 데이터 해시와 예측 원점이 일치할 때만 재사용하며, small 두 버전의 test 전체 제로샷 추론을 새로 실행해 38개 결과를 다시 병합한다. [갱신 절차](FULL_38_SETUP.md)를 따른다.
