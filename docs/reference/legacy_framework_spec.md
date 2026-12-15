# 범용 시계열 예측 프레임워크: 구조, 모듈별 관리 데이터, JSON 양식

| 항목 | 내용 |
|---|---|
| 기준 | ts_forecast_kit 1.0 (설정 버전 `spec_version: "1.0"`) |
| 작성일 | 2026-12-15 |
| 범위 | AutoGluon(Naive·ML) + Hugging Face 시계열 파운데이션 모델(FM), 온프레미스 오프라인 실행, Docker 미사용 |
| 상태 표기 | **구현**: 키트에 코드 있음. 실제 모델 대신 가짜 모델로 연결 구조만 테스트함 / **예정**: 설계만 있고 코드 없음 |

> 실제 AutoGluon·Chronos-2 실행 성능과 처리 시간은 아직 검증하지 않았습니다. 승인된 사내 서버에 설치한 뒤 확인해야 합니다.

---

## 1. 프레임워크 구조도

구조도 이미지(같은 폴더의 `framework_diagram.png`):

![범용 시계열 예측 프레임워크 구조](framework_diagram.png)

Mermaid 원본입니다. VS Code, GitLab, Confluence 등 Mermaid를 지원하는 뷰어에서 그대로 렌더링됩니다.

```mermaid
flowchart TB
  subgraph TRIG["⑤ 실행 트리거"]
    AGENT["에이전트 UI (선택)<br/>FastAPI · LangGraph"]
    SCHED["사내 스케줄러<br/>cron · 사내 배치"]
  end
  subgraph ONLINE["① 반입 준비 · 인터넷 가능 PC"]
    HF[("Hugging Face Hub")] --> FETCH["tools/fetch_hf_model.py<br/>커밋 고정 다운로드 · sha256 기록"]
    PYPI[("PyPI")] --> WHEEL["pip download<br/>오프라인 wheel 묶음"]
  end
  subgraph CONFIG["② 설정 계층 · JSON"]
    DSJ["datasets/*.json<br/>데이터 계약"]
    JJ["jobs/*.json<br/>실행 단위 · 모드"]
    MJ["models/*.json<br/>모델 호출 계약"]
  end
  subgraph ENGINE["③ 실행 엔진 · 사내 서버 · Python venv · 오프라인"]
    SPEC["specs.py<br/>설정 검증"]
    RUN["run_job.py<br/>backtest · train · predict"]
    REG["registry.py<br/>모델 상태 · 패키지 · 가중치 해시 확인"]
    PREP["preprocess.py (예정)<br/>시각 정리 · 집계 · 결측 · 이상치"]
    DATA["data.py<br/>로드 · TVT 분할 · 시점별 자르기(누수 차단)"]
    subgraph ADP["adapters/ · 표준 예측 형식"]
      AG["autogluon_ts.py<br/>SeasonalNaive · DirectTabular"]
      CH["hf_chronos2.py<br/>Chronos-2 제로샷"]
    end
    EVAL["evaluate.py<br/>품질 게이트 · 지표"]
  end
  subgraph STORE["④ 저장소 · 사내 디스크"]
    RAW[("data/<br/>원본 CSV · Parquet")]
    PROC[("processed/ (예정)<br/>정제 Parquet")]
    MS[("model_store/<br/>hf 가중치 · trained 모델")]
    RUNS[("runs/job_id/run_id/<br/>forecasts · metrics · manifest")]
    LATEST[("LATEST.json<br/>최신 게시본 포인터")]
  end
  subgraph SERVE["⑥ 활용"]
    DASH["대시보드<br/>Streamlit · Plotly 또는 PBIRS"]
  end

  SCHED -->|"정해진 주기에 실행"| JJ
  AGENT -.->|"작업 생성 · 실행 요청"| JJ
  DSJ --> SPEC
  JJ --> RUN
  MJ --> REG
  RUN -->|"검증"| SPEC
  RUN -->|"모델 조회"| REG
  RUN -->|"데이터 준비"| DATA
  RAW --> PREP
  PREP -->|"정제 데이터"| DATA
  PREP -.->|"캐시 저장"| PROC
  DATA -->|"Slice"| ADP
  REG -->|"어댑터 로드"| ADP
  MS -->|"가중치 · 학습 모델"| ADP
  ADP -.->|"train 결과 저장"| MS
  ADP -->|"표준 예측"| EVAL
  EVAL --> RUNS
  RUNS -->|"predict 성공 시"| LATEST
  RUNS --> DASH
  LATEST --> DASH
  FETCH -.->|"승인 반입 · 커밋 고정"| MS
  WHEEL -.->|"승인 반입 · venv 설치"| ENGINE

  classDef planned stroke-dasharray: 5 5
  class PREP,PROC planned
```

### 1.1 계층별 역할

| 계층 | 구성 | 역할 | 상태 |
|---|---|---|---|
| ① 반입 준비 | `tools/fetch_hf_model.py`, `pip download` | 인터넷 가능 PC에서 모델 가중치(커밋 고정, sha256 기록)와 Python 패키지(wheel)를 준비해 승인 절차로 반입 | 구현 |
| ② 설정 계층 | dataset / model / job JSON | 무엇을(데이터), 어떻게(모델 호출), 언제·어떤 모드로(작업) 실행할지 코드 밖에서 선언 | 구현 |
| ③ 실행 엔진 | `specs`, `data`, `registry`, `adapters`, `evaluate`, `run_job` | 설정 검증 → 데이터 준비 → 모델 호출 → 품질 게이트·평가 → 결과 기록 | 구현 (전처리 모듈은 예정) |
| ④ 저장소 | `data/`, `processed/`, `model_store/`, `runs/`, `LATEST.json` | 원본, 정제 데이터, 모델, 실행 결과, 최신 게시본 포인터 | 구현 (`processed/`는 예정) |
| ⑤ 실행 트리거 | 사내 스케줄러, 에이전트 UI | 정해진 주기에 작업 실행, 사용자 요청으로 작업 생성·실행 | 예정 (명령행 실행은 구현) |
| ⑥ 활용 | 대시보드 | `runs/`와 `LATEST.json`을 읽어 예측·지표·실행 상태 표시 | 예정 |

---

## 2. 실행 흐름 (모드별)

```mermaid
flowchart TD
  START(["python -m engine.run_job --job jobs/작업.json"]) --> V["job · dataset · model JSON 검증"]
  V --> L["데이터 로드 · 품질 처리<br/>data_report 기록"]
  L --> M{"mode"}
  M -->|"backtest"| B1["학습 필요 모델: train ~ validation.end로 1회 학습"]
  B1 --> B2["test 구간 예측 시점 목록 생성<br/>origin_step 간격"]
  B2 --> B3["시점마다 Slice 생성 → 모든 모델 예측<br/>test 구간 중 재학습 없음"]
  B3 --> B4["품질 게이트 → 실측값 결합"]
  B4 --> B5["forecasts · metrics · metrics_by_step · manifest 저장"]
  M -->|"train"| T1["requires_training 모델만 학습"]
  T1 --> T2["model_store/trained/dataset/model/run_id 저장<br/>manifest에 trained_dir 기록"]
  M -->|"predict"| P1["최신 시점 또는 as_of 결정<br/>run_key 계산"]
  P1 --> P2{"같은 run_key로<br/>이미 게시됨?"}
  P2 -->|"예"| P3["건너뜀 · 중복 게시 방지"]
  P2 -->|"아니오"| P4["models → fallback_models 순서로 시도"]
  P4 --> P5{"품질 게이트 통과?"}
  P5 -->|"예"| P6["forecasts 저장 · LATEST.json 갱신"]
  P5 -->|"아니오 · 다음 모델"| P4
  P5 -->|"모두 실패"| P7["LATEST.json 유지<br/>대시보드는 갱신 지연 표시"]
```

| 모드 | 목적 | 입력 | 출력 |
|---|---|---|---|
| `backtest` | 모든 모델을 같은 test 시점·시계열에서 비교 | dataset의 `splits`, `backtest` | `forecasts`, `metrics`, `metrics_by_step`, `manifest.json` |
| `train` | 운영용 ML 모델 학습·저장 | dataset의 `splits.train`(+`validation`) | `model_store/trained/...`, `manifest.json` |
| `predict` | 최신 시점 예측을 게시 | job의 `trained_models`, `fallback_models`, `as_of` | `forecasts`, `manifest.json`, `LATEST.json` |

---

## 3. 디렉터리 구조

```text
ts_forecast_kit/
├─ configs/
│  ├─ datasets/   *.json      데이터 계약 (dataset JSON)
│  ├─ models/     *.json      모델 호출 계약 (model JSON) = 모델 레지스트리
│  └─ jobs/       *.json      실행 단위 (job JSON)
├─ engine/
│  ├─ specs.py                설정 검증, DatasetSpec
│  ├─ preprocess.py           (예정) 전처리
│  ├─ data.py                 로드·품질 처리·TVT 분할·Slice·실측 결합
│  ├─ registry.py             모델 조회·상태·패키지·가중치 해시 확인
│  ├─ evaluate.py             품질 게이트·지표
│  ├─ run_job.py              backtest / train / predict 실행
│  └─ adapters/
│     ├─ base.py              공통 인터페이스·표준 예측 형식
│     ├─ autogluon_ts.py      AutoGluon TimeSeries
│     └─ hf_chronos2.py       Chronos-2
├─ tools/
│  ├─ fetch_hf_model.py       (인터넷 가능 PC) HF 모델 커밋 고정 다운로드·sha256 기록
│  └─ make_sample_data.py     예시 데이터 생성
├─ data/                      원본 CSV·Parquet
├─ processed/                 (예정) 정제 Parquet + prep_manifest.json
├─ model_store/
│  ├─ hf/<repo__name>/<commit>/        반입한 FM 가중치 + artifact_manifest.json
│  └─ trained/<dataset>/<model>/<run_id>/  train 모드 결과
├─ runs/<job_id>/<run_id>/    실행 결과 (forecasts·metrics·manifest)
│  └─ (predict) <origin>_<run_key>/ + LATEST.json
└─ tests/                     가짜 모델로 연결 구조 확인
```

---

## 4. 모듈별 관리 데이터

### 4.1 요약

| 모듈 | 역할 | 읽는 데이터 | 관리·생성 데이터 | 상태 |
|---|---|---|---|---|
| `specs.py` | 설정 검증 | dataset / model / job JSON | `DatasetSpec`(분할 구간·컬럼 역할·주기), 검증 오류 목록, 경고(`dataset_warnings`), 설정 해시 | 구현 |
| `preprocess.py` | 원본 → 정제 데이터 | 원본, dataset JSON의 `preprocess` 블록 | `processed/<dataset>/<hash>.parquet`, `prep_manifest.json` | 예정 |
| `data.py` | 로드·분할·누수 차단 | 원본(전처리 후 정제본), `DatasetSpec` | `Prepared`, `Slice`, `data_report`, 예측 시점 목록, 실측값 | 구현 |
| `registry.py` | 모델 레지스트리 | `configs/models/*.json`, 설치 패키지, `model_store/hf/...` | 모델 목록, 상태 허용 여부, 패키지 버전, 가중치 해시 확인 결과 | 구현 |
| `adapters/base.py` | 공통 인터페이스 | `Slice`, static 표 | 표준 예측 형식, 분위수 컬럼명 규칙(`p10`…) | 구현 |
| `adapters/autogluon_ts.py` | AutoGluon 호출 | 학습 구간, `Slice`, model JSON `train` 블록 | 학습된 predictor(목표 변수별), `fit` 정보(검증 창 수 등) | 구현 |
| `adapters/hf_chronos2.py` | Chronos-2 호출 | 로컬 가중치, `Slice` | 예측(학습 없음) | 구현 |
| `evaluate.py` | 품질 게이트·지표 | 표준 예측, 실측값 | 게이트 오류·보정 기록, `metrics`, `metrics_by_step` | 구현 |
| `run_job.py` | 실행 오케스트레이션 | job JSON | `runs/...` 전체, `manifest.json`, `LATEST.json`, run_id·run_key | 구현 |
| `tools/fetch_hf_model.py` | 모델 반입 준비 | HF Hub(인터넷 가능 PC) | `model_store/hf/.../artifact_manifest.json`, model JSON `artifact` 블록 갱신 | 구현 |
| 대시보드 | 조회·모니터링 | `runs/`, `LATEST.json`, `manifest.json` | 화면 상태(갱신 지연 표시 등) | 예정 |
| 스케줄러 연동 | 주기 실행 | job JSON | 실행 로그·종료 코드 | 예정 |

### 4.2 엔진 내부 데이터 구조

**`Prepared`** (`data.py`, 데이터 로드 결과)

| 필드 | 내용 |
|---|---|
| `frame` | 긴 형식 표: `item_id`, `timestamp`, 목표 변수들, `known_future`, `past_only` |
| `static` | `item_id` 인덱스의 정적 특성 표 (없으면 None) |
| `id_map` | `item_id` ↔ 원본 시계열 ID 컬럼 대응표. 여러 ID 컬럼 값은 세로줄 문자로 이어 `item_id`를 만들고, ID 컬럼이 없으면 `__all__` |
| `last_observed` | 시계열별 마지막 실측 시각 |
| `report` | `rows_read`, `duplicates_dropped`, `timestamps_inserted`, `target_values_filled`, `series` 등 |

**`Slice`** (`data.slice_at`, 예측 시점 하나에서 모델에 주는 입력. 누수를 막는 유일한 지점)

| 필드 | 내용 |
|---|---|
| `origin` | 예측 시점. 이 시각까지의 실측만 컨텍스트에 포함 |
| `context` | `origin` 이하의 이력: `item_id`, `timestamp`, 목표 변수, `known_future`, `past_only`. `max_context_steps`로 길이 제한 |
| `future_known` | (`origin`, `origin` + horizon] 구간의 `known_future` 값만 포함. 값이 비면 해당 시계열은 제외 |
| `skipped` | 제외한 시계열과 이유 (예측 시점 실측 없음, 이력 부족, 미래 공변량 불완전) |

**표준 예측 형식** (모든 어댑터 공통 반환 형식)

| 컬럼 | 내용 |
|---|---|
| `item_id`, `target_name`, `target_time` | 시계열, 목표 변수명, 예측 대상 시각 |
| `mean` | 평균 예측 |
| `p10`, `p50`, `p90` … | 분위수 예측. 컬럼명은 `p{q×100}` (예: 0.025 → `p2.5`) |

---

## 5. JSON 양식

### 5.0 JSON 간 참조 관계

```mermaid
flowchart LR
  JOB["job JSON"] -->|"dataset · 경로"| DS["dataset JSON"]
  JOB -->|"model_registry_dir + models · fallback_models"| MOD["model JSON · model_id"]
  JOB -->|"trained_models · model_id별 경로"| TR[("model_store/trained/...")]
  MOD -->|"artifact.local_dir · files.sha256"| W[("model_store/hf/...")]
  DS -->|"source.path"| RAWF[("원본 데이터")]
  DS -.->|"preprocess 블록 · 예정"| PRE["preprocess.py"]
```

| 종류 | 위치 | 한 파일이 정의하는 것 | 변경 주체 |
|---|---|---|---|
| dataset JSON | `configs/datasets/` | 데이터 하나의 계약: 컬럼 역할, 주기, 예측 길이, TVT 분할 | 데이터 담당자 |
| model JSON | `configs/models/` | 모델 하나의 호출 계약: 어댑터, 능력, 학습·추론 옵션, 가중치 출처 | 모델 담당자 |
| job JSON | `configs/jobs/` | 실행 하나: 어떤 데이터에 어떤 모델을 어떤 모드로 돌릴지 | 운영 담당자 |

### 5.1 dataset JSON (데이터 계약)

```json
{
  "spec_version": "1.0",
  "dataset_id": "sample_daily_demand",
  "description": "품목별 일별 수요 예측 예시 (합성 데이터)",
  "owner": "담당자 이름 또는 부서",
  "source": { "type": "file", "format": "csv", "path": "data/sample_daily_demand.csv", "encoding": "utf-8" },
  "schema": {
    "timestamp_column": "date",
    "timestamp_format": "%Y-%m-%d",
    "timezone": "Asia/Seoul",
    "frequency": "D",
    "series_id_columns": ["plant", "item"],
    "targets": [ { "column": "demand", "unit": "EA", "non_negative": true } ],
    "covariates": {
      "known_future": [
        { "column": "is_holiday", "dtype": "int", "availability": "사내 휴일 캘린더, 연초 확정" },
        { "column": "promo_plan", "dtype": "float", "availability": "예측 발행 시점에 확정된 판촉 계획만 사용" }
      ],
      "past_only": [ { "column": "inventory", "dtype": "float" } ],
      "static":    [ { "column": "region", "dtype": "category" } ]
    }
  },
  "quality": {
    "duplicate_policy": "error",
    "missing_timestamp_policy": "insert_nan",
    "missing_target_policy": "interpolate",
    "missing_covariate_policy": "ffill",
    "min_history_steps": 120
  },
  "forecast": { "horizon": 14, "quantile_levels": [0.1, 0.5, 0.9], "seasonal_period": 7 },
  "splits": {
    "train":      { "start": "2023-01-01", "end": "2025-03-31" },
    "validation": { "start": "2025-04-01", "end": "2025-06-29" },
    "test":       { "start": "2025-06-30", "end": "2025-12-31" }
  },
  "backtest": { "origin_step": 7, "max_context_steps": 1024 }
}
```

| 필드 | 필수 | 형식·허용값 | 설명 |
|---|---|---|---|
| `spec_version` | ✔ | `"1.0"` | 양식 버전 |
| `dataset_id` | ✔ | 문자열 | 결과 경로와 대시보드에서 쓰는 고유 ID |
| `source.type` / `format` / `path` | ✔ | `file` / `csv`·`parquet` / 상대 경로 | 현재는 파일만 지원. DB 읽기는 추후 확장 |
| `schema.timestamp_column` | ✔ | 컬럼명 | 시각 컬럼 |
| `schema.timestamp_format` |  | strftime 형식 | 생략하면 자동 해석 |
| `schema.timezone` |  | 예: `Asia/Seoul` | 시간대가 붙은 시각은 이 시간대의 벽시계 시각으로 변환 |
| `schema.frequency` | ✔ | pandas 주기 문자열: `5min`, `15min`, `h`, `D`, `W`, `MS` 등 | 모델에 들어가는 주기 (전처리에서 집계하면 집계 후 주기) |
| `schema.series_id_columns` |  | 컬럼명 배열 (빈 배열 가능) | 여러 시계열을 구분하는 키. 비우면 단일 시계열 |
| `schema.targets[]` | ✔ | `column`, `unit`, `non_negative` | 1개 이상. `non_negative: true`면 음수 예측을 0으로 보정하고 기록 |
| `covariates.known_future[]` |  | `column`, `dtype`, `availability` | 예측 시점에 미래 값을 알 수 있는 변수. `availability`(근거)가 비면 경고 |
| `covariates.past_only[]` |  | `column`, `dtype` | 과거 값만 쓰는 변수 |
| `covariates.static[]` |  | `column`, `dtype` | 시계열별 고정 속성 |
| `quality.duplicate_policy` |  | `error`(기본)·`keep_last` | (시계열, 시각) 중복 처리 |
| `quality.missing_timestamp_policy` |  | `error`(기본)·`insert_nan` | 주기상 빠진 시각 처리 |
| `quality.missing_target_policy` |  | `error`(기본)·`interpolate`·`ffill`·`zero`·`keep` | 목표 변수 결측 처리 |
| `quality.missing_covariate_policy` |  | `error`(기본)·`ffill` | 공변량 결측 처리 (실측 구간에만 적용, 미래 행은 채우지 않음) |
| `quality.min_history_steps` |  | 정수 (기본 1) | 이보다 이력이 짧은 시계열은 해당 시점에서 제외 |
| `forecast.horizon` | ✔ | 정수 ≥ 1 | 예측 길이 (스텝 수) |
| `forecast.quantile_levels` |  | (0,1) 오름차순·중복 없음 | 분위수 예측 수준 |
| `forecast.seasonal_period` |  | 정수 | 계절 주기 (일별 7, 시간별 24, 5분 288 등) |
| `splits.train` / `validation` |  | `start`, `end` | 학습이 필요한 ML 모델만 사용. FM은 학습하지 않음 |
| `splits.test` | ✔ | `start`, `end` | 모든 모델의 공통 평가 구간 |
| `backtest.origin_step` |  | 정수 (기본 = horizon) | 예측 시점 간격 (스텝) |
| `backtest.max_context_steps` |  | 정수 | 모델에 주는 이력 길이 상한 |

**TVT 분할 규칙**

- 모든 구간은 시작·끝을 **포함**하고, 데이터셋 시간대의 벽시계 시각 기준입니다.
- 일 단위 미만 주기(`5min`, `h` 등)는 `"2025-06-30T23:55"`처럼 **시각까지** 적어야 합니다. 날짜만 쓰면 오류입니다.
- 구간이 겹치면 안 됩니다: `validation.start > train.end`, `test.start > (validation 또는 train).end`. 사이에 공백이 있으면 경고만 합니다.
- validation과 test는 각각 horizon 이상이어야 합니다.
- test 예측 시점: 첫 시점 = `test.start` − 1스텝, 마지막 시점 = `test.end` − horizon 스텝, 간격 = `origin_step`.
- AutoGluon 검증 창: `num_val_windows = max(1, (검증 스텝 수 − horizon) // horizon + 1)`, `val_step_size = horizon`. 창에 들지 않은 검증 구간 앞부분은 학습에만 쓰이고 `fit.note`에 기록됩니다.
- 한 컬럼을 두 역할(예: target과 past_only)에 지정하면 오류입니다.

### 5.2 preprocess 블록 (예정, dataset JSON에 추가)

```json
"preprocess": {
  "raw_frequency": "5min",
  "timestamp": { "label": "end", "snap_tolerance": "30s" },
  "dedupe": "last",
  "resample": {
    "to": "15min",
    "agg": { "load_kw": "mean", "energy_kwh": "sum", "temp": "mean" },
    "min_valid_ratio": 0.8
  },
  "gaps": { "target": { "method": "time", "max_gap_steps": 6 }, "long_gap": "keep_nan" },
  "outliers": { "method": "rolling_mad", "window_steps": 2016, "threshold": 6, "action": "set_nan", "fit_on": "train" },
  "covariate_alignment": { "temp": { "source_freq": "h", "method": "interpolate" } }
}
```

| 필드 | 설명 |
|---|---|
| `raw_frequency` | 원본 주기. `schema.frequency`는 전처리 **후** 주기 |
| `timestamp.label` | 계측 시각이 구간의 시작(`start`)인지 끝(`end`)인지. 예: `00:05`가 00:00–00:05 구간을 뜻하면 `end` |
| `timestamp.snap_tolerance` | 격자에서 이 범위 안으로 어긋난 시각은 격자에 맞춤 |
| `dedupe` | 중복 시각 처리 (`last`, `first`, `mean`) |
| `resample.agg` | 컬럼별 집계 방식. 순간값(kW)은 `mean`, 누적량(kWh)은 `sum` |
| `resample.min_valid_ratio` | 집계 구간 안의 유효값 비율이 이보다 낮으면 NaN |
| `gaps.target.max_gap_steps` | 이 길이 이하의 공백만 보간. 더 긴 공백은 `long_gap` 정책에 따름 |
| `outliers.fit_on` | 이상치 기준값은 `train` 구간에서만 계산 (누수 방지) |
| `covariate_alignment` | 주기가 다른 공변량을 목표 주기 격자에 맞추는 방법 |

전처리 원칙: 시각 정리·집계·짧은 결측 보간처럼 통계값을 쓰지 않는 처리는 전체 데이터에 적용합니다. 이상치 기준처럼 통계값을 계산하는 처리는 train 구간에서만 계산합니다. 정규화(스케일링)는 모델이 내부에서 하므로 전처리에서는 하지 않습니다. 미래 공변량(기상 예보 등)은 백테스트에서도 **그 시점에 실제로 받아둔 예보값**을 써야 하므로 데이터를 쌓을 때부터 예보 버전을 따로 보관합니다.

### 5.3 model JSON (모델 호출 계약)

**(1) AutoGluon 기준 모델: SeasonalNaive**

```json
{
  "spec_version": "1.0",
  "model_id": "ag_seasonal_naive",
  "version": "1.0.0",
  "status": "approved",
  "family": "baseline",
  "backend": "autogluon_timeseries",
  "adapter": "engine.adapters.autogluon_ts:AutoGluonTSAdapter",
  "requires_training": true,
  "description": "비교 기준 모델. 같은 계절 주기의 직전 값을 예측값으로 사용",
  "capabilities": {
    "known_future_covariates": false, "past_covariates": false, "static_features": false,
    "multivariate_targets": false, "probabilistic": true,
    "max_context_steps": null, "max_horizon": null
  },
  "runtime": { "device": "cpu", "random_seed": 123, "time_limit_sec": 600,
               "python_packages": { "autogluon.timeseries": "==1.6.1" } },
  "train": { "hyperparameters": { "SeasonalNaive": {} }, "enable_ensemble": false,
             "eval_metric": "WQL", "refit_full": false },
  "predict": { "model_name": null },
  "artifact": null
}
```

**(2) AutoGluon ML 모델: DirectTabular** (위와 다른 부분만)

```json
{
  "model_id": "ag_direct_tabular",
  "status": "candidate",
  "family": "ml",
  "capabilities": { "known_future_covariates": true, "past_covariates": true, "static_features": true, "...": "..." },
  "runtime": { "time_limit_sec": 1800, "...": "..." },
  "train": { "hyperparameters": { "DirectTabular": {} }, "enable_ensemble": false,
             "eval_metric": "WQL", "refit_full": true }
}
```

**(3) Hugging Face FM: Chronos-2**

```json
{
  "spec_version": "1.0",
  "model_id": "hf_chronos2",
  "version": "1.0.0",
  "status": "candidate",
  "family": "foundation",
  "backend": "huggingface",
  "adapter": "engine.adapters.hf_chronos2:Chronos2Adapter",
  "requires_training": false,
  "description": "Chronos-2 제로샷 예측. 승인 반입된 로컬 가중치만 사용",
  "capabilities": {
    "known_future_covariates": true, "past_covariates": true, "static_features": false,
    "multivariate_targets": true, "probabilistic": true,
    "max_context_steps": 8192, "max_horizon": 1024
  },
  "runtime": { "device": "cpu", "random_seed": 123,
               "python_packages": { "chronos-forecasting": "==<검증한 버전>", "torch": "==<검증한 버전>" } },
  "train": null,
  "predict": { "multivariate": false, "max_context_steps": 2048, "extra_kwargs": {} },
  "artifact": {
    "source": "huggingface_hub",
    "repo_id": "amazon/chronos-2",
    "revision": "29ec3766d36d6f73f0696f85560a422f50e8498c",
    "license": "apache-2.0",
    "local_dir": "model_store/hf/amazon__chronos-2/29ec3766d36d6f73f0696f85560a422f50e8498c",
    "files": [
      { "path": "config.json", "sha256": "<fetch_hf_model.py 실행 결과로 채움>" },
      { "path": "model.safetensors", "sha256": "<fetch_hf_model.py 실행 결과로 채움>" }
    ]
  }
}
```

| 필드 | 필수 | 형식·허용값 | 설명 |
|---|---|---|---|
| `model_id` | ✔ | 문자열 (레지스트리 안에서 고유) | job JSON에서 부르는 이름 |
| `version` | ✔ | 문자열 | 결과 행(`model_version`)에 기록 |
| `status` | ✔ | `candidate`·`approved`·`retired` | job의 `allowed_status`에 없는 상태면 실행 거부. 운영 예측은 `approved`만 허용 |
| `family` |  | `baseline`·`ml`·`foundation` | 분류용 |
| `backend` | ✔ | `autogluon_timeseries`·`huggingface` | `huggingface`면 `artifact` 블록 필수 |
| `adapter` | ✔ | `module:Class` | `engine.adapters.`로 시작하는 경로만 허용 |
| `requires_training` | ✔ | bool | `true`면 backtest·train에서 학습하고, predict에는 `trained_models` 경로 필요 |
| `capabilities.*` | ✔ | bool / 정수·null | 모델이 쓸 수 없는 공변량은 오류 없이 제외하고 `unused_inputs`에 기록. `max_horizon`보다 horizon이 길면 오류 |
| `runtime.python_packages` |  | `{"패키지": "==x.y.z"}` | 설치 버전과 다르면 실행 거부. 비어 있거나 임시값이면 경고 |
| `runtime.time_limit_sec`, `random_seed`, `device` |  |  | 학습 시간 제한, 재현성, CPU 사용 |
| `train.hyperparameters` | AutoGluon | 모델 이름 사전 | **모델을 명시해서 지정**. 프리셋을 쓰면 FM 가중치를 자동 다운로드하려 하므로 사용 금지 |
| `train.enable_ensemble`, `eval_metric`, `refit_full` | AutoGluon |  | AutoGluon `fit` 옵션 |
| `predict.*` |  | 모델별 | 어댑터가 읽는 추론 옵션 (예: Chronos-2 `max_context_steps`) |
| `artifact.revision` | HF | 40자리 커밋 해시 | 브랜치명(`main`) 금지 |
| `artifact.files[].sha256` | HF | 해시 | 실행 때마다 확인하고, 다르면 해당 모델만 실패 처리 |

### 5.4 job JSON (실행 단위)

**backtest**

```json
{
  "spec_version": "1.0",
  "job_id": "sample_daily_demand_backtest",
  "mode": "backtest",
  "dataset": "configs/datasets/sample_daily_demand.json",
  "model_registry_dir": "configs/models",
  "models": ["ag_seasonal_naive", "ag_direct_tabular", "hf_chronos2"],
  "baseline_model": "ag_seasonal_naive",
  "allowed_status": ["approved", "candidate"],
  "output_dir": "runs",
  "output_format": "csv"
}
```

**train**

```json
{
  "spec_version": "1.0",
  "job_id": "sample_daily_demand_train",
  "mode": "train",
  "dataset": "configs/datasets/sample_daily_demand.json",
  "model_registry_dir": "configs/models",
  "models": ["ag_seasonal_naive", "ag_direct_tabular"],
  "allowed_status": ["approved", "candidate"]
}
```

**predict**

```json
{
  "spec_version": "1.0",
  "job_id": "sample_daily_demand_predict",
  "mode": "predict",
  "dataset": "configs/datasets/sample_daily_demand.json",
  "model_registry_dir": "configs/models",
  "models": ["ag_direct_tabular"],
  "fallback_models": ["ag_seasonal_naive"],
  "allowed_status": ["approved"],
  "trained_models": {
    "ag_direct_tabular": "model_store/trained/sample_daily_demand/ag_direct_tabular/<학습 run_id>",
    "ag_seasonal_naive": "model_store/trained/sample_daily_demand/ag_seasonal_naive/<학습 run_id>"
  },
  "as_of": null,
  "output_dir": "runs",
  "output_format": "csv"
}
```

| 필드 | 필수 | 설명 |
|---|---|---|
| `job_id` | ✔ | 결과 폴더 이름 (`runs/<job_id>/`) |
| `mode` | ✔ | `backtest`·`train`·`predict` |
| `dataset` | ✔ | dataset JSON 경로 |
| `model_registry_dir` | ✔ | model JSON 폴더 |
| `models` | ✔ | 실행할 `model_id` 목록. predict에서는 앞에서부터 시도 |
| `baseline_model` | backtest | `models`에 포함돼야 함. 지표의 `*_vs_baseline` 기준 |
| `allowed_status` |  | 기본 `["approved"]` |
| `fallback_models` | predict | 주 모델이 모두 실패하면 순서대로 시도 |
| `trained_models` | predict | 학습 필요 모델별 train 결과 경로 |
| `as_of` | predict | 비우면 데이터의 최신 시점, 지정하면 그 시각 이하의 최신 시점 |
| `output_dir`, `output_format` |  | 기본 `runs`, `csv` (`parquet` 가능) |

---

## 6. 산출물 양식

### 6.1 forecasts (예측 결과)

| 컬럼 | 설명 |
|---|---|
| `run_id`, `dataset_id`, `model_id`, `model_version` | 실행·데이터·모델 식별 |
| `forecast_origin` | 예측 시점 |
| `item_id` + 원본 시계열 ID 컬럼들 | 시계열 식별 |
| `target_name`, `target_time`, `horizon_step` | 목표 변수, 예측 대상 시각, 몇 스텝 앞인지(1부터) |
| `mean`, `p10`, `p50`, `p90` … | 예측값 |
| `actual` | backtest에만 있음. 실측값 |

### 6.2 metrics / metrics_by_step (backtest)

| 컬럼 | 설명 |
|---|---|
| `model_id`, `target_name` (+ `horizon_step`) | 집계 단위 |
| `n` | 평가 행 수 |
| `mae` | p50(없으면 mean) 기준 평균 절대 오차 |
| `mean_pinball` | 분위수별 pinball loss 평균 |
| `interval_coverage`, `interval_nominal` | 최저~최고 분위수 구간에 실측이 들어간 비율, 명목 비율(예: 0.8) |
| `mae_vs_baseline`, `pinball_vs_baseline` | 기준 모델 대비 비율 (1보다 작으면 기준 모델보다 좋음) |

### 6.3 manifest.json (실행 기록)

```json
{
  "job_id": "sample_daily_demand_backtest",
  "mode": "backtest",
  "run_id": "<실행시각>-<해시8자리>",
  "dataset_id": "sample_daily_demand",
  "dataset_spec_hash": "<dataset JSON 해시>",
  "data_sha256": "<원본 파일 해시>",
  "dataset_warnings": [],
  "data_report": { "rows_read": 0, "duplicates_dropped": 0, "timestamps_inserted": 0, "target_values_filled": 0, "series": 0 },
  "packages": { "pandas": "x.y.z", "...": "..." },
  "origins": ["2025-06-29 00:00:00", "..."],
  "models": {
    "ag_direct_tabular": {
      "status": "completed",
      "version": "1.0.0",
      "spec_hash": "<model JSON 해시>",
      "unused_inputs": [],
      "packages": { "autogluon.timeseries": "1.6.1" },
      "warnings": [],
      "artifact_verified": [],
      "fit": { "validation_steps": 90, "num_val_windows": 6, "val_step_size": 14, "note": "검증 구간 앞쪽 6스텝은 검증 창에 들지 않고 학습에만 쓰임" },
      "trained_dir": "runs/.../models/ag_direct_tabular",
      "failed_origins": {}
    }
  },
  "metrics": [ { "model_id": "ag_direct_tabular", "target_name": "demand", "mae": 0.0, "...": "..." } ]
}
```

모델별 `status` 값: `completed`, `completed_with_failures`(일부 시점 실패, `failed_origins`에 이유), `failed`(`error` 기록), train 모드는 `trained` 또는 `skipped (학습 불필요)`, predict 모드는 `published`.

predict 모드에는 `run_key`(같은 입력이면 같은 값, 중복 게시 방지), `forecast_origin`, `status`(`published`·`failed`), `published_model`, `used_fallback`, 모델별 `order`, `is_fallback`, `skipped_series`가 추가됩니다.

### 6.4 LATEST.json (최신 게시본 포인터, predict 성공 시에만 갱신)

```json
{
  "run_dir": "runs/sample_daily_demand_predict/20251231T0000_<run_key>",
  "forecast_origin": "2025-12-31 00:00:00",
  "model_id": "ag_direct_tabular",
  "used_fallback": false
}
```

대시보드는 이 파일이 가리키는 결과만 표시합니다. 모든 모델이 실패하면 이 파일을 바꾸지 않으므로, 화면은 마지막 성공 결과를 보여주면서 `forecast_origin`으로 갱신 지연을 표시합니다.

### 6.5 artifact_manifest.json (FM 반입 기록)

```json
{
  "source": "huggingface_hub",
  "repo_id": "amazon/chronos-2",
  "revision": "<40자리 커밋 해시>",
  "local_dir": "model_store/hf/amazon__chronos-2/<커밋 해시>",
  "files": [ { "path": "model.safetensors", "sha256": "<해시>", "bytes": 0 } ]
}
```

`tools/fetch_hf_model.py --repo amazon/chronos-2 --revision <커밋> --model-spec configs/models/hf_chronos2.json`을 실행하면 이 파일을 만들고 model JSON의 `artifact.files`도 함께 갱신합니다.

### 6.6 prep_manifest.json (예정, 전처리 기록)

| 항목 | 내용 |
|---|---|
| `dataset_id`, `preprocess_hash`, `raw_sha256` | 같은 설정·같은 원본이면 같은 결과를 보장하기 위한 식별값 |
| `rows_in`, `rows_out`, `snapped`, `duplicates` | 시각 정리·중복 처리 결과 |
| `gaps_filled`, `long_gaps` | 보간한 결측 수, 보간하지 않은 긴 공백 구간 목록 |
| `outliers` | 시계열별 이상치 처리 수, 기준값(train 구간에서 계산) |
| `resample` | 집계 전후 주기, 유효값 부족으로 NaN이 된 구간 수 |

---

## 7. 검증·누수 방지·품질 게이트

| 단계 | 확인 내용 | 실패 시 |
|---|---|---|
| 설정 검증 (`specs.py`) | 필수 항목, 주기 해석, 컬럼 역할 중복, 분위수 형식, TVT 겹침·길이, 일 단위 미만 시각 표기 | 실행 전 중단, 문제 목록 전부 표시 |
| 모델 준비 (`registry.py`) | 상태 허용, 어댑터 경로, 패키지 버전, 가중치 sha256, horizon ≤ `max_horizon` | 해당 모델만 실패, 다른 모델은 계속 |
| 데이터 자르기 (`data.slice_at`) | 컨텍스트에 예측 시점 이후 데이터가 없는지, 미래 입력에 `known_future` 외 컬럼이 없는지 | 즉시 오류 (누수) |
| 품질 게이트 (`evaluate.py`) | 필수 컬럼, 예측 시각이 예측 구간과 일치, 시계열 누락·초과, NaN·무한대, 분위수 역전 | 해당 시점 결과는 게시하지 않음 |
| 보정 | `non_negative` 목표 변수의 음수 예측 → 0으로 보정 | 보정 건수를 기록 |
| 게시 (`run_job.py`) | 같은 `run_key`로 이미 게시했는지 | 중복 게시 건너뜀 |

---

## 8. 5분 단위 데이터 설정 가이드

5분 단위도 dataset JSON만 바꾸면 실행됩니다. 가짜 모델로 확인한 결과, 시점 12개 × 288스텝과 50분 결측 처리가 정상이었습니다.

```json
"schema":   { "timestamp_column": "ts", "frequency": "5min", "...": "..." },
"forecast": { "horizon": 288, "quantile_levels": [0.1, 0.5, 0.9], "seasonal_period": 288 },
"splits": {
  "train":      { "start": "2025-01-01T00:00", "end": "2025-02-09T23:55" },
  "validation": { "start": "2025-02-10T00:00", "end": "2025-02-16T23:55" },
  "test":       { "start": "2025-02-17T00:00", "end": "2025-02-28T23:55" }
},
"backtest": { "origin_step": 288, "max_context_steps": 8064 }
```

| 항목 | 5분 단위 수치 | 영향·권장 |
|---|---|---|
| 데이터 크기 | 하루 288, 1주 2,016, 1년 105,120 스텝(시계열 하나당) | CPU 학습·백테스트 시간 증가. 백테스트 시점 수를 줄이거나 기간을 나눠 실행 |
| Chronos-2 이력 길이 | 최대 8,192스텝 ≈ 28.4일 | 그보다 오래된 패턴은 반영하지 못함 |
| Chronos-2 예측 길이 | 최대 1,024스텝 ≈ 85.3시간 | 3.5일보다 먼 예측은 한 번에 할 수 없음 |
| 계절성 | 일 주기 288, 주 주기 2,016 | SeasonalNaive는 주기를 하나만 사용 |
| 권장 운영 | 원본은 5분으로 보관 | 수 시간 앞 예측은 5분 그대로, 하루~일주일 앞 예측은 15분이나 1시간으로 집계(15분이면 Chronos-2 이력 약 85일, 최대 예측 약 10.7일) |

---

## 9. 확장 방법

**새 모델 추가**

1. 기존 어댑터로 호출할 수 있으면(예: AutoGluon의 다른 모델) model JSON만 추가합니다. `train.hyperparameters`에 모델 이름을 적고 `status: "candidate"`로 등록합니다.
2. 호출 방식이 다르면(예: Chronos-3, TimesFM) `engine/adapters/`에 `ForecastAdapter`를 상속한 어댑터를 추가합니다. `load()`, `predict()`(필요하면 `fit()`)를 구현하고 표준 예측 형식으로 반환합니다.
3. Hugging Face 모델은 인터넷 가능 PC에서 `fetch_hf_model.py`로 커밋을 고정해 받고, 승인 반입 후 `model_store/hf/`에 둡니다.
4. backtest에서 기준 모델 대비 지표를 확인한 뒤 `status`를 `approved`로 바꿉니다.

**참고**: Chronos-3(chronos-forecasting 3.0, 2026-12-06 공개)는 별도 파이프라인을 쓰므로 어댑터를 새로 만들어야 합니다. 외부 LLM이 필요한 텍스트 조정 기능은 오프라인 환경이라 범위에서 제외합니다.

**새 데이터 추가**: dataset JSON 하나와 job JSON을 추가하면 됩니다. 엔진 코드는 바꾸지 않습니다.

---

## 10. 구현 상태와 남은 과제

| 구분 | 항목 |
|---|---|
| 구현·연결 테스트 완료 (가짜 모델) | 설정 검증, TVT 분할, 누수 차단, backtest 3개 모델 비교, 가중치 변조 감지, train → predict 게시, 중복 게시 방지, 대체 모델 사용, 시간 단위·5분 단위 데이터 |
| 예정 | `preprocess.py`와 `processed/`, 대시보드(Streamlit 또는 Power BI Report Server), 사내 스케줄러 연동, 에이전트 UI(선택), DB 읽기, JSON Schema 파일, Chronos-3·TimesFM 어댑터 |
| 사내 서버에서 확인 필요 | 실제 AutoGluon·Chronos-2 설치와 실행, 처리 시간·메모리, 패키지 버전 확정(`==x.y.z`), 가중치 sha256 기입 |
