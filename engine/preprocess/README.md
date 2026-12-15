# 전처리 계약

`python -m tools.preprocess_dataset --dataset configs/datasets/epf_de.json`으로 독립 실행하거나 `engine.run_job`에서 자동 실행합니다. 데이터셋 JSON에 `preprocess`가 있을 때만 적용합니다. 원본 파일 SHA-256, 데이터셋 스키마·분할, 전처리 설정, 파이프라인 버전으로 캐시 키를 만들고 `processed/<dataset_id>/<key>/data.parquet`과 `prep_manifest.json`을 생성합니다. 재사용 때 정제 파일의 SHA-256을 다시 확인합니다. `runs/.../manifest.json`에도 전처리 경로·해시·품질 수치를 기록합니다.

지원 설정:

```json
"preprocess": {
  "raw_frequency": "5min",
  "timestamp": {"label": "start", "snap_tolerance": "30s"},
  "dedupe": "error",
  "resample": {
    "to": "15min",
    "agg": {"load_kw": "mean", "energy_kwh": "sum", "temperature": "last"},
    "min_valid_ratio": 0.8
  },
  "gaps": {"target": {"method": "ffill", "max_gap_steps": 2}, "long_gap": "keep_nan"},
  "outliers": {"method": "train_mad", "fit_on": "train", "threshold": 6, "action": "mask_model"},
  "covariate_alignment": {"temperature": {"method": "ffill", "max_gap_steps": 2}}
}
```

`resample.agg`에는 모든 target·동적 공변량의 집계 방식을 명시합니다. 원본 라벨이 `start`이면 `[시작, 끝)`, `end`이면 `(시작, 끝]`로 묶고 완료된 구간의 **끝 시각**을 출력 라벨로 씁니다. 집계하지 않으면 원본 시각 라벨을 유지합니다. 누락된 시각을 그리드에 삽입하며, 품질 정책이 `error`면 중단합니다. 중복은 오류·첫 행·마지막 행 중 하나로 처리합니다.

Target 결측은 정제본과 평가용 실측에 그대로 남습니다. `gaps.target=ffill`은 학습 및 각 예측 시점에 이미 알려진 모델 입력에만, 지정한 연속 결측 길이까지 적용합니다. `train_mad` 이상치 기준은 train 구간에서 시계열별로 계산합니다. `mask_model`은 모델 입력에서만 이상치를 가리고 평가용 실측은 보존합니다. `flag`는 표시만 합니다. MAD가 0이면 그 시계열·target의 이상치 판정은 건너뜁니다.

`covariate_alignment`는 `past_only`의 제한된 forward fill만 지원합니다. 미래 확정 공변량은 원점별 발행 시각과 값의 증빙이 데이터에 포함되기 전까지 보간하지 않습니다. 양쪽 값을 사용하는 선형 보간, 전체 기간 통계 기반 이상치, DB 입력, 비고정 길이 주기, rolling MAD는 현재 설정 검증에서 거부합니다. 기존 `preprocess`가 없는 JSON은 이전 로더의 품질 정책을 사용합니다.
