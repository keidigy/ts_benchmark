# AWS 배포와 S3 신규 데이터 실행

## 1. 새 데이터셋 준비

기존 `configs/datasets/epf_be.json`을 복사해 새 ID로 저장하고, 원본 파일에 맞춰
`schema`, `preprocess`, `forecast`, `splits`, `backtest`를 수정한다. 원본은 엔진이
읽을 수 있는 행 단위 CSV 또는 Parquet이어야 한다. 외부 S3 원본은 아래처럼 지정한다.

```json
"source": {
  "type": "file",
  "format": "parquet",
  "path": "data/my_market/prices.parquet",
  "s3_uri": "s3://MY-PRIVATE-BUCKET/raw/my_market/prices.parquet",
  "sha256": "실제_파일의_64자리_sha256"
}
```

`s3_uri`는 다운로드 위치, `path`는 로컬 작업 파일 위치다. S3에 파일을 고정한 뒤
SHA-256을 계산해 기록한다. S3 파일이 바뀌면 설정 해시도 갱신해야 하며, 기존
파일을 조용히 재사용하지 않는다. 작업 서버에는 AWS CLI v2와 해당 객체의
`s3:GetObject` 권한이 필요하다. 장기 액세스 키 대신 EC2 인스턴스 역할 또는
Batch 작업 역할을 사용한다. 원본 데이터와 설정은 같은 스키마·타임존·주기를
가리켜야 한다. 미래 공변량은 원점 당시 알 수 있던 값만 지정한다.

```bash
# 로컬 또는 작업 서버에서 S3 파일을 검증 후 준비
python -m tools.stage_s3_dataset --dataset configs/datasets/my_market.json

# 전처리 결과와 품질 manifest 확인
python -m tools.preprocess_dataset --dataset configs/datasets/my_market.json
```

`tools.run_all_models`와 개별 `engine.run_job`도 `s3_uri`가 있으면 자동으로
원본을 준비한다. 기존 파일의 SHA-256이 일치하면 다시 다운로드하지 않는다.
임시 파일을 받은 뒤 해시가 맞을 때만 교체한다.

## 2. 작업 서버에서 학습·추론

Linux에서 네 Python 환경을 만들어 `requirements/`의 고정 패키지를 설치한다.
환경 경로가 기본 `.venv-*`와 다르면 `TSB_PYTHON_ML`, `TSB_PYTHON_FM`,
`TSB_PYTHON_TIREX`, `TSB_PYTHON_MOIRAI`를 각 Python 실행 파일로 지정한다.
Hugging Face 가중치는 `model_store/hf`에 두고, 고정 리비전과 SHA-256 검사를
통과시킨다. 인터넷 다운로드가 허용되면 실행 시 누락 가중치를 받을 수 있다.
원본과 가중치 S3 버킷은 공개하지 않는다.

```bash
python -m tools.run_all_models --check
python -m tools.run_all_models --run --dataset configs/datasets/my_market.json
```

이 명령은 ML을 데이터셋 JSON의 train/validation 구간으로 학습하고 test 구간을
백테스트한다. FM은 별도 학습 없이 동일한 test 구간의 예측 시점마다 제로샷
추론한다. 네 환경의 결과를 `runs/full38/my_market_<시각>/combined`로 병합한다.
`--check`는 현재 네 환경과 가중치가 준비돼 있어야 통과한다. 새 데이터에서
전체 38개 모델을 실행하기 전에 설정 구간 길이·예측 주기·공변량 가용성을
확인한다. 학습 중단 후에는 `--resume-train-dir`로 완료된 ML 학습을 재사용한다.

## 3. 웹사이트 게시

로컬 또는 결과 파일이 있는 서버에서 아래 명령을 실행한다. `npm ci`는 최초
한 번 필요하다. 새 실행의 `combined` manifest가 데이터셋 JSON과 일치하고
38개 모델이 모두 완료됐을 때만 게시 빌드에 포함된다.

```bash
cd dashboard && npm ci && cd ..
python -m tools.build_deployment --dataset my_market
aws s3 sync dashboard/dist/ s3://MY-SITE-BUCKET/ --dryrun
aws s3 sync dashboard/dist/ s3://MY-SITE-BUCKET/
aws cloudfront create-invalidation --distribution-id MY-DISTRIBUTION --paths '/index.html' '/api/data/*'
```

산출물은 `dashboard/dist/index.html`, `assets/`, `api/data/index.json`,
`api/data/<dataset>/summary.json`, `api/data/<dataset>/months/*.json`이다.
과거 `public/data` 스냅샷은 산출물에서 제거한다. `runId`는 로컬 절대 경로가
아닌 실행 디렉터리 이름으로 내보낸다. 결과 Parquet·원본·가중치는 사이트
버킷으로 복사하지 않는다. 사이트 S3는 공개 차단을 유지하고 CloudFront OAC로
읽도록 구성한다.

## 운영상 남은 작업

- 현재 `run_all_models`는 네 환경을 순차 실행하는 단일 서버 오케스트레이터다.
  AWS Batch의 단계별 재시도와 S3 체크포인트는 별도 작업이다.
- 정적 JSON 게시 중에는 파일이 순서대로 교체된다. 완전한 무중단 원자 전환이
  필요하면 실행 ID별 경로로 올리고 `index.json` 포인터만 마지막에 바꾸는
  프론트 데이터 경로 개편이 필요하다.
- 데이터셋 메타데이터의 `source.path`는 로컬 경로이며, S3 객체는 버킷 정책과
  IAM 역할로 접근을 제한한다. 배포 전 공개 JSON의 메타데이터를 검토한다.
