# S3 입력 준비부터 Fargate 추론 결과 확인까지

현재 계산 작업은 데이터셋 JSON의 `train` 구간으로 AutoGluon 모델을 학습하고,
`validation` 구간으로 검증한 뒤, `test` 구간의 모든 예측 시점에서 ML과
제로샷 HF 모델 38개를 비교한다. 새 원본 파일 하나당 데이터셋 JSON 하나를
작성한다. 이 절차는 단일 최신 시점 운영 예측이 아닌 **백테스트 실행**이다.

## 1. 원본과 데이터셋 JSON

기존 `configs/datasets/epf_be.json`을 복사해서 새 데이터셋의 컬럼·시간대·주기·
공변량 역할·train/validation/test 기간·horizon·origin_step·전처리 규칙을
실제 원본에 맞게 고친다. 아래 예시의 경로는 모두 교체한다.

```json
{
  "dataset_id": "my_market",
  "source": {
    "type": "file",
    "format": "parquet",
    "path": "data/my_market/prices.parquet",
    "s3_uri": "s3://PRIVATE-BUCKET/raw/my_market/prices.parquet",
    "sha256": "원본_파일의_64자리_SHA256"
  },
  "schema": {
    "timestamp_column": "timestamp",
    "timezone": "Asia/Seoul",
    "frequency": "h",
    "series_id_columns": ["market"],
    "targets": [{"column": "price", "non_negative": false}],
    "covariates": {"known_future": [], "past_only": [], "static": []}
  },
  "forecast": {
    "horizon": 24,
    "quantile_levels": [0.05, 0.1, 0.33, 0.5, 0.66, 0.9, 0.95],
    "seasonal_period": 168
  },
  "splits": {
    "train": {"start": "2024-01-01T00:00", "end": "2024-12-31T23:00"},
    "validation": {"start": "2025-01-01T00:00", "end": "2025-03-31T23:00"},
    "test": {"start": "2025-04-01T00:00", "end": "2025-06-30T23:00"}
  },
  "backtest": {"origin_step": 24, "max_context_steps": 672}
}
```

예시는 최소 핵심 필드만 보여준다. 실제 설정에는 데이터 품질·전처리 규칙을
추가할 수 있다. `known_future`에는 예측 시점에 이미 발행되어 있던 미래 값만
넣는다. 기존 EPF 설정은 가격 공표 시각과 예보 발행 시각을 완전히 재현하지
못하므로, 새로운 원본은 가능하면 발행 시각을 보존한다.

로컬 원본 파일을 올리는 경우 아래 명령이 SHA-256을 계산하고 JSON에 기록한다.
원본을 먼저 S3에 올리고, 그다음 해시 고정된 JSON을 올린다. 로컬 JSON은
수정하지 않고 S3에 게시할 복사본을 만든다.

```bash
python -m tools.prepare_s3_input \
  --dataset configs/datasets/my_market.json \
  --source /path/to/prices.parquet \
  --source-s3-uri s3://PRIVATE-BUCKET/raw/my_market/prices.parquet \
  --dataset-spec-s3-uri s3://PRIVATE-BUCKET/configs/datasets/my_market.json
```

원본이 이미 S3에 있다면 업로드 당시 계산한 **SHA-256**을 넘겨 JSON만 게시한다.
S3 ETag는 멀티파트 업로드에서 파일 SHA-256과 다를 수 있으므로 대신 쓰지 않는다.

```bash
python -m tools.prepare_s3_input \
  --dataset configs/datasets/my_market.json \
  --source-sha256 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef \
  --source-s3-uri s3://PRIVATE-BUCKET/raw/my_market/prices.parquet \
  --dataset-spec-s3-uri s3://PRIVATE-BUCKET/configs/datasets/my_market.json
```

위 해시 문자열은 실제 파일 해시로 교체해야 한다. 업로드할 때 해시를 저장하지
않았다면 원본을 한 번 내려받아 SHA-256을 계산한다.
실행 컨테이너는 시작할 때 원본을 내려받아 해시를 재검증한다. Parquet/CSV의
컬럼, 시간 범위, 공변량 가용성은 실제 데이터에 맞아야 한다.

## 2. 경로 설정

`configs/deployment/storage.sample.json`을 복사해 `storage.json`을 만들고
`dataset_spec_s3_uri`를 위 JSON 경로로 지정한다. 각 prefix를 비공개 S3
경로로 바꾼 뒤 업로드한다.

```bash
aws s3 cp storage.json s3://PRIVATE-BUCKET/configs/deployment/storage.json
```

`hf_missing_policy`는 기본 `s3_then_hub`다. S3에 가중치가 없으면 모델 JSON에
고정된 Hugging Face 커밋에서 누락 파일만 받고, SHA-256이 일치할 때만 설치한다.
성공한 가중치는 `hf_weights_s3_prefix`에 캐시한다. 이미 있는 파일의 해시가
틀리면 실패한다. 인터넷을 쓸 수 없거나 승인된 모델만 실행해야 한다면
`s3_only`로 바꾸고 사전에 같은 디렉터리 구조로 S3에 반입한다. HF에서
가중치를 받는 것은 **제로샷 추론용 파일 준비**이며 FM 학습은 수행하지 않는다.

사설 서브넷에서 Hub 다운로드를 사용하려면 NAT 등 외부 HTTPS 경로가 필요하다.
S3, ECR, CloudWatch Logs 접근도 작업 네트워크에 준비해야 한다. Hub 인증이
필요한 저장소는 ECS 작업 정의 `containerDefinitions[0].secrets`에 `HF_TOKEN`
Secret ARN을 추가한다. 토큰을 저장소 JSON이나 이미지에 넣지 않는다.

## 3. 작업 시작과 상태 확인

`deploy/ecs-task.sample.json`의 이미지·역할·리전·로그 그룹을 채워 등록한 뒤
`deploy/run.sample.json`을 복사해 서브넷과 보안 그룹을 채운다. 제출 스크립트는
저장소 JSON의 S3 URI를 ECS 컨테이너 환경 변수로 전달한다.

```bash
aws ecs register-task-definition --region ap-northeast-1 --cli-input-json file://ecs-task.json
python deploy/submit_fargate.py --config run.json
python deploy/submit_fargate.py --config run.json --task-arn arn:aws:ecs:REGION:ACCOUNT:task/CLUSTER/TASK_ID
```

상태가 `STOPPED`이고 컨테이너 `exitCode`가 0이면 성공이다. 상세 진행은
`/ecs/ts-benchmark-compute` CloudWatch 로그 그룹에서 확인한다. 모델 학습과
백테스트는 순차 실행되며 새 데이터셋이면 오래 걸릴 수 있다.

## 4. 결과 파일

성공한 실행의 모든 경로는 아래 `OUTPUT.json`에 기록된다. `<run_id>`는
`my_market_YYYYMMDDTHHMMSSZ` 형식이다.

```text
s3://PRIVATE-BUCKET/runs/full38/<run_id>/OUTPUT.json
s3://PRIVATE-BUCKET/runs/full38/<run_id>/combined/forecasts.parquet
s3://PRIVATE-BUCKET/runs/full38/<run_id>/combined/metrics_common.parquet
s3://PRIVATE-BUCKET/runs/full38/<run_id>/combined/manifest.json
s3://PRIVATE-BUCKET/model_store/trained/my_market/
s3://PRIVATE-BUCKET/web_exports/my_market/<run_id>/summary.json
s3://PRIVATE-BUCKET/web_exports/my_market/LATEST.json
```

`forecasts.parquet`는 예측 시점·목표 시점·실측·평균·분위수 값을 담는다.
`metrics_common.parquet`는 미리 계산한 공통 지표다. `LATEST.json`은 모델
38개의 완료 여부를 확인하고 웹 JSON을 업로드한 뒤 마지막에 갱신한다. 웹
EC2는 이 포인터를 읽어 새 결과를 표시한다.

실패한 실행은 `runs_s3_prefix/<run_id>/`에 가능한 로그와 중간 결과를 남기지만
`LATEST.json`은 갱신하지 않는다. 체크포인트 재개는 `resume_train_s3_prefix`와
`ml_weights_s3_prefix`를 함께 지정한 경우에만 지원한다.
