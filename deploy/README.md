# Fargate 연산 이미지와 별도 EC2 웹 묶음

실제 입력 S3 경로 작성, 작업 제출, 산출물 위치는
[INFERENCE_RUNBOOK.md](INFERENCE_RUNBOOK.md)를 따른다.

## 이미지 빌드

저장소 루트에서 x86_64 Linux 이미지로 빌드한다. 이미지에는 코드·네 Python
환경만 포함하며 원본, HF 가중치, 학습 모델, 결과는 포함하지 않는다. CPU용
PyTorch 휠을 먼저 설치해 CUDA 패키지가 이미지에 들어가지 않게 한다.

```bash
docker build --platform linux/amd64 -f deploy/compute.Dockerfile -t ts-benchmark-compute:latest .
docker run --rm --platform linux/amd64 ts-benchmark-compute:latest --help
```

Git 없이 반입할 때는 `python -m tools.package_compute`로
`artifacts/ts_benchmark_compute_context.tar.gz`를 만든다. 압축을 푼
`ts_benchmark_compute/`에서 `docker build -t ts-benchmark-compute:latest .`를
실행하면 된다. 빌드 컨텍스트에도 원본·가중치는 들어가지 않는다.

`requirements/`의 패키지 설치와 Python 3.12 다운로드에는 **빌드 환경의**
패키지·Git 접근이 필요하다. ECR 저장소를 만든 뒤 이미지 태그를 ECR URI로 다시 붙여
`docker push`한다. 로컬 Colima에서 `linux/amd64` 이미지 빌드와 컨테이너의
38개 모델 패키지·어댑터 검사는 통과했다. 실제 ECR 업로드 및 AWS에서의
학습·추론은 별도로 실행해야 한다.
`ecs-task.sample.json`의 계정·리전·이미지·역할·설정 URI를 채우고 ECS 작업
정의로 등록한다. 이 예시는 첫 메모리 측정을 위한 16 vCPU/64GiB 설정이다.
실측 후 줄이거나 늘린다.

## S3 설정 계약

`configs/deployment/storage.sample.json`을 복사해 실제 URI를 적고 비공개
S3에 업로드한다. `dataset_spec_s3_uri`의 데이터셋 JSON 자체에는 기존
`source.s3_uri`, `source.path`, `source.sha256`이 있어야 한다.

- `hf_weights_s3_prefix`: `model_store/hf/` 아래의 **상대 디렉터리 구조**를
  그대로 둔 S3 prefix. `_cov` 모델은 기본형과 가중치를 공유한다.
- `hf_missing_policy`: 기본값 `s3_then_hub`는 S3에 없는 HF 파일만 각 모델
  JSON의 고정된 `repo_id`·커밋에서 다운로드한다. 파일별 SHA-256 검증 후
  성공한 가중치를 `hf_weights_s3_prefix`로 다시 업로드해 다음 작업에 캐시한다.
  외부 접속을 금지할 때는 `s3_only`로 설정하고 가중치를 미리 S3에 올린다.
  기존 파일의 해시가 틀리면 자동 교체하지 않고 실패한다.
- `ml_weights_s3_prefix`: `model_store/trained/` 아래의 상대 구조 그대로.
  학습 후 새 파일을 업로드한다. `resume_train_s3_prefix`가 설정된 경우에는
  시작 때 이 prefix와 학습 실행 기록도 내려받는다.
- `train_runs_s3_prefix`: ML 학습 실행의 `manifest.json`과
  `trained_models.json`을 실행 ID별로 보관한다. 재개할 때 해당 실행 ID의
  prefix를 `resume_train_s3_prefix`에 넣는다.
- `runs_s3_prefix`: 전체 Parquet·manifest·로그를 실행 ID별로 업로드한다.
- `web_exports_s3_prefix`: 지역별 `summary.json`, `months/*.json`과
  `LATEST.json` 게시 포인터를 올린다. 38개 모델의 완료 상태를 확인한 뒤에만
  포인터를 갱신한다.

Fargate 작업 환경 변수 `TSB_STORAGE_CONFIG_S3_URI=s3://.../storage.json`을
지정한다. 같은 URI를 컨테이너 인자 `--config-s3-uri`로 줘도 된다.
`resume_train_s3_prefix`는 이전 **train 실행 디렉터리 내용**
(`manifest.json`, `trained_models.json`)을 가리켜야 한다. 해당 파일 안의
상대 모델 경로와 `ml_weights_s3_prefix`의 파일 경로가 일치해야 한다.

작업에는 두 IAM 역할을 구분한다. **execution role**은 ECR 이미지와 로그,
**task role**은 위 S3 경로에 대한 읽기·쓰기 권한을 갖는다. 사설 서브넷에
인터넷 출구가 없다면 ECR API/DKR·CloudWatch Logs 인터페이스 엔드포인트와
S3 게이트웨이 엔드포인트가 필요하다. `s3_then_hub`에서 실제로 S3에 없는
모델을 Hugging Face에서 받으려면 작업 서브넷에 NAT 등 외부 HTTPS 경로가
있어야 한다. Hub 인증이 필요한 모델은 컨테이너에 `HF_TOKEN`을 Secrets Manager
환경 변수로 전달해야 하며, 토큰을 JSON이나 이미지에 넣지 않는다.

기본 20GiB 임시 저장 공간은 가중치 약 13GiB와 네 Python 환경, 입력·출력에
빠듯하다. 작업 정의에서 예를 들어 **80GiB 이상**을 지정하고 실제 피크를
측정한다. Fargate 임시 저장 공간의 상한은 200GiB다. 모델은 현재 CPU 설정이고
Fargate GPU를 사용하지 않는다. 전체 38개 순차 실행은 오래 걸릴 수 있으므로
처음에는 한 데이터셋으로 메모리·시간을 측정한다.

## EC2 웹 묶음

```bash
python -m tools.package_web
```

`artifacts/ts_benchmark_web.zip`에 React 소스, npm 잠금 파일, 사이트 결과
동기화 스크립트, Nginx 예시가 들어간다. EC2에서 압축을 풀고 안의
`README.md`를 따른다. 웹 서버는 S3의 `web_exports`만 읽는다.

### 운영 경계

현재 `run_all_models`는 네 환경을 **한 작업에서 순차적으로** 실행한다.
실패 시 완성된 로컬 `runs`와 학습 가중치는 S3로 보존하지만, 모델별 재시도와
완전한 중간 체크포인트는 구현되지 않았다. 장시간 전체 재학습의 중단 복구가
중요하면 작업을 ML 학습·ML 테스트·FM 그룹별로 나눠 실행하도록 확장해야 한다.
