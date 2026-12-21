# 38개 모델 실행 준비

등록된 모델은 AutoGluon ML 23개와 Hugging Face 제로샷 FM 15개다. FM 설정 15개는 고정 커밋의 가중치 8종을 기본형과 공변량형이 공유한다. 가중치 파일은 Git에 넣지 않고 `model_store/hf/`에 보관한다. 모델 JSON에 실제 파일 SHA-256을 기록했으며 실행 전마다 확인한다.

## 로컬 환경

| 환경 | 대상 | 설치 |
|---|---|---|
| `.venv-ml` (Python 3.13) | AutoGluon ML 23개 | `uv pip install --python .venv-ml/bin/python -r requirements/ml.txt` |
| `.venv-fm` (Python 3.13) | Chronos-2/3, t0-gamma, Timestral, TimesFM-3, Toto 2.0 | `uv pip install --python .venv-fm/bin/python -r requirements/fm-general.txt` |
| `.venv-fm-tirex` (Homebrew Python 3.13) | TiRex-2 기본형·공변량형 | `uv pip install --python .venv-fm-tirex/bin/python -r requirements/fm-tirex.txt` |
| `.venv-fm-moirai` (Python 3.12) | Moirai-2 | `uv pip install --python .venv-fm-moirai/bin/python -r requirements/fm-moirai.txt` |

Moirai-2의 `uni2ts==2.0.0`은 PyTorch `<2.5`를 요구하여 다른 FM과 분리한다. Anaconda 기반 환경에서는 TiRex-2가 중복 OpenMP 런타임 오류로 종료되어 Homebrew Python 기반 환경으로 분리했다. Timestral은 PyPI 패키지가 없어 공식 Git 저장소의 고정 커밋을 설치한다.

## 검사·실행

```bash
.venv-ml/bin/python -m tools.run_all_models --check
.venv-fm/bin/python -m tools.smoke_fm hf_timesfm3_cov
.venv-fm-tirex/bin/python -m tools.smoke_fm hf_tirex2_cov
.venv-fm-moirai/bin/python -m tools.smoke_fm hf_moirai2

# 실제 EPF DE의 train·validation 학습과 전체 test 백테스트. CPU에서 장시간 실행된다.
.venv-ml/bin/python -m tools.run_all_models --run --dataset configs/datasets/epf_de.json
```

`--check`는 다운로드 없이 38개 설정의 환경·패키지 버전·어댑터·가중치 해시를 검사한다. `--run`은 누락된 Hugging Face 파일만 모델 JSON에 고정된 커밋에서 자동 다운로드해 SHA-256을 확인한 뒤, 23개 ML을 학습·테스트하고 FM을 세 환경에서 테스트해 결과를 병합한다. 실제 추론 프로세스는 계속 오프라인 모드로 로컬 파일만 읽는다. 기존 파일의 해시가 다르면 자동으로 덮어쓰지 않고 실패한다. 인터넷 없는 환경에서는 `--no-auto-fetch`를 사용한다. 로그와 병합 결과는 `runs/full38/<dataset>_<시각>/`에 남긴다. 모델 하나가 실패하면 해당 실행 기록을 남기고 전체 완료로 표시하지 않는다.

이 환경에서는 FM 설정 15개 전부를 **실제 로컬 가중치**로 샘플 데이터의 첫 예측 시점·시계열에서 추론해 14개 예측 행과 `p10,p50,p90`을 확인했다. 전체 실행 결과와 진행 상태는 `runs/full38/`의 실행 폴더를 확인한다.

가중치를 다시 받을 때는 `.venv-fm/bin/python tools/fetch_hf_model.py --repo <모델 JSON의 repo_id> --revision <고정 커밋> --out . --model-spec configs/models/<기본형>.json`을 사용한다. 이 명령이 기본형과 `_cov`형의 해시를 함께 갱신한다. 가중치 제공자의 사용 조건은 모델 JSON과 모델 카드에서 확인한다.

## Chronos-3 mini → small 교체

현재 38개 등록 모델에는 `hf_chronos3_small`과 `hf_chronos3_small_cov`가 들어간다. 두 설정은 `amazon/chronos-3-small`의 고정 커밋 가중치(155,645,134개 저장 원소)를 공유한다. 이전 mini 설정은 `configs/archive/models/`에 보관해 과거 결과의 출처를 유지한다. 이전 ML·나머지 FM의 같은 데이터·같은 예측 원점 결과를 재사용해 다섯 EPF 지역만 갱신하려면 다음을 실행한다.

```bash
.venv-ml/bin/python -m tools.refresh_chronos3_small
```

도구는 small 두 버전을 전체 test 원점에서 추론하고 이전 mini 두 모델을 병합에서 제외한다. 데이터 해시와 원점 목록이 다르면 병합하지 않는다. 개별 지역은 `--datasets epf_be`처럼 지정한다. 진행 로그는 `runs/chronos3_small/<실행 시각>/<데이터셋>/`에 남고 완료 결과는 새 `runs/full38/<데이터셋>_<실행 시각>/combined/`에 저장된다.
