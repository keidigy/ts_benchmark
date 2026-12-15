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

`--check`는 38개 설정의 환경·패키지 버전·어댑터·가중치 해시를 검사한다. `--run`은 23개 ML을 학습 후 저장 모델로 테스트하고, FM을 세 환경에서 테스트한 뒤 결과를 병합한다. 로그와 병합 결과는 `runs/full38/<dataset>_<시각>/`에 남긴다. 모델 하나가 실패하면 해당 실행 기록을 남기고 전체 완료로 표시하지 않는다.

이 환경에서는 FM 설정 15개 전부를 **실제 로컬 가중치**로 샘플 데이터의 첫 예측 시점·시계열에서 추론해 14개 예측 행과 `p10,p50,p90`을 확인했다. ML은 23개 모델명이 설치된 AutoGluon 1.6.1에 등록된 것을 확인했고, DirectTabular는 별도 실제 학습·재로드 스모크를 통과했다. **23개 ML 전체 학습과 EPF의 728개 시점 전체 실행은 아직 수행하지 않았다.** 개별 모델의 전체 실행 성공·속도·정확도는 `--run` 결과로 판정한다.

가중치를 다시 받을 때는 `.venv-fm/bin/python tools/fetch_hf_model.py --repo <모델 JSON의 repo_id> --revision <고정 커밋> --out . --model-spec configs/models/<기본형>.json`을 사용한다. 이 명령이 기본형과 `_cov`형의 해시를 함께 갱신한다. 가중치 제공자의 사용 조건은 모델 JSON과 모델 카드에서 확인한다.
