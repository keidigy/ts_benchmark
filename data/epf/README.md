# EPF 전기가격 데이터

`configs/datasets/epf_{be,de,fr,np,pjm}.json`이 이 폴더의 정규화된 Parquet을 가리킵니다. 각 파일은 52,416개 시간값을 가진 시장별 단일 시계열로, `timestamp`, `market`, `price`, 시장별 하루 전 예보 2개 컬럼을 담습니다. `source/`는 AutoGluon/FEV 배포본의 원본 sequence Parquet이고, 상위 폴더의 `epf_*.parquet`은 엔진에서 읽기 위한 긴 형식 변환본입니다. 원본과 변환본의 SHA-256은 [manifest.json](manifest.json)에 기록했습니다.

변환 후 값 보존과 데이터 품질 점검 결과는 [QUALITY_AUDIT.md](QUALITY_AUDIT.md)에 있습니다.

## 가져오기

```bash
python tools/fetch_epf_data.py
```

스크립트는 `autogluon/fev_datasets`의 고정 커밋 `721e58aad9b2d524327f3b8ec5a6b938d00da24f`에서 5개 파일을 받고, 코드에 고정한 원본 SHA-256을 검사합니다. 이미 받은 원본이 있으면 다시 내려받지 않고 해시를 확인합니다. 원 자료는 [Zenodo EPF 벤치마크](https://zenodo.org/records/4624805)이며, 원 논문의 [EPFtoolbox](https://github.com/jeslago/epftoolbox)와 [FEV 배포본](https://huggingface.co/datasets/autogluon/fev_datasets)에서 출처를 확인할 수 있습니다. 원본 배포처에는 라이선스가 `other-open`으로 표기되어 있어 데이터 파일은 Git 저장소에 넣지 않았습니다.

## 시각과 예측 가용성

- `timestamp`는 실제 UTC 시점이 아니라 원 벤치마크의 **전력 인도 시간 현지 벽시계 라벨**입니다. DST 전환일도 하루 24행이 되도록 상류에서 보정했습니다. `schema.timezone`은 벤치마크 라벨의 고정 표준시 오프셋을 표현하며 실제 여름철 UTC 변환에 쓰지 않습니다.
- 외생변수는 다음 날의 수요·발전 **예보**이므로 24시간 day-ahead 목적에는 `known_future`입니다. 배포 파일에는 개별 예보의 발행 시각(`issued_at`)이 없습니다. 24시간을 넘는 시점이나 임의의 발행 시각에는 이 값을 미래 확정값으로 취급하지 않습니다.
- 특히 `engine.data.test_origins()`가 만드는 전날 23:00은 경매 전 예측 발행 시각을 재현하지 않습니다. 시장가격 공표 시각도 데이터에 없으므로 현 엔진의 백테스트는 연구 논문의 시장 예측 평가와 동등하지 않습니다. 실제 EPF 평가를 하려면 발행 시점과 target의 이용 가능 시각을 명시적으로 모델링해야 합니다.
- `train`과 `test`는 원 논문의 마지막 104주 평가 구간을 유지했습니다. `validation` 직전 42주는 이 프로젝트의 고정 분할이며 원 논문의 일별 재학습 실험과는 다릅니다.

가격은 BE, DE, FR, PJM에서 음수가 존재합니다. 모든 JSON의 `non_negative`는 `false`입니다. 실제 파일에는 결측값, 중복 시각, 시간 격자 이탈이 없었습니다.

벤치마크 JSON의 `preprocess`는 이미 시간 단위로 정규화된 데이터에 대해 시각 격자·중복·결측을 확인하고 정제본 및 품질 기록을 생성합니다. `python -m tools.preprocess_dataset --dataset configs/datasets/epf_de.json`으로 확인할 수 있습니다.
