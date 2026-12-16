# 시계열 벤치마크 대시보드

React + Vite로 만든 정적 읽기 전용 대시보드입니다.

## 화면 구성

1. **데이터셋 모드**: 데이터셋을 고르고, 테스트 기간 슬라이더로 구간을 정합니다. 그래프에는 해당 데이터셋의 첫 시계열을 표시하고, 순위는 모든 시계열을 집계합니다. 실측값은 굵게, FM 예측은 가는 실선으로, ML/Naive 예측은 가는 점선으로 그립니다. 모든 모델 레이블을 개별로 켜고 끌 수 있습니다.
2. **모델 모드**: 모델 하나를 중심으로 순위, 공변량 사용 여부, 대응 버전과의 차이를 봅니다. 같은 기간 슬라이더와 그래프를 사용합니다.
3. **리더보드**: 선택한 구간에서 시계열별 절대오차 합을 같은 시계열의 SeasonalNaive 절대오차 합으로 나눈 뒤, 시계열 간 산술평균으로 상대 MAE를 계산합니다. 낮을수록 좋습니다. 공변량 사용 여부는 별도 열로 표시하며, MAE, 평균 Pinball loss, 80% 구간 포함률, 실행 커버리지도 표시합니다.

상대 MAE와 시계열별 동등 가중 집계는 [Foretec EnergyBench 방법론](https://energybench.foretec.co/methodology.html#gate-aligned)의 방식을 참고했습니다. [공개 데이터 명세](https://huggingface.co/datasets/ujohn33/foretec-energy-bench)는 기간 내 시계열별 절대오차를 먼저 합산해 기준 모델과 비교합니다. 이 프로젝트의 EPF 데이터는 발행 시각이 없어 **게이트 정렬 벤치마크가 아닌 과거 백테스트**입니다.

## 데이터 계약

Python 익스포터가 병합된 Parquet에서 `public/data/index.json`, `public/data/<dataset>/summary.json`, 월별 예측 JSON을 생성합니다. 일별 오차 합과 관측 수를 미리 계산해 슬라이더가 빠르게 반응합니다. 그래프는 선택 구간이 들어 있는 월별 파일만 읽습니다. 새 데이터셋도 같은 명령으로 추가할 수 있습니다.

현재 게시된 EPF DE 결과는 **이전 lookback 2,048시간**으로 실행한 결과입니다. 데이터셋 JSON은 672시간으로 변경했으며, 새 결과를 보려면 모델 추론을 다시 실행하고 대시보드 데이터를 내보내야 합니다. `index.json`의 `lookbackSteps`는 게시된 실행 결과의 값을 기록합니다.

```bash
cd ts_benchmark/dashboard
npm ci --offline
npm run dev
```

672시간 설정으로 다시 실행한 결과가 준비되면 저장소 루트에서 `python -m tools.export_dashboard --dataset configs/datasets/epf_de.json --run <새 병합 결과 경로>`로 게시 데이터를 갱신합니다. 익스포터는 데이터셋 설정 해시가 다른 과거 결과를 거부합니다.

`npm run build`는 `dist/`에 정적 사이트를 만듭니다. 파운데이션 모델 가중치와 원본 Parquet은 브라우저에 제공되지 않습니다.
