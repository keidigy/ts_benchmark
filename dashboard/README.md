# 시계열 벤치마크 대시보드

React + Vite 화면과 로컬 Python 읽기 전용 API로 만든 대시보드입니다.

## 화면 구성

1. **데이터셋 모드**: 데이터셋을 고르고, 테스트 기간 슬라이더로 구간을 정합니다. 그래프에는 해당 데이터셋의 첫 시계열을 표시하고, 순위는 모든 시계열을 집계합니다. 실측값은 굵게, FM 예측은 가는 실선으로, ML/Naive 예측은 가는 점선으로 그립니다. 모든 모델 레이블을 개별로 켜고 끌 수 있습니다.
2. **모델 모드**: 모델 하나를 중심으로 순위, 공변량 사용 여부, 대응 버전과의 차이를 봅니다. 같은 기간 슬라이더와 그래프를 사용합니다.
3. **리더보드**: 선택한 구간에서 시계열별 절대오차 합을 같은 시계열의 SeasonalNaive 절대오차 합으로 나눈 뒤, 시계열 간 산술평균으로 상대 MAE를 계산합니다. 낮을수록 좋습니다. 공변량 사용 여부는 별도 열로 표시하며, MAE, 평균 Pinball loss, 80% 구간 포함률, 실행 커버리지도 표시합니다.

상대 MAE와 시계열별 동등 가중 집계는 [Foretec EnergyBench 방법론](https://energybench.foretec.co/methodology.html#gate-aligned)의 방식을 참고했습니다. [공개 데이터 명세](https://huggingface.co/datasets/ujohn33/foretec-energy-bench)는 기간 내 시계열별 절대오차를 먼저 합산해 기준 모델과 비교합니다. 이 프로젝트의 EPF 데이터는 발행 시각이 없어 **게이트 정렬 벤치마크가 아닌 과거 백테스트**입니다.

## 데이터 계약

화면은 `/api/data`에서 데이터셋 목록·요약·월별 예측을 읽습니다. API는 `runs/full38/<dataset>_*/combined`에서 현재 데이터셋 JSON과 해시가 일치하는 최신 완료 결과를 찾고, `manifest.json`과 `forecasts.parquet`을 읽습니다. 최초 요청 때 생성한 JSON은 Git에서 제외된 `runs/dashboard_cache`에 저장합니다. 같은 실행 결과의 다음 요청은 캐시를 사용하며, 새 완료 실행이 생기면 자동으로 새 결과를 선택합니다. 월별 예측만 전송해 그래프 로딩을 줄이고, 일별 오차 합을 캐시해 슬라이더가 빠르게 반응합니다.

현재 EPF 결과는 **lookback 672시간**으로 실행한 38개 모델의 백테스트입니다. 완료된 지역은 페이지를 새로고침하면 데이터셋 선택 메뉴에 자동 표시됩니다.

```bash
cd ts_benchmark/dashboard
npm ci --offline
npm run dev
```

`npm run dev`는 로컬 API와 Vite를 함께 실행합니다. API가 이미 8765 포트에서 실행 중이면 그 프로세스를 사용합니다.

`npm run build`는 프런트엔드만 빌드합니다. 배포 환경에서도 `/api/data`를 제공하는 Python API와 실행 결과 저장소가 필요합니다. 기존 `public/data` 파일은 과거 정적 스냅샷이며 로컬 화면은 사용하지 않습니다. 파운데이션 모델 가중치와 원본 Parquet은 브라우저에 제공되지 않습니다.
