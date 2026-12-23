import { useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { aggregateModelElo, counterpart, ELO_METRIC_WEIGHTS, formatNumber, getJson, loadWindow, prettyDate, scoreModels } from './data.js'

const familyLabel = { FM: '파운데이션', ML: '머신러닝', Naive: '기준 모델' }
const COLORS = ['#6c91ff', '#f0a95c', '#5bd4b1', '#d98bf4', '#ff7e87', '#77c6ed', '#d0d776', '#a6a5fa', '#f2ba83', '#89d5c6']
const initialChartWidth = 1000
const initialChartHeight = 356
const pad = { left: 62, right: 22, top: 23, bottom: 36 }

const metricHelp = {
  rank: { title: '순위', description: '선택한 테스트 기간의 Elo 점수가 높은 순서입니다.', formula: '순위 = Elo 내림차순 (동점이면 상대 MAE 오름차순)' },
  aggregateRank: { title: '전체 순위', description: '모든 데이터셋의 전체 테스트 기간 Elo 합계로 매긴 순위입니다.', formula: '순위 = 데이터셋별 Elo 합계 내림차순', note: '한 데이터셋이라도 해당 모델의 Elo가 없으면 합계와 순위를 표시하지 않습니다.' },
  model: { title: '모델', description: '예측을 생성한 모델과 모델 계열입니다.', formula: '파운데이션 / 머신러닝 / 기준 모델' },
  covariates: { title: '공변량', description: '예측 시점까지의 이력과 예측 구간의 사전 발행 예보값을 사용하는 버전인지 표시합니다. EPF에서는 미래 가격 실측값을 입력하지 않습니다.', formula: '사용 = 사전 발행된 미래 수요·발전 예보 공변량 사용', note: 'EPF 배포 파일에는 예보별 발행 시각이 없어 실제 예측 시점에 값이 확보됐는지는 검증할 수 없습니다.' },
  parameterCount: { title: '파라미터 수', description: '파운데이션 모델의 로컬 safetensors 가중치 파일에 저장된 텐서 원소 수입니다. 같은 모델의 공변량 사용·미사용 버전은 가중치를 공유합니다.', formula: '파라미터 수 = Σ(각 가중치 텐서의 shape 차원 크기 곱)', note: '화면에는 백만(M) 단위로 반올림하며, 값이 없으면 —로 표시합니다. 머신러닝 모델은 표시하지 않습니다.' },
  trainingData: { title: 'FM 학습 기준', description: '공식 학습 데이터 종료일이 명시된 경우 그 날짜를 표시합니다. 없으면 벤치마크에 고정된 공식 모델 가중치의 마지막 업로드일을 대용값으로 표시합니다.', formula: '명시 날짜: 공식 학습 데이터 cutoff · (E): 고정된 버전의 가중치 파일 최종 업로드일', note: '(E)는 추정 표시이며 실제 학습 데이터 종료일을 뜻하지 않습니다. 업로드일만으로 벤치마크 데이터와의 중복 여부를 판정할 수 없습니다.' },
  elo: { title: 'Elo', description: '각 시계열·날짜에서 완전한 예측을 한 모델을 일별 MAE·RMSE·sMAPE로 각각 순위 매깁니다. 세 순위의 가중 평균이 낮은 모델이 쌍별 대결에서 이깁니다.', formula: `일별 종합 순위 = MAE 순위 × ${ELO_METRIC_WEIGHTS.mae * 100}% + RMSE 순위 × ${ELO_METRIC_WEIGHTS.rmse * 100}% + sMAPE 순위 × ${ELO_METRIC_WEIGHTS.smape * 100}%; Elo = 1000 + 400 × log₁₀(Bradley–Terry 강도 / 강도의 기하평균)`, note: '동률은 순위와 승점을 반씩 나눕니다. 점수가 무한대로 치우치지 않도록 평균 상대와 가상 무승부 1회를 더합니다.' },
  eloSum: { title: 'Elo 합계', description: '각 데이터셋의 전체 테스트 기간에서 별도로 계산한 Elo를 모두 더한 값입니다. 높을수록 상위입니다.', formula: 'Elo 합계 = Σ(데이터셋별 Elo)', note: '모델별 표는 그래프의 기간 슬라이더와 별개로 각 데이터셋 전체 테스트 기간을 사용합니다.' },
  mae: { title: 'MAE · 평균 절대오차', description: '전체 유효 예측의 평균 오차 크기입니다. 낮을수록 좋습니다.', formula: 'MAE = Σ|실측값 − 예측 중앙값(p50)| / 유효 예측 수' },
  relativeMae: { title: '상대 MAE', description: '각 시계열의 MAE를 SeasonalNaive와 비교한 뒤 시계열 간 평균을 냅니다. 1보다 작으면 기준 모델보다 좋습니다.', formula: '상대 MAE = 시계열별 (모델 절대오차 합 / 기준 절대오차 합)의 평균' },
  rmse: { title: 'RMSE · 평균 제곱근 오차', description: '큰 오차에 더 민감한 지표입니다. 낮을수록 좋습니다.', formula: 'RMSE = √[Σ(실측값 − 예측 중앙값)² / 유효 예측 수]' },
  relativeRmse: { title: '상대 RMSE', description: '시계열별 모델 RMSE를 SeasonalNaive RMSE로 나눈 뒤 평균합니다.', formula: '상대 RMSE = 시계열별 (모델 RMSE / 기준 RMSE)의 평균' },
  smape: { title: 'sMAPE · 대칭 평균 절대 백분율 오차', description: '실측값과 예측값의 크기를 함께 분모에 둔 백분율 오차입니다. 낮을수록 좋습니다.', formula: 'sMAPE = 평균[200 × |실측값 − 예측 중앙값| / (|실측값| + |예측 중앙값|)]', note: '두 값이 모두 0이면 해당 예측의 오차를 0%로 계산합니다.' },
  relativeSmape: { title: '상대 sMAPE', description: '시계열별 sMAPE를 SeasonalNaive와 비교한 뒤 평균합니다.', formula: '상대 sMAPE = 시계열별 (모델 sMAPE / 기준 sMAPE)의 평균' },
  improvement: { title: '기준 대비 개선', description: 'SeasonalNaive 대비 상대 MAE가 얼마나 줄었는지 나타냅니다. 클수록 좋습니다.', formula: '개선율 = (1 − 상대 MAE) × 100%' },
  pinball: { title: '핀볼 손실', description: '분위수 예측이 실측값을 얼마나 잘 맞추는지 나타냅니다. 낮을수록 좋습니다.', formula: 'Lq = max[q(y − ŷq), (q − 1)(y − ŷq)]; 설정된 모든 분위수 손실의 평균' },
  interval: { title: '80% 구간 포함률', description: '실측값이 예측 p10과 p90 사이에 들어간 비율입니다. 명목 구간은 80%입니다.', formula: '포함률 = p10 ≤ 실측값 ≤ p90인 유효 예측 수 / 유효 예측 수 × 100%' },
  coverageDev33: { title: 'Coverage dev 33', description: 'p33~p66 구간의 실제 포함률과 이상적인 33% 사이의 절대 차이입니다. 낮을수록 좋습니다.', formula: '|100 × 구간 포함 수 / 유효 예측 수 − 33| %p', note: '셀의 보조 수치는 실제 구간 포함률입니다.' },
  coverageDev90: { title: 'Coverage dev 90', description: 'p05~p95 구간의 실제 포함률과 이상적인 90% 사이의 절대 차이입니다. 낮을수록 좋습니다.', formula: '|100 × 구간 포함 수 / 유효 예측 수 − 90| %p', note: '셀의 보조 수치는 실제 구간 포함률입니다.' },
  coverage: { title: '실행률', description: '선택 기간에 필요한 예측 중 실제로 결과가 있는 비율입니다.', formula: '실행률 = 유효 예측 수 / 예상 예측 수 × 100%' },
}

function MetricHeader({ name, label }) {
  const [position, setPosition] = useState(null)
  const help = metricHelp[name]
  function show(event) {
    const rect = event.currentTarget.getBoundingClientRect()
    const below = rect.bottom + 210 < window.innerHeight
    setPosition({ left: Math.max(12, Math.min(window.innerWidth - 332, rect.left)),
      top: below ? rect.bottom + 8 : Math.max(8, rect.top - 210) })
  }
  return <th><button type="button" className="metric-heading" onPointerEnter={show} onPointerLeave={() => setPosition(null)} onFocus={show} onBlur={() => setPosition(null)} aria-label={`${help.title} 계산 설명`} aria-describedby={position ? `metric-tip-${name}` : undefined}>{label}<span aria-hidden="true">ⓘ</span></button>{position && createPortal(<div id={`metric-tip-${name}`} className="metric-tooltip" role="tooltip" style={position}><strong>{help.title}</strong><p>{help.description}</p><code>{help.formula}</code>{help.note && <small>{help.note}</small>}</div>, document.body)}</th>
}

function modelColor(modelId, models) {
  const base = modelId.replace(/_cov$/, '')
  const bases = [...new Set(models.map((model) => model.id.replace(/_cov$/, '')))]
  return COLORS[bases.indexOf(base) % COLORS.length]
}

function formatParameterCount(value) {
  return value == null ? '—' : `${(value / 1_000_000).toFixed(1)}M`
}

function formatTrainingDate(value) {
  return value?.through ? `${value.through}${value.estimated ? ' (E)' : ''}` : '미공개'
}

function sampleIndices(values, limit = 850) {
  if (values.length <= limit) return values.map((_, index) => index)
  const bucket = Math.ceil(values.length / (limit / 2))
  const selected = new Set([0, values.length - 1])
  for (let start = 0; start < values.length; start += bucket) {
    let low = start, high = start
    for (let i = start + 1; i < Math.min(start + bucket, values.length); i += 1) {
      if (values[i] < values[low]) low = i
      if (values[i] > values[high]) high = i
    }
    selected.add(low)
    selected.add(high)
  }
  return [...selected].sort((a, b) => a - b)
}

function ForecastChart({ data, summary, enabled, showActual, intervalView, loading, onSelectRange }) {
  const [hover, setHover] = useState(null)
  const [drag, setDrag] = useState(null)
  const [size, setSize] = useState({ width: initialChartWidth, height: initialChartHeight })
  const plotRef = useRef(null)
  const svgRef = useRef(null)
  const chartWidth = size.width
  const chartHeight = size.height
  useEffect(() => {
    const element = plotRef.current
    if (!element) return
    const observer = new ResizeObserver(() => {
      const width = Math.round(element.clientWidth)
      const height = Math.round(element.clientHeight)
      if (width > 0 && height > 0) setSize((current) => current.width === width && current.height === height ? current : { width, height })
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  const models = summary?.models || []
  const graph = useMemo(() => {
    if (!data?.times?.length) return null
    const indices = sampleIndices(data.actual)
    const active = models.filter((model) => enabled.has(model.id))
    const values = showActual ? [...indices.map((index) => data.actual[index])] : []
    for (const model of active) for (const index of indices) {
      const value = data.predictions[model.id]?.[index]
      if (Number.isFinite(value)) values.push(value)
      if (intervalView !== 'p50') {
        const [lower, upper] = intervalView === '33' ? ['p33', 'p66'] : ['p5', 'p95']
        for (const bound of [lower, upper]) {
          const endpoint = data.bands?.[model.id]?.[bound]?.[index]
          if (Number.isFinite(endpoint)) values.push(endpoint)
        }
      }
    }
    if (!values.length) values.push(...indices.map((index) => data.actual[index]))
    const min = Math.min(...values), max = Math.max(...values)
    const span = Math.max(12, max - min)
    const yMin = min - span * 0.09, yMax = max + span * 0.09
    const x = (index) => pad.left + (index / Math.max(1, data.times.length - 1)) * (chartWidth - pad.left - pad.right)
    const y = (value) => pad.top + ((yMax - value) / (yMax - yMin)) * (chartHeight - pad.top - pad.bottom)
    const path = (array = []) => indices.map((index, n) => {
      const value = array[index]
      if (!Number.isFinite(value)) return ''
      return `${n === 0 || !Number.isFinite(array[indices[n - 1]]) ? 'M' : 'L'}${x(index).toFixed(1)},${y(value).toFixed(1)}`
    }).filter(Boolean).join(' ')
    const bandPath = (lower = [], upper = []) => {
      const segments = []
      let segment = []
      for (const index of indices) {
        if (Number.isFinite(lower[index]) && Number.isFinite(upper[index])) segment.push(index)
        else if (segment.length) { segments.push(segment); segment = [] }
      }
      if (segment.length) segments.push(segment)
      return segments.filter((points) => points.length > 1).map((points) => [
        ...points.map((index, n) => `${n ? 'L' : 'M'}${x(index).toFixed(1)},${y(upper[index]).toFixed(1)}`),
        ...[...points].reverse().map((index) => `L${x(index).toFixed(1)},${y(lower[index]).toFixed(1)}`), 'Z',
      ].join(' ')).join(' ')
    }
    return { active, indices, min: yMin, max: yMax, x, y, path, bandPath }
  }, [data, enabled, models, showActual, intervalView, chartWidth, chartHeight])

  function pointerX(event) {
    const rect = svgRef.current.getBoundingClientRect()
    const px = ((event.clientX - rect.left) / rect.width) * chartWidth
    return Math.max(pad.left, Math.min(chartWidth - pad.right, px))
  }

  function handleMove(event) {
    if (!data?.times?.length || !svgRef.current) return
    const px = pointerX(event)
    const fraction = (px - pad.left) / (chartWidth - pad.left - pad.right)
    setHover(Math.max(0, Math.min(data.times.length - 1, Math.round(fraction * (data.times.length - 1)))))
    if (drag) setDrag((current) => current && { ...current, end: px })
  }

  function finishDrag(event) {
    if (!drag || !data?.times?.length) return
    const end = pointerX(event)
    setHover(null)
    if (Math.abs(end - drag.start) >= 6) {
      const indexAt = (x) => Math.max(0, Math.min(data.times.length - 1,
        Math.round(((x - pad.left) / (chartWidth - pad.left - pad.right)) * (data.times.length - 1))))
      onSelectRange(data.times[indexAt(Math.min(drag.start, end))].slice(0, 10),
        data.times[indexAt(Math.max(drag.start, end))].slice(0, 10))
    }
    setDrag(null)
  }

  return <div className="plot-wrap" ref={plotRef}>
    {loading && <div className="plot-loading">선택한 기간의 예측값을 불러오는 중…</div>}
    {!loading && !graph && <div className="plot-loading">표시할 예측값이 없습니다.</div>}
    {graph && <>
      <svg ref={svgRef} className="forecast-svg" viewBox={`0 0 ${chartWidth} ${chartHeight}`} preserveAspectRatio="none" onPointerDown={(event) => { if (data?.times?.length) { event.preventDefault(); const x = pointerX(event); event.currentTarget.setPointerCapture(event.pointerId); setDrag({ start: x, end: x }) } }} onPointerMove={handleMove} onPointerUp={finishDrag} onPointerCancel={() => setDrag(null)} onPointerLeave={() => { if (!drag) setHover(null) }} role="img" aria-label="실측값과 모델 예측 시계열 비교. 그래프를 드래그해 기간을 선택할 수 있습니다.">
        <defs>
          <linearGradient id="actual-glow" x1="0" x2="0" y1="0" y2="1"><stop offset="0%" stopColor="#a7e8e1" stopOpacity=".18" /><stop offset="100%" stopColor="#a7e8e1" stopOpacity="0" /></linearGradient>
          <clipPath id="plot-clip"><rect x={pad.left} y={pad.top} width={chartWidth - pad.left - pad.right} height={chartHeight - pad.top - pad.bottom} /></clipPath>
        </defs>
        {[0, 1, 2, 3, 4].map((tick) => {
          const value = graph.max - ((graph.max - graph.min) * tick / 4)
          const y = graph.y(value)
          return <g key={tick}><line x1={pad.left} x2={chartWidth - pad.right} y1={y} y2={y} className="grid-line" /><text x={pad.left - 12} y={y + 4} textAnchor="end" className="axis-label">{Math.round(value)}</text></g>
        })}
        {[0, 1, 2, 3, 4].map((tick) => {
          const index = Math.round((data.times.length - 1) * tick / 4)
          return <text key={tick} x={graph.x(index)} y={chartHeight - 9} textAnchor={tick === 0 ? 'start' : tick === 4 ? 'end' : 'middle'} className="axis-label">{prettyDate(data.times[index])}</text>
        })}
        <g clipPath="url(#plot-clip)">
          {intervalView !== 'p50' && graph.active.map((model) => {
            const band = data.bands?.[model.id]
            if (!band) return null
            const [lower, upper] = intervalView === '33' ? [band.p33, band.p66] : [band.p5, band.p95]
            return <path key={`${model.id}-band`} d={graph.bandPath(lower, upper)} fill={modelColor(model.id, models)} fillOpacity=".13" stroke="none" />
          })}
          {graph.active.map((model) => <path key={model.id} d={graph.path(data.predictions[model.id])} fill="none" stroke={modelColor(model.id, models)} strokeWidth="1.5" strokeOpacity=".82" strokeDasharray={model.family === 'FM' ? undefined : '5 4'} strokeLinejoin="round" />)}
          {showActual && <path d={graph.path(data.actual)} fill="none" stroke="#e9f6f3" strokeWidth="3.6" strokeOpacity=".98" strokeLinejoin="round" />}
          {hover !== null && data.times[hover] && <><line x1={graph.x(hover)} x2={graph.x(hover)} y1={pad.top} y2={chartHeight - pad.bottom} stroke="#d6e6ec" strokeWidth="1" strokeDasharray="4 4" opacity=".7" />{showActual && Number.isFinite(data.actual[hover]) && <circle cx={graph.x(hover)} cy={graph.y(data.actual[hover])} r="5" fill="#f4fffb" stroke="#122d3a" strokeWidth="2" />}</>}
          {drag && <rect x={Math.min(drag.start, drag.end)} y={pad.top} width={Math.abs(drag.end - drag.start)} height={chartHeight - pad.top - pad.bottom} fill="#a8e8d4" fillOpacity=".24" stroke="#b5ffdc" strokeWidth="1.5" />}
        </g>
      </svg>
      {hover !== null && data.times[hover] && !drag && <div className="plot-tooltip" style={{ left: `${Math.max(13, Math.min(77, graph.x(hover) / chartWidth * 100))}%` }}>
        <strong>{data.times[hover].replace('T', ' ')}</strong>
        {showActual && <span><i className="tooltip-line actual-line" />실측값 <b>{formatNumber(data.actual[hover])}</b></span>}
        {graph.active.slice(0, 6).map((model) => <span key={model.id}><i className="tooltip-line" style={{ background: modelColor(model.id, models) }} />{model.label}<b>{intervalView === 'p50' ? formatNumber(data.predictions[model.id]?.[hover]) : `${formatNumber(data.bands?.[model.id]?.[intervalView === '33' ? 'p33' : 'p5']?.[hover])}–${formatNumber(data.bands?.[model.id]?.[intervalView === '33' ? 'p66' : 'p95']?.[hover])}`}</b></span>)}
        {graph.active.length > 6 && <small>외 {graph.active.length - 6}개 모델</small>}
      </div>}
    </>}
  </div>
}

function Leaderboard({ scores, summary, mode, datasets, loading, loadError, selectedModel, onSelect, familyFilter, setFamilyFilter, search, setSearch }) {
  const visible = scores.filter((row) => (familyFilter === '전체' || row.family === familyFilter) && `${row.label} ${row.id}`.toLowerCase().includes(search.toLowerCase()))
  if (mode === 'model') return <section className="table-card">
    <div className="section-heading table-heading"><div><h2>모델 순위 비교</h2><p>각 데이터셋 전체 테스트 기간 Elo의 합계 · 높을수록 상위</p></div><span className="count-pill">{visible.length} / {scores.length} 모델</span></div>
    <div className="table-toolbar"><div className="segmented small">{['전체', 'FM', 'ML', 'Naive'].map((family) => <button key={family} className={familyFilter === family ? 'active' : ''} onClick={() => setFamilyFilter(family)}>{familyLabel[family] || family}</button>)}</div><label className="search-box"><span>⌕</span><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="모델 검색" /></label></div>
    <div className="table-scroll model-comparison-scroll"><table><thead><tr>
      <MetricHeader name="aggregateRank" label="순위" /><MetricHeader name="model" label="모델" /><MetricHeader name="covariates" label="공변량" /><MetricHeader name="parameterCount" label="파라미터 수" /><MetricHeader name="trainingData" label="FM 학습 기준" /><MetricHeader name="eloSum" label="Elo 합계 ↓" />
      {datasets.map((dataset) => <MetricHeader key={dataset.id} name="elo" label={`${dataset.label} Elo`} />)}
    </tr></thead><tbody>{visible.map((row) => <tr key={row.id} className={row.id === selectedModel ? 'selected-row' : ''} onClick={() => onSelect(row.id)} tabIndex="0" onKeyDown={(event) => { if (event.key === 'Enter') onSelect(row.id) }}>
      <td><span className={row.rank != null && row.rank <= 3 ? 'rank top-rank' : 'rank'}>{row.rank == null ? '—' : String(row.rank).padStart(2, '0')}</span></td>
      <td><div className="model-cell"><span className="model-dot" style={{ background: modelColor(row.id, summary.models) }} /><div><strong>{row.label}</strong><small>{familyLabel[row.family]}</small></div></div></td>
      <td><span className={`covariate-badge ${row.covariates ? 'uses-covariates' : 'no-covariates'}`}>{row.covariates ? '사용' : '미사용'}</span></td>
      <td title={row.parameterCount == null ? undefined : `${row.parameterCount.toLocaleString('ko-KR')}개`}>{row.family === 'FM' ? formatParameterCount(row.parameterCount) : '—'}</td>
      <td title={row.trainingData?.note || undefined}>{row.family === 'FM' ? <a className="training-source" href={row.trainingData?.source || undefined} target="_blank" rel="noreferrer" onClick={(event) => event.stopPropagation()}>{formatTrainingDate(row.trainingData)}</a> : '—'}</td>
      <td><strong className="score-number">{formatNumber(row.eloSum, 0)}</strong></td>
      {datasets.map((dataset) => <td key={dataset.id}>{formatNumber(row.datasetElo[dataset.id], 0)}</td>)}
    </tr>)}</tbody></table>
      {loading && <p className="table-empty">전체 데이터셋 Elo를 불러오는 중입니다.</p>}
      {!loading && loadError && <p className="table-empty">전체 Elo를 불러오지 못했습니다: {loadError}</p>}
      {!loading && !loadError && visible.length === 0 && <p className="table-empty">검색 조건에 맞는 모델이 없습니다.</p>}
    </div>
  </section>
  return <section className="table-card">
    <div className="section-heading table-heading"><div><h2>{mode === 'dataset' ? '모델 리더보드' : '모델 순위 비교'}</h2><p>일별 MAE·RMSE·sMAPE 가중 순위 대결로 계산한 Elo · 높을수록 상위</p></div><span className="count-pill">{visible.length} / {scores.length} 모델</span></div>
    <div className="table-toolbar"><div className="segmented small">{['전체', 'FM', 'ML', 'Naive'].map((family) => <button key={family} className={familyFilter === family ? 'active' : ''} onClick={() => setFamilyFilter(family)}>{familyLabel[family] || family}</button>)}</div><label className="search-box"><span>⌕</span><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="모델 검색" /></label></div>
    <div className="table-scroll"><table><thead><tr>
      <MetricHeader name="rank" label="순위" /><MetricHeader name="model" label="모델" /><MetricHeader name="covariates" label="공변량" /><MetricHeader name="parameterCount" label="파라미터 수" /><MetricHeader name="trainingData" label="FM 학습 기준" /><MetricHeader name="elo" label="Elo ↑" /><MetricHeader name="mae" label="MAE" /><MetricHeader name="relativeMae" label="상대 MAE" /><MetricHeader name="rmse" label="RMSE" /><MetricHeader name="relativeRmse" label="상대 RMSE" /><MetricHeader name="smape" label="sMAPE" /><MetricHeader name="relativeSmape" label="상대 sMAPE" /><MetricHeader name="improvement" label="기준 대비 개선" /><MetricHeader name="pinball" label="핀볼 손실" /><MetricHeader name="interval" label="80% 구간" /><MetricHeader name="coverageDev33" label="Coverage dev 33 ↓" /><MetricHeader name="coverageDev90" label="Coverage dev 90 ↓" /><MetricHeader name="coverage" label="실행률" />
    </tr></thead><tbody>{visible.map((row) => {
      const improvement = row.relativeMae == null ? null : (1 - row.relativeMae) * 100
      return <tr key={row.id} className={mode === 'model' && row.id === selectedModel ? 'selected-row' : ''} onClick={() => onSelect(row.id)} tabIndex="0" onKeyDown={(event) => { if (event.key === 'Enter') onSelect(row.id) }}>
        <td><span className={row.rank <= 3 ? 'rank top-rank' : 'rank'}>{String(row.rank).padStart(2, '0')}</span></td>
        <td><div className="model-cell"><span className="model-dot" style={{ background: modelColor(row.id, summary.models) }} /><div><strong>{row.label}</strong><small>{familyLabel[row.family]}</small></div></div></td>
        <td><span className={`covariate-badge ${row.covariates ? 'uses-covariates' : 'no-covariates'}`}>{row.covariates ? '사용' : '미사용'}</span></td>
        <td title={row.parameterCount == null ? undefined : `${row.parameterCount.toLocaleString('ko-KR')}개`}>{row.family === 'FM' ? formatParameterCount(row.parameterCount) : '—'}</td>
        <td title={row.trainingData?.note || undefined}>{row.family === 'FM' ? <a className="training-source" href={row.trainingData?.source || undefined} target="_blank" rel="noreferrer" onClick={(event) => event.stopPropagation()}>{formatTrainingDate(row.trainingData)}</a> : '—'}</td>
        <td><strong className="score-number">{formatNumber(row.elo, 0)}</strong></td>
        <td>{formatNumber(row.mae)}</td><td>{row.relativeMae == null ? '—' : `${formatNumber(row.relativeMae, 3)}×`}</td>
        <td>{formatNumber(row.rmse)}</td><td>{row.relativeRmse == null ? '—' : `${formatNumber(row.relativeRmse, 3)}×`}</td>
        <td>{row.smape == null ? '—' : `${formatNumber(row.smape, 1)}%`}</td><td>{row.relativeSmape == null ? '—' : `${formatNumber(row.relativeSmape, 3)}×`}</td>
        <td><div className="improvement"><span className={improvement >= 0 ? 'positive' : 'negative'}>{improvement == null ? '—' : `${improvement >= 0 ? '+' : ''}${formatNumber(improvement, 1)}%`}</span><div className="meter"><div style={{ width: `${Math.max(0, Math.min(100, improvement || 0))}%` }} /></div></div></td>
        <td>{formatNumber(row.pinball)}</td><td>{row.intervalCoverage == null ? '—' : `${formatNumber(row.intervalCoverage * 100, 1)}%`}</td>
        <td title={row.coverage33 == null ? undefined : `실제 포함률 ${formatNumber(row.coverage33 * 100, 1)}%`}>{row.coverageDev33 == null ? '—' : `${formatNumber(row.coverageDev33 * 100, 1)}%p`}</td>
        <td title={row.coverage90 == null ? undefined : `실제 포함률 ${formatNumber(row.coverage90 * 100, 1)}%`}>{row.coverageDev90 == null ? '—' : `${formatNumber(row.coverageDev90 * 100, 1)}%p`}</td>
        <td>{row.runCoverage == null ? '—' : `${formatNumber(row.runCoverage * 100, 0)}%`}</td>
      </tr>
    })}</tbody></table>{visible.length === 0 && <p className="table-empty">검색 조건에 맞는 모델이 없습니다.</p>}</div>
  </section>
}

function RangeSlider({ range, max, onChange }) {
  const activeDrag = useRef(null)
  const last = Math.max(0, max)
  const start = last ? (range[0] / last) * 100 : 0
  const end = last ? (range[1] / last) * 100 : 100
  function setThumb(thumb, value) {
    const next = Math.max(0, Math.min(last, value))
    onChange((current) => thumb === 'start'
      ? [Math.min(next, current[1]), current[1]]
      : [current[0], Math.max(next, current[0])])
  }
  function valueAt(event) {
    const rect = event.currentTarget.getBoundingClientRect()
    return last ? Math.round(Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)) * last) : 0
  }
  function startDrag(event) {
    event.preventDefault()
    const value = valueAt(event)
    const targetThumb = event.target.closest('[data-thumb]')?.dataset.thumb
    if (!targetThumb && event.target.closest('.dual-range-selected')) {
      activeDrag.current = { kind: 'window', anchor: value, initial: range }
      event.currentTarget.setPointerCapture(event.pointerId)
      return
    }
    const nearest = value <= range[0] ? 'start' : value >= range[1] ? 'end'
      : value - range[0] <= range[1] - value ? 'start' : 'end'
    activeDrag.current = { kind: targetThumb || nearest }
    event.currentTarget.setPointerCapture(event.pointerId)
    setThumb(activeDrag.current.kind, value)
  }
  function moveDrag(event) {
    const drag = activeDrag.current
    if (!drag) return
    const value = valueAt(event)
    if (drag.kind === 'window') {
      const offset = Math.max(-drag.initial[0], Math.min(last - drag.initial[1], value - drag.anchor))
      onChange([drag.initial[0] + offset, drag.initial[1] + offset])
    } else setThumb(drag.kind, value)
  }
  function handleKey(event, thumb) {
    const value = range[thumb === 'start' ? 0 : 1]
    const next = event.key === 'ArrowLeft' || event.key === 'ArrowDown' ? value - 1
      : event.key === 'ArrowRight' || event.key === 'ArrowUp' ? value + 1
        : event.key === 'Home' ? 0 : event.key === 'End' ? last : null
    if (next !== null) { event.preventDefault(); setThumb(thumb, next) }
  }
  return <div className="dual-range" style={{ '--range-start': `${start}%`, '--range-end': `${end}%` }} onPointerDown={startDrag} onPointerMove={moveDrag} onPointerUp={(event) => { moveDrag(event); activeDrag.current = null }} onPointerCancel={() => { activeDrag.current = null }}>
    <div className="dual-range-track" /><div className="dual-range-selected" />
    <div className="dual-range-thumb" data-thumb="start" role="slider" tabIndex="0" aria-label="기간 시작" aria-valuemin="0" aria-valuemax={range[1]} aria-valuenow={range[0]} onKeyDown={(event) => handleKey(event, 'start')} style={{ left: `${start}%` }} />
    <div className="dual-range-thumb" data-thumb="end" role="slider" tabIndex="0" aria-label="기간 끝" aria-valuemin={range[0]} aria-valuemax={last} aria-valuenow={range[1]} onKeyDown={(event) => handleKey(event, 'end')} style={{ left: `${end}%` }} />
  </div>
}

export default function App() {
  const [catalog, setCatalog] = useState(null)
  const [datasetId, setDatasetId] = useState('')
  const [summary, setSummary] = useState(null)
  const [modelSummaries, setModelSummaries] = useState({})
  const [modelLoading, setModelLoading] = useState(false)
  const [modelError, setModelError] = useState('')
  const [mode, setMode] = useState('dataset')
  const [selectedModel, setSelectedModel] = useState('')
  const [range, setRange] = useState([0, 0])
  const [enabled, setEnabled] = useState(new Set())
  const [showActual, setShowActual] = useState(true)
  const [intervalView, setIntervalView] = useState('p50')
  const [windowData, setWindowData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [legendSearch, setLegendSearch] = useState('')
  const [familyFilter, setFamilyFilter] = useState('전체')
  const [search, setSearch] = useState('')

  useEffect(() => { getJson('/api/data/index.json').then((value) => { setCatalog(value); setDatasetId(value.datasets[0]?.id || '') }).catch((e) => setError(e.message)) }, [])
  useEffect(() => {
    if (mode !== 'model') return
    let active = true
    setModelLoading(true)
    async function refreshModelScores() {
      try {
        const nextCatalog = await getJson('/api/data/index.json')
        const entries = await Promise.all(nextCatalog.datasets.map(async ({ id }) =>
          [id, await getJson(`/api/data/${id}/summary.json`)]))
        if (!active) return
        setCatalog(nextCatalog)
        setModelSummaries(Object.fromEntries(entries))
        setModelError('')
      } catch (cause) {
        if (active) setModelError(cause.message)
      } finally {
        if (active) setModelLoading(false)
      }
    }
    refreshModelScores()
    const timer = setInterval(refreshModelScores, 60_000)
    return () => { active = false; clearInterval(timer) }
  }, [mode])
  useEffect(() => {
    if (!datasetId) return
    let active = true
    setError('')
    getJson(`/api/data/${datasetId}/summary.json`).then((value) => {
      if (!active) return
      setSummary(value)
      const days = value.series[0]?.dates.length || 0
      const initial = [0, Math.max(0, days - 1)]
      setRange(initial)
      const scores = scoreModels(value, ...initial)
      if (mode === 'model') {
        const id = selectedModel || scores[0]?.id
        const pairId = id ? counterpart(id, value.models)?.id : null
        setEnabled(new Set([id, pairId].filter(Boolean)))
      } else {
        setSelectedModel(scores[0]?.id || '')
        setEnabled(new Set([...scores.slice(0, 5).map((item) => item.id), value.baseline]))
      }
    }).catch((e) => { if (active) setError(e.message) })
    return () => { active = false }
  }, [datasetId])
  const days = summary?.series[0]?.dates || []
  const chartSeries = summary?.series[0]
  const seriesKey = chartSeries?.key || ''
  const publishedLookback = catalog?.datasets.find((item) => item.id === datasetId)?.lookbackSteps
  const startDate = days[range[0]] || ''
  const endDate = days[range[1]] || ''
  const scores = useMemo(() => scoreModels(summary, ...range), [summary, range])
  const modelDatasetIds = catalog?.datasets.map((item) => item.id) || []
  const modelScores = useMemo(() => aggregateModelElo(modelSummaries, modelDatasetIds), [modelSummaries, catalog])
  const displayedScores = mode === 'model' ? modelScores : scores
  const selected = displayedScores.find((row) => row.id === selectedModel) || displayedScores[0]
  const pair = selected && summary ? counterpart(selected.id, summary.models) : null
  const pairScore = displayedScores.find((row) => row.id === pair?.id)

  useEffect(() => {
    if (!summary || summary.dataset.id !== datasetId || !seriesKey || !startDate || !endDate) return
    let active = true
    setLoading(true)
    setError('')
    loadWindow(datasetId, summary, seriesKey, startDate, endDate).then((value) => { if (active) { setWindowData(value); setLoading(false) } }).catch((e) => { if (active) { setWindowData(null); setError(e.message); setLoading(false) } })
    return () => { active = false }
  }, [datasetId, summary, seriesKey, startDate, endDate])

  function switchMode(next) {
    setMode(next)
    if (next === 'model' && selected) setEnabled(new Set([selected.id, ...(pair ? [pair.id] : [])]))
    if (next === 'dataset' && summary) setEnabled(new Set([...scores.slice(0, 5).map((item) => item.id), summary.baseline]))
  }
  function chooseDataset(id) {
    setSummary(null)
    setWindowData(null)
    setError('')
    setIntervalView('p50')
    setDatasetId(id)
  }
  function chooseModel(id) {
    setSelectedModel(id)
    if (mode === 'model') {
      const counterpartId = counterpart(id, summary?.models || [])?.id
      setEnabled(new Set([id, ...(counterpartId ? [counterpartId] : [])]))
    } else setEnabled((current) => new Set(current.has(id) ? [...current].filter((item) => item !== id) : [...current, id]))
  }
  function toggle(id) { setEnabled((current) => new Set(current.has(id) ? [...current].filter((item) => item !== id) : [...current, id])) }
  function setRecent(length) { if (days.length) setRange([Math.max(0, days.length - length), days.length - 1]) }
  function zoomToDates(first, last) {
    const start = days.findIndex((day) => day >= first)
    const end = days.findLastIndex((day) => day <= last)
    if (start >= 0 && end >= start) setRange([start, end])
  }
  function downloadCsv() {
    const rows = mode === 'model'
      ? [['rank', 'model_id', 'family', 'covariates', 'parameter_count', 'fm_training_reference_date', 'elo_sum', ...modelDatasetIds.map((id) => `${id}_elo`)],
        ...modelScores.map((row) => [row.rank, row.id, row.family, row.covariates, row.parameterCount, row.family === 'FM' ? formatTrainingDate(row.trainingData) : '', row.eloSum, ...modelDatasetIds.map((id) => row.datasetElo[id])])]
      : [['rank', 'model_id', 'family', 'covariates', 'parameter_count', 'fm_training_reference_date', 'elo', 'mae', 'relative_mae', 'rmse', 'relative_rmse', 'smape_percent', 'relative_smape', 'mean_pinball', 'interval_coverage', 'coverage_33', 'coverage_dev_33', 'coverage_90', 'coverage_dev_90', 'run_coverage'], ...scores.map((row) => [row.rank, row.id, row.family, row.covariates, row.parameterCount, row.family === 'FM' ? formatTrainingDate(row.trainingData) : '', row.elo, row.mae, row.relativeMae, row.rmse, row.relativeRmse, row.smape, row.relativeSmape, row.pinball, row.intervalCoverage, row.coverage33, row.coverageDev33, row.coverage90, row.coverageDev90, row.runCoverage])]
    const blob = new Blob([rows.map((row) => row.join(',')).join('\n')], { type: 'text/csv;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a'); link.href = url; link.download = mode === 'model' ? 'all_datasets_elo_leaderboard.csv' : `${datasetId}_${startDate}_${endDate}_leaderboard.csv`; link.click(); URL.revokeObjectURL(url)
  }
  const legendModels = (summary?.models || []).filter((model) => `${model.label} ${model.id}`.toLowerCase().includes(legendSearch.toLowerCase()))

  return <div className="app-shell">
    <header className="topbar"><div className="brand"><span className="brand-mark"><span /></span><div><strong>TS BENCHMARK</strong></div></div><div className="topbar-right"><span className="live-dot" />백테스트 <span className="version-pill">v1.0</span></div></header>
    <main className="main-container">
      <div className="page-intro"><div><h1>예측을 한눈에, <em>성능은 정확하게.</em></h1><p>{mode === 'model' ? '데이터셋별 Elo와 전체 합산 순위를 비교하세요.' : `같은 테스트 시점에서 ${summary?.models.length || '여러'}개 모델의 예측을 비교하고, 선택한 기간의 순위를 확인하세요.`}</p></div><button className="outline-button export-button" onClick={downloadCsv} disabled={!displayedScores.length}><span>↓</span> CSV 내보내기</button></div>
      {error && <div className="error-banner">데이터를 불러오지 못했습니다: {error}</div>}
      <div className="modebar"><div className="segmented mode-segment"><button className={mode === 'dataset' ? 'active' : ''} onClick={() => switchMode('dataset')}>▦ &nbsp;데이터셋별</button><button className={mode === 'model' ? 'active' : ''} onClick={() => switchMode('model')}>◉ &nbsp;모델별</button></div><div className="modebar-selects"><label>{mode === 'model' ? '그래프 데이터셋' : '데이터셋'}<select value={datasetId} onChange={(event) => chooseDataset(event.target.value)}>{catalog?.datasets.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}</select></label>{mode === 'model' && <label>모델<select value={selected?.id || ''} onChange={(event) => chooseModel(event.target.value)}>{modelScores.map((model) => <option key={model.id} value={model.id}>{model.label}</option>)}</select></label>}</div></div>
      <div className="summary-strip compact"><div className="summary-item"><span>비교 모델</span><strong>{mode === 'model' ? modelScores.length : summary?.models.length || 0}<i>개</i></strong><small>파운데이션 {mode === 'model' ? modelScores.filter((m) => m.family === 'FM').length : summary?.models.filter((m) => m.family === 'FM').length || 0} · 머신러닝·기준 {mode === 'model' ? modelScores.filter((m) => m.family !== 'FM').length : summary?.models.filter((m) => m.family !== 'FM').length || 0}</small></div><div className="summary-item highlight"><span>{mode === 'model' ? '선택 모델 전체 순위' : '현재 1위 모델'}</span><strong>{mode === 'model' ? `#${selected?.rank || '—'}` : (scores[0]?.label || '—')}</strong><small>{mode === 'model' ? `${selected?.label || '—'} · Elo 합계 ${formatNumber(selected?.eloSum, 0)}` : `Elo ${formatNumber(scores[0]?.elo, 0)}`}</small></div></div>
      <section className="chart-section"><div className="section-heading chart-heading"><div><h2>{summary?.dataset.label || '데이터셋'}</h2><p>{prettyDate(startDate)} — {prettyDate(endDate)}</p></div><div className="chart-controls"><div className="chart-key"><span><i className="key-line actual-key" /> 실측</span><span><i className="key-line fm-key" /> 파운데이션</span><span><i className="key-line ml-key" /> 머신러닝 / 기준</span></div><label className="band-select">예측 표시<select value={summary?.availableBands?.includes(intervalView) ? intervalView : "p50"} onChange={(event) => setIntervalView(event.target.value)}><option value="p50">P50</option><option value="33" disabled={!summary?.availableBands?.includes("33")}>P33–66</option><option value="90" disabled={!summary?.availableBands?.includes("90")}>P05–95</option></select></label></div></div><div className="chart-layout"><div className="chart-main"><ForecastChart data={windowData} summary={summary} enabled={enabled} showActual={showActual} intervalView={summary?.availableBands?.includes(intervalView) ? intervalView : "p50"} loading={loading} onSelectRange={zoomToDates} /><div className="range-panel"><div className="range-top"><div><strong>테스트 기간 탐색</strong><span>{prettyDate(startDate)} <b>→</b> {prettyDate(endDate)}</span></div><div className="quick-ranges">{[[7, '7일'], [14, '14일'], [30, '30일'], [90, '90일'], [days.length, '전체']].map(([length, label]) => <button key={label} className={range[1] - range[0] + 1 === length ? 'active' : ''} onClick={() => setRecent(length)}>{label}</button>)}</div></div><RangeSlider range={range} max={days.length - 1} onChange={setRange} /></div></div><aside className="legend-panel"><div className="legend-head"><div><strong>모델 표시</strong><span>{enabled.size} / {summary?.models.length || 0} 선택됨</span></div><button onClick={() => setEnabled(new Set(summary?.models.map((item) => item.id) || []))}>전체</button></div><label className="legend-search"><span>⌕</span><input value={legendSearch} onChange={(event) => setLegendSearch(event.target.value)} placeholder="모델 찾기" /></label><label className="legend-row actual-toggle"><input type="checkbox" checked={showActual} onChange={(event) => setShowActual(event.target.checked)} /><span className="legend-swatch actual-swatch" /><span>실측값</span></label><div className="legend-groups">{['FM', 'ML', 'Naive'].map((family) => <div key={family} className="legend-group"><div className="legend-group-title">{family === 'FM' ? '파운데이션 모델' : family === 'ML' ? '머신러닝 모델' : '기준 모델'} <span>{legendModels.filter((model) => model.family === family).length}</span></div>{legendModels.filter((model) => model.family === family).map((model) => <label key={model.id} className="legend-row"><input type="checkbox" checked={enabled.has(model.id)} onChange={() => toggle(model.id)} /><span className={`legend-swatch ${family !== 'FM' ? 'dashed' : ''}`} style={{ color: modelColor(model.id, summary.models) }} /><span title={model.id}>{model.label}</span></label>)}</div>)}</div></aside></div></section>
      {mode === 'model' && selected && <div className="model-focus"><div><h2>{selected.label}</h2><p>{familyLabel[selected.family]} · {selected.covariates ? '미래 공변량 사용' : '공변량 미사용'} · {modelDatasetIds.length}개 데이터셋 전체 테스트 기간</p></div><div className="focus-stat"><span>Elo 합계</span><strong>{formatNumber(selected.eloSum, 0)}</strong></div><div className="focus-stat"><span>전체 순위</span><strong>#{selected.rank || '—'}<small> / {modelScores.length}</small></strong></div><div className="focus-stat"><span>대응 버전 Elo 합계</span><strong>{pairScore ? formatNumber(pairScore.eloSum, 0) : '—'}</strong><small>{pair?.label || '해당 없음'}</small></div></div>}
      <Leaderboard scores={displayedScores} summary={summary || { models: modelScores }} mode={mode} datasets={catalog?.datasets || []} loading={modelLoading} loadError={modelError} selectedModel={selected?.id} onSelect={chooseModel} familyFilter={familyFilter} setFamilyFilter={setFamilyFilter} search={search} setSearch={setSearch} />
      <div className="method-note"><span>ⓘ</span><p>{mode === 'model' ? '모델별 표는 각 데이터셋의 전체 테스트 기간 Elo를 합산해 순위를 매깁니다. 위 그래프의 기간 슬라이더는 표의 점수에 영향을 주지 않습니다. ' : '데이터셋별 표는 그래프에서 선택한 기간으로 점수와 순위를 계산합니다. '}Elo는 시계열·날짜별 MAE {ELO_METRIC_WEIGHTS.mae * 100}%·RMSE {ELO_METRIC_WEIGHTS.rmse * 100}%·sMAPE {ELO_METRIC_WEIGHTS.smape * 100}% 가중 순위 대결을 Bradley–Terry 모형으로 적합합니다. 이 화면은 과거 백테스트이며, 공변량의 실제 발행 시각을 검증할 수 없습니다. {publishedLookback && `게시된 결과의 과거 입력 상한은 ${publishedLookback.toLocaleString('ko-KR')}${summary?.dataset.frequency === 'h' ? '시간' : summary?.dataset.frequency === 'D' ? '일' : '스텝'}입니다.`} <a href="https://energybench.foretec.co/methodology.html#gate-aligned" target="_blank" rel="noreferrer">참고 방법론 ↗</a></p></div>
    </main>
  </div>
}
