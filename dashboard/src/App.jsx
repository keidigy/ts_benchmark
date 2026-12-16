import { useEffect, useMemo, useRef, useState } from 'react'
import { counterpart, formatNumber, getJson, loadWindow, prettyDate, scoreModels } from './data.js'

const familyLabel = { FM: '파운데이션', ML: '머신러닝', Naive: '기준 모델' }
const targetLabel = (target) => target === 'price' ? '전기가격' : target

const COLORS = ['#6c91ff', '#f0a95c', '#5bd4b1', '#d98bf4', '#ff7e87', '#77c6ed', '#d0d776', '#a6a5fa', '#f2ba83', '#89d5c6']
const chartWidth = 1000
const chartHeight = 356
const pad = { left: 62, right: 22, top: 23, bottom: 36 }

function modelColor(modelId, models) {
  const base = modelId.replace(/_cov$/, '')
  const bases = [...new Set(models.map((model) => model.id.replace(/_cov$/, '')))]
  return COLORS[bases.indexOf(base) % COLORS.length]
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

function ForecastChart({ data, summary, enabled, showActual, loading }) {
  const [hover, setHover] = useState(null)
  const svgRef = useRef(null)
  const models = summary?.models || []
  const graph = useMemo(() => {
    if (!data?.times?.length) return null
    const indices = sampleIndices(data.actual)
    const active = models.filter((model) => enabled.has(model.id))
    const values = showActual ? [...indices.map((index) => data.actual[index])] : []
    for (const model of active) for (const index of indices) {
      const value = data.predictions[model.id]?.[index]
      if (Number.isFinite(value)) values.push(value)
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
    return { active, indices, min: yMin, max: yMax, x, y, path }
  }, [data, enabled, models, showActual])

  function handleMove(event) {
    if (!data?.times?.length || !svgRef.current) return
    const rect = svgRef.current.getBoundingClientRect()
    const px = ((event.clientX - rect.left) / rect.width) * chartWidth
    const fraction = (px - pad.left) / (chartWidth - pad.left - pad.right)
    setHover(Math.max(0, Math.min(data.times.length - 1, Math.round(fraction * (data.times.length - 1)))))
  }

  return <div className="plot-wrap">
    {loading && <div className="plot-loading">선택한 기간의 예측값을 불러오는 중…</div>}
    {!loading && !graph && <div className="plot-loading">표시할 예측값이 없습니다.</div>}
    {graph && <>
      <svg ref={svgRef} className="forecast-svg" viewBox={`0 0 ${chartWidth} ${chartHeight}`} preserveAspectRatio="none" onPointerMove={handleMove} onPointerLeave={() => setHover(null)} role="img" aria-label="실측값과 모델 예측 시계열 비교">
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
          {graph.active.map((model) => <path key={model.id} d={graph.path(data.predictions[model.id])} fill="none" stroke={modelColor(model.id, models)} strokeWidth="1.5" strokeOpacity=".82" strokeDasharray={model.family === 'FM' ? undefined : '5 4'} strokeLinejoin="round" />)}
          {showActual && <path d={graph.path(data.actual)} fill="none" stroke="#e9f6f3" strokeWidth="3.6" strokeOpacity=".98" strokeLinejoin="round" />}
          {hover !== null && <><line x1={graph.x(hover)} x2={graph.x(hover)} y1={pad.top} y2={chartHeight - pad.bottom} stroke="#d6e6ec" strokeWidth="1" strokeDasharray="4 4" opacity=".7" />{showActual && Number.isFinite(data.actual[hover]) && <circle cx={graph.x(hover)} cy={graph.y(data.actual[hover])} r="5" fill="#f4fffb" stroke="#122d3a" strokeWidth="2" />}</>}
        </g>
      </svg>
      {hover !== null && <div className="plot-tooltip" style={{ left: `${Math.max(13, Math.min(77, graph.x(hover) / chartWidth * 100))}%` }}>
        <strong>{data.times[hover].replace('T', ' ')}</strong>
        {showActual && <span><i className="tooltip-line actual-line" />실측값 <b>{formatNumber(data.actual[hover])}</b></span>}
        {graph.active.slice(0, 6).map((model) => <span key={model.id}><i className="tooltip-line" style={{ background: modelColor(model.id, models) }} />{model.label}<b>{formatNumber(data.predictions[model.id]?.[hover])}</b></span>)}
        {graph.active.length > 6 && <small>외 {graph.active.length - 6}개 모델</small>}
      </div>}
    </>}
  </div>
}

function Leaderboard({ scores, summary, mode, selectedModel, onSelect, familyFilter, setFamilyFilter, search, setSearch }) {
  const visible = scores.filter((row) => (familyFilter === '전체' || row.family === familyFilter) && `${row.label} ${row.id}`.toLowerCase().includes(search.toLowerCase()))
  return <section className="table-card">
    <div className="section-heading table-heading"><div><h2>{mode === 'dataset' ? '모델 리더보드' : '모델 순위 비교'}</h2><p>선택한 테스트 기간의 점수 · 낮은 상대 MAE가 높은 순위</p></div><span className="count-pill">{visible.length} / {scores.length} 모델</span></div>
    <div className="table-toolbar"><div className="segmented small">{['전체', 'FM', 'ML', 'Naive'].map((family) => <button key={family} className={familyFilter === family ? 'active' : ''} onClick={() => setFamilyFilter(family)}>{familyLabel[family] || family}</button>)}</div><label className="search-box"><span>⌕</span><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="모델 검색" /></label></div>
    <div className="table-scroll"><table><thead><tr><th>순위</th><th>모델</th><th>공변량</th><th>상대 MAE ↓</th><th>기준 대비 개선</th><th>MAE</th><th>핀볼 손실</th><th>80% 구간</th><th>실행률</th></tr></thead><tbody>{visible.map((row) => {
      const improvement = (1 - row.relativeMae) * 100
      return <tr key={row.id} className={mode === 'model' && row.id === selectedModel ? 'selected-row' : ''} onClick={() => onSelect(row.id)} tabIndex="0" onKeyDown={(event) => { if (event.key === 'Enter') onSelect(row.id) }}><td><span className={row.rank <= 3 ? 'rank top-rank' : 'rank'}>{String(row.rank).padStart(2, '0')}</span></td><td><div className="model-cell"><span className="model-dot" style={{ background: modelColor(row.id, summary.models) }} /><div><strong>{row.label}</strong><small>{familyLabel[row.family]}</small></div></div></td><td><span className={`covariate-badge ${row.covariates ? 'uses-covariates' : 'no-covariates'}`}>{row.covariates ? '사용' : '미사용'}</span></td><td><strong className="score-number">{formatNumber(row.relativeMae, 3)}×</strong></td><td><div className="improvement"><span className={improvement >= 0 ? 'positive' : 'negative'}>{improvement >= 0 ? '+' : ''}{formatNumber(improvement, 1)}%</span><div className="meter"><div style={{ width: `${Math.max(0, Math.min(100, improvement))}%` }} /></div></div></td><td>{formatNumber(row.mae)}</td><td>{formatNumber(row.pinball)}</td><td>{formatNumber(row.intervalCoverage * 100, 1)}%</td><td>{formatNumber(row.runCoverage * 100, 0)}%</td></tr>
    })}</tbody></table>{visible.length === 0 && <p className="table-empty">검색 조건에 맞는 모델이 없습니다.</p>}</div>
  </section>
}

export default function App() {
  const [catalog, setCatalog] = useState(null)
  const [datasetId, setDatasetId] = useState('')
  const [summary, setSummary] = useState(null)
  const [mode, setMode] = useState('dataset')
  const [seriesKey, setSeriesKey] = useState('')
  const [selectedModel, setSelectedModel] = useState('')
  const [range, setRange] = useState([0, 0])
  const [enabled, setEnabled] = useState(new Set())
  const [showActual, setShowActual] = useState(true)
  const [windowData, setWindowData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [legendSearch, setLegendSearch] = useState('')
  const [familyFilter, setFamilyFilter] = useState('전체')
  const [search, setSearch] = useState('')

  useEffect(() => { getJson('/data/index.json').then((value) => { setCatalog(value); setDatasetId(value.datasets[0]?.id || '') }).catch((e) => setError(e.message)) }, [])
  useEffect(() => {
    if (!datasetId) return
    let active = true
    setError('')
    getJson(`/data/${datasetId}/summary.json`).then((value) => {
      if (!active) return
      setSummary(value)
      setSeriesKey(value.series[0]?.key || '')
      const days = value.series[0]?.dates.length || 0
      const initial = [Math.max(0, days - 14), days - 1]
      setRange(initial)
      const scores = scoreModels(value, ...initial)
      setSelectedModel(scores[0]?.id || '')
      setEnabled(new Set([...scores.slice(0, 5).map((item) => item.id), value.baseline]))
    }).catch((e) => { if (active) setError(e.message) })
    return () => { active = false }
  }, [datasetId])
  const days = summary?.series[0]?.dates || []
  const startDate = days[range[0]] || ''
  const endDate = days[range[1]] || ''
  const scores = useMemo(() => scoreModels(summary, ...range), [summary, range])
  const selected = scores.find((row) => row.id === selectedModel) || scores[0]
  const pair = selected && summary ? counterpart(selected.id, summary.models) : null
  const pairScore = scores.find((row) => row.id === pair?.id)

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
    setDatasetId(id)
  }
  function chooseModel(id) {
    setSelectedModel(id)
    if (mode === 'model') {
      const counterpartId = counterpart(id, summary.models)?.id
      setEnabled(new Set([id, ...(counterpartId ? [counterpartId] : [])]))
    } else setEnabled((current) => new Set(current.has(id) ? [...current].filter((item) => item !== id) : [...current, id]))
  }
  function toggle(id) { setEnabled((current) => new Set(current.has(id) ? [...current].filter((item) => item !== id) : [...current, id])) }
  function setRecent(length) { if (days.length) setRange([Math.max(0, days.length - length), days.length - 1]) }
  function downloadCsv() {
    const rows = [['rank', 'model_id', 'family', 'covariates', 'relative_mae', 'mae', 'mean_pinball', 'interval_coverage', 'run_coverage'], ...scores.map((row) => [row.rank, row.id, row.family, row.covariates, row.relativeMae, row.mae, row.pinball, row.intervalCoverage, row.runCoverage])]
    const blob = new Blob([rows.map((row) => row.join(',')).join('\n')], { type: 'text/csv;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a'); link.href = url; link.download = `${datasetId}_${startDate}_${endDate}_leaderboard.csv`; link.click(); URL.revokeObjectURL(url)
  }
  const legendModels = (summary?.models || []).filter((model) => `${model.label} ${model.id}`.toLowerCase().includes(legendSearch.toLowerCase()))

  return <div className="app-shell">
    <header className="topbar"><div className="brand"><span className="brand-mark"><span /></span><div><strong>TS BENCHMARK</strong></div></div><div className="topbar-right"><span className="live-dot" />백테스트 <span className="version-pill">v1.0</span></div></header>
    <main className="main-container">
      <div className="page-intro"><div><h1>예측을 한눈에, <em>성능은 정확하게.</em></h1><p>같은 테스트 시점에서 {summary?.models.length || '여러'}개 모델의 예측을 비교하고, 선택한 기간의 순위를 확인하세요.</p></div><button className="outline-button export-button" onClick={downloadCsv} disabled={!scores.length}><span>↓</span> CSV 내보내기</button></div>
      {error && <div className="error-banner">데이터를 불러오지 못했습니다: {error}</div>}
      <div className="modebar"><div className="segmented mode-segment"><button className={mode === 'dataset' ? 'active' : ''} onClick={() => switchMode('dataset')}>▦ &nbsp;데이터셋별</button><button className={mode === 'model' ? 'active' : ''} onClick={() => switchMode('model')}>◉ &nbsp;모델별</button></div><div className="modebar-selects"><label>데이터셋<select value={datasetId} onChange={(event) => chooseDataset(event.target.value)}>{catalog?.datasets.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}</select></label>{mode === 'model' && <label>모델<select value={selected?.id || ''} onChange={(event) => chooseModel(event.target.value)}>{scores.map((model) => <option key={model.id} value={model.id}>{model.label}</option>)}</select></label>}<label>시계열<select value={seriesKey} onChange={(event) => setSeriesKey(event.target.value)}>{summary?.series.map((item) => <option key={item.key} value={item.key}>{item.itemId} · {targetLabel(item.target)}</option>)}</select></label></div></div>
      <div className="summary-strip"><div className="summary-item"><span>데이터셋</span><strong>{summary?.dataset.label || '—'}</strong><small>{summary?.series.length || 0}개 시계열 · {summary?.dataset.frequency || '—'} 간격</small></div><div className="summary-item"><span>비교 모델</span><strong>{summary?.models.length || 0}<i>개</i></strong><small>파운데이션 {summary?.models.filter((m) => m.family === 'FM').length || 0} · 머신러닝·기준 {summary?.models.filter((m) => m.family !== 'FM').length || 0}</small></div><div className="summary-item"><span>선택 기간</span><strong>{range[1] - range[0] + 1}<i>일</i></strong><small>전체 테스트 {days.length}일 중</small></div><div className="summary-item highlight"><span>{mode === 'model' ? '선택 모델 순위' : '현재 1위 모델'}</span><strong>{mode === 'model' ? `#${selected?.rank || '—'}` : (scores[0]?.label || '—')}</strong><small>{mode === 'model' ? selected?.label : `상대 MAE ${formatNumber(scores[0]?.relativeMae, 3)}×`}</small></div></div>
      <section className="chart-section"><div className="section-heading chart-heading"><div><h2>실측값과 예측의 흐름</h2><p>{prettyDate(startDate)} — {prettyDate(endDate)} <span className="section-separator">·</span> {summary?.series.find((item) => item.key === seriesKey)?.target ? targetLabel(summary.series.find((item) => item.key === seriesKey).target) : '전기가격'} <span className="section-separator">·</span> 실측은 굵은 선</p></div><div className="chart-key"><span><i className="key-line actual-key" /> 실측</span><span><i className="key-line fm-key" /> 파운데이션</span><span><i className="key-line ml-key" /> 머신러닝 / 기준</span></div></div><div className="chart-layout"><div className="chart-main"><ForecastChart data={windowData} summary={summary} enabled={enabled} showActual={showActual} loading={loading} /><div className="range-panel"><div className="range-top"><div><strong>테스트 기간 탐색</strong><span>{prettyDate(startDate)} <b>→</b> {prettyDate(endDate)}</span></div><div className="quick-ranges">{[[7, '7일'], [14, '14일'], [30, '30일'], [90, '90일'], [days.length, '전체']].map(([length, label]) => <button key={label} className={range[1] - range[0] + 1 === length ? 'active' : ''} onClick={() => setRecent(length)}>{label}</button>)}</div></div><div className="range-inputs"><label><span>시작</span><input aria-label="시작 날짜" type="range" min="0" max={Math.max(0, days.length - 1)} value={range[0]} onChange={(event) => setRange([Math.min(Number(event.target.value), range[1]), range[1]])} /></label><label><span>끝</span><input aria-label="끝 날짜" type="range" min="0" max={Math.max(0, days.length - 1)} value={range[1]} onChange={(event) => setRange([range[0], Math.max(Number(event.target.value), range[0])])} /></label></div></div></div><aside className="legend-panel"><div className="legend-head"><div><strong>모델 표시</strong><span>{enabled.size} / {summary?.models.length || 0} 선택됨</span></div><button onClick={() => setEnabled(new Set(summary?.models.map((item) => item.id) || []))}>전체</button></div><label className="legend-search"><span>⌕</span><input value={legendSearch} onChange={(event) => setLegendSearch(event.target.value)} placeholder="모델 찾기" /></label><label className="legend-row actual-toggle"><input type="checkbox" checked={showActual} onChange={(event) => setShowActual(event.target.checked)} /><span className="legend-swatch actual-swatch" /><span>실측값</span></label><div className="legend-groups">{['FM', 'ML', 'Naive'].map((family) => <div key={family} className="legend-group"><div className="legend-group-title">{family === 'FM' ? '파운데이션 모델' : family === 'ML' ? '머신러닝 모델' : '기준 모델'} <span>{legendModels.filter((model) => model.family === family).length}</span></div>{legendModels.filter((model) => model.family === family).map((model) => <label key={model.id} className="legend-row"><input type="checkbox" checked={enabled.has(model.id)} onChange={() => toggle(model.id)} /><span className={`legend-swatch ${family !== 'FM' ? 'dashed' : ''}`} style={{ color: modelColor(model.id, summary.models) }} /><span title={model.id}>{model.label}</span></label>)}</div>)}</div></aside></div></section>
      {mode === 'model' && selected && <div className="model-focus"><div><h2>{selected.label}</h2><p>{familyLabel[selected.family]} · {selected.covariates ? '미래 공변량 사용' : '공변량 미사용'} · {formatNumber(selected.runCoverage * 100, 0)}% 실행률</p></div><div className="focus-stat"><span>상대 MAE</span><strong>{formatNumber(selected.relativeMae, 3)}×</strong></div><div className="focus-stat"><span>데이터셋 내 순위</span><strong>#{selected.rank}<small> / {scores.length}</small></strong></div><div className="focus-stat"><span>대응 버전</span><strong>{pairScore ? `${formatNumber(pairScore.relativeMae, 3)}×` : '—'}</strong><small>{pair?.label || '해당 없음'}</small></div></div>}
      <Leaderboard scores={scores} summary={summary || { models: [] }} mode={mode} selectedModel={selected?.id} onSelect={chooseModel} familyFilter={familyFilter} setFamilyFilter={setFamilyFilter} search={search} setSearch={setSearch} />
      <div className="method-note"><span>ⓘ</span><p>상대 MAE는 선택 기간의 절대오차 합을 같은 기간 SeasonalNaive 절대오차 합으로 나눈 값입니다. 이 화면은 EPF 과거 백테스트이며, 공변량의 실제 발행 시각을 검증할 수 없습니다. <a href="https://energybench.foretec.co/methodology.html#gate-aligned" target="_blank" rel="noreferrer">참고 방법론 ↗</a></p></div>
    </main>
  </div>
}
