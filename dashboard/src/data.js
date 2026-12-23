const monthCache = new Map()
export const ELO_METRIC_WEIGHTS = Object.freeze({ mae: 0.25, rmse: 0.25, smape: 0.25, mase: 0.25 })

export async function getJson(path) {
  const response = await fetch(path)
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`)
  return response.json()
}

export async function loadWindow(datasetId, summary, seriesKey, startDate, endDate) {
  const months = summary.months.filter((month) => month >= startDate.slice(0, 7) && month <= endDate.slice(0, 7))
  const payloads = await Promise.all(months.map((month) => {
    const key = `${summary.runId || summary.dataset.datasetHash}/${datasetId}/${month}`
    if (!monthCache.has(key)) {
      const request = getJson(`/api/data/${datasetId}/months/${month}.json`).catch((error) => {
        monthCache.delete(key)
        throw error
      })
      monthCache.set(key, request)
    }
    return monthCache.get(key)
  }))
  const result = { times: [], actual: [], predictions: Object.fromEntries(summary.models.map((m) => [m.id, []])),
    bands: Object.fromEntries(summary.models.map((m) => [m.id, { p5: [], p33: [], p66: [], p95: [] }])) }
  for (const payload of payloads) {
    const chunk = payload.series[seriesKey]
    if (!chunk) continue
    chunk.times.forEach((timestamp, index) => {
      const day = timestamp.slice(0, 10)
      if (day < startDate || day > endDate) return
      result.times.push(timestamp)
      result.actual.push(chunk.actual[index])
      for (const model of summary.models) {
        result.predictions[model.id].push(chunk.predictions[model.id][index])
        for (const level of ['p5', 'p33', 'p66', 'p95'])
          result.bands[model.id][level].push(chunk.bands?.[model.id]?.[level]?.[index] ?? null)
      }
    })
  }
  return result
}

function eloRatings(summary, startDate, endDate) {
  const count = summary.models.length
  const wins = Array.from({ length: count }, () => new Float64Array(count))
  const meetings = Array.from({ length: count }, () => new Float64Array(count))
  const appearances = new Uint32Array(count)

  // Rank complete forecasts on each metric within the same series/day. A weighted
  // mean of those ranks decides the race; Bradley–Terry turns races into Elo.
  for (const series of summary.series) {
    const maseScale = series.maseScale
    if (!Number.isFinite(maseScale) || maseScale <= 0) continue
    for (let day = 0; day < series.dates.length; day += 1) {
      if (series.dates[day] < startDate || series.dates[day] > endDate) continue
      const expected = series.expected[day]
      if (!expected) continue
      const entrants = []
      for (let model = 0; model < count; model += 1) {
        const stats = series.models[summary.models[model].id]
        if (stats?.n[day] !== expected || ![stats.absSum?.[day], stats.squaredSum?.[day], stats.smapeSum?.[day]].every(Number.isFinite)) continue
        entrants.push({ model, mae: stats.absSum[day] / expected,
          rmse: Math.sqrt(stats.squaredSum[day] / expected), smape: stats.smapeSum[day] / expected,
          mase: stats.absSum[day] / expected / maseScale,
          weightedRank: 0 })
        appearances[model] += 1
      }
      for (const [metric, weight] of Object.entries(ELO_METRIC_WEIGHTS)) {
        const ranked = [...entrants].sort((a, b) => a[metric] - b[metric])
        for (let start = 0; start < ranked.length;) {
          let end = start + 1
          while (end < ranked.length && ranked[end][metric] === ranked[start][metric]) end += 1
          const tiedRank = (start + 1 + end) / 2
          for (let index = start; index < end; index += 1) ranked[index].weightedRank += weight * tiedRank
          start = end
        }
      }
      for (let a = 0; a < entrants.length; a += 1) {
        const { model: i, weightedRank: rankI } = entrants[a]
        for (let b = a + 1; b < entrants.length; b += 1) {
          const { model: j, weightedRank: rankJ } = entrants[b]
          meetings[i][j] += 1
          meetings[j][i] += 1
          const result = rankI < rankJ - 1e-9 ? 1 : rankI > rankJ + 1e-9 ? 0 : 0.5
          wins[i][j] += result
          wins[j][i] += 1 - result
        }
      }
    }
  }

  // Batch Bradley–Terry fit; one virtual draw against a unit-strength opponent
  // keeps ratings finite even for an undefeated model.
  const strength = new Float64Array(count).fill(1)
  for (let iteration = 0; iteration < 300; iteration += 1) {
    const next = new Float64Array(count)
    let change = 0
    for (let i = 0; i < count; i += 1) {
      let totalWins = 0.5
      let denominator = 1 / (strength[i] + 1)
      for (let j = 0; j < count; j += 1) {
        if (i === j || !meetings[i][j]) continue
        totalWins += wins[i][j]
        denominator += meetings[i][j] / (strength[i] + strength[j])
      }
      next[i] = totalWins / denominator
      change = Math.max(change, Math.abs(Math.log(next[i] / strength[i])))
    }
    strength.set(next)
    if (change < 1e-8) break
  }
  const logs = Array.from(strength, (value) => Math.log10(value))
  const center = logs.reduce((a, b) => a + b, 0) / (count || 1)
  return logs.map((value, index) => appearances[index] ? 1000 + 400 * (value - center) : null)
}

export function scoreModels(summary, startIndex, endIndex) {
  if (!summary?.series.length) return []
  const startDate = summary.series[0].dates[startIndex]
  const endDate = summary.series[0].dates[endIndex]
  if (!startDate || !endDate) return []
  const ratings = eloRatings(summary, startDate, endDate)
  return summary.models.map((model, modelIndex) => {
    let absSum = 0, squaredSum = 0, smapeSum = 0, pinballSum = 0, crpsSum = 0
    let maseNumerator = 0, maseObserved = 0
    let hits = 0, observed = 0, expected = 0
    let coverage33Hits = 0, coverage90Hits = 0, coverage33N = 0, coverage90N = 0
    for (const series of summary.series) {
      const first = series.dates.findIndex((date) => date >= startDate)
      if (first < 0 || series.dates[first] > endDate) continue
      let last = first
      while (last + 1 < series.dates.length && series.dates[last + 1] <= endDate) last += 1
      const stats = series.models[model.id]
      const sum = (values) => values ? values.slice(first, last + 1).reduce((a, b) => a + b, 0) : null
      const modelAbs = sum(stats.absSum)
      const modelSquared = sum(stats.squaredSum)
      const modelSmape = sum(stats.smapeSum)
      const modelN = sum(stats.n)
      if (Number.isFinite(series.maseScale) && series.maseScale > 0) {
        maseNumerator += modelAbs / series.maseScale
        maseObserved += modelN
      }
      absSum += modelAbs
      squaredSum += modelSquared || 0
      smapeSum += modelSmape || 0
      pinballSum += sum(stats.pinballSum)
      crpsSum += sum(stats.crpsSum) || 0
      hits += sum(stats.intervalHits)
      if (stats.coverage33Hits) { coverage33Hits += sum(stats.coverage33Hits); coverage33N += modelN }
      if (stats.coverage90Hits) { coverage90Hits += sum(stats.coverage90Hits); coverage90N += modelN }
      observed += modelN
      expected += sum(series.expected)
    }
    const hasSquared = summary.series.every((series) => series.models[model.id].squaredSum)
    const hasSmape = summary.series.every((series) => series.models[model.id].smapeSum)
    const hasCrps = summary.series.every((series) => series.models[model.id].crpsSum)
    return {
      ...model,
      elo: ratings[modelIndex],
      mae: observed ? absSum / observed : null,
      rmse: observed && hasSquared ? Math.sqrt(squaredSum / observed) : null,
      smape: observed && hasSmape ? 100 * smapeSum / observed : null,
      mase: observed && maseObserved === observed ? maseNumerator / observed : null,
      crps: observed && hasCrps ? crpsSum / observed : null,
      pinball: observed ? pinballSum / observed : null,
      intervalCoverage: observed ? hits / observed : null,
      coverage33: coverage33N ? coverage33Hits / coverage33N : null,
      coverage90: coverage90N ? coverage90Hits / coverage90N : null,
      coverageDev33: coverage33N ? Math.abs(coverage33Hits / coverage33N - 0.33) : null,
      coverageDev90: coverage90N ? Math.abs(coverage90Hits / coverage90N - 0.90) : null,
      runCoverage: expected ? observed / expected : null,
      observations: observed,
    }
  }).sort((a, b) => (b.elo ?? -Infinity) - (a.elo ?? -Infinity)
    || (a.mase ?? Infinity) - (b.mase ?? Infinity) || a.id.localeCompare(b.id))
    .map((row, index) => ({ ...row, rank: index + 1 }))
}

export function aggregateModelElo(summaries, datasetIds) {
  if (!datasetIds?.length || datasetIds.some((id) => !summaries[id])) return []
  const byDataset = Object.fromEntries(datasetIds.map((id) => {
    const summary = summaries[id]
    const last = (summary.series[0]?.dates.length || 0) - 1
    return [id, new Map(scoreModels(summary, 0, last).map((row) => [row.id, row.elo]))]
  }))
  const models = new Map(datasetIds.flatMap((id) => summaries[id].models.map((model) => [model.id, model])))
  return [...models.values()].map((model) => {
    const datasetElo = Object.fromEntries(datasetIds.map((id) => [id, byDataset[id].get(model.id) ?? null]))
    const values = Object.values(datasetElo)
    return { ...model, datasetElo, eloSum: values.every(Number.isFinite)
      ? values.reduce((sum, value) => sum + value, 0) : null }
  }).sort((a, b) => (b.eloSum ?? -Infinity) - (a.eloSum ?? -Infinity) || a.id.localeCompare(b.id))
    .map((row, index) => ({ ...row, rank: row.eloSum == null ? null : index + 1 }))
}

export const formatNumber = (value, digits = 2) => value == null ? '—' : Number(value).toFixed(digits)

export function prettyDate(date) {
  if (!date) return '—'
  const [year, month, day] = date.slice(0, 10).split('-')
  return `${year}.${month}.${day}`
}

export function counterpart(modelId, models) {
  const other = modelId.endsWith('_cov') ? modelId.slice(0, -4) : `${modelId}_cov`
  return models.find((model) => model.id === other) || null
}
