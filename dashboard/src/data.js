const monthCache = new Map()

export async function getJson(path) {
  const response = await fetch(path)
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`)
  return response.json()
}

export async function loadWindow(datasetId, summary, seriesKey, startDate, endDate) {
  const months = summary.months.filter((month) => month >= startDate.slice(0, 7) && month <= endDate.slice(0, 7))
  const payloads = await Promise.all(months.map((month) => {
    const key = `${datasetId}/${month}`
    if (!monthCache.has(key)) {
      const request = getJson(`/api/data/${datasetId}/months/${month}.json`).catch((error) => {
        monthCache.delete(key)
        throw error
      })
      monthCache.set(key, request)
    }
    return monthCache.get(key)
  }))
  const result = { times: [], actual: [], predictions: Object.fromEntries(summary.models.map((m) => [m.id, []])) }
  for (const payload of payloads) {
    const chunk = payload.series[seriesKey]
    if (!chunk) continue
    chunk.times.forEach((timestamp, index) => {
      const day = timestamp.slice(0, 10)
      if (day < startDate || day > endDate) return
      result.times.push(timestamp)
      result.actual.push(chunk.actual[index])
      for (const model of summary.models) result.predictions[model.id].push(chunk.predictions[model.id][index])
    })
  }
  return result
}

export function scoreModels(summary, startIndex, endIndex) {
  if (!summary) return []
  const startDate = summary.series[0]?.dates[startIndex]
  const endDate = summary.series[0]?.dates[endIndex]
  return summary.models.map((model) => {
    const seriesScores = []
    let absSum = 0, pinballSum = 0, hits = 0, observed = 0, expected = 0
    for (const series of summary.series) {
      const first = series.dates.findIndex((date) => date >= startDate)
      if (first < 0 || series.dates[first] > endDate) continue
      let last = first
      while (last + 1 < series.dates.length && series.dates[last + 1] <= endDate) last += 1
      const stats = series.models[model.id]
      const baseline = series.models[summary.baseline]
      const sum = (values) => values.slice(first, last + 1).reduce((a, b) => a + b, 0)
      const modelAbs = sum(stats.absSum)
      const baseAbs = sum(baseline.absSum)
      seriesScores.push(baseAbs > 0 ? modelAbs / baseAbs : null)
      absSum += modelAbs
      pinballSum += sum(stats.pinballSum)
      hits += sum(stats.intervalHits)
      observed += sum(stats.n)
      expected += sum(series.expected)
    }
    const valid = seriesScores.filter((v) => v !== null)
    return {
      ...model,
      relativeMae: valid.length ? valid.reduce((a, b) => a + b, 0) / valid.length : null,
      mae: observed ? absSum / observed : null,
      pinball: observed ? pinballSum / observed : null,
      intervalCoverage: observed ? hits / observed : null,
      runCoverage: expected ? observed / expected : null,
      observations: observed,
    }
  }).sort((a, b) => (a.relativeMae ?? Infinity) - (b.relativeMae ?? Infinity) || a.id.localeCompare(b.id))
    .map((row, index) => ({ ...row, rank: index + 1 }))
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
