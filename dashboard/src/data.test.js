import assert from 'node:assert/strict'
import test from 'node:test'
import { aggregateModelElo, scoreModels } from './data.js'

test('MASE uses each series train scale and pools valid forecast errors', () => {
  const summary = {
    baseline: 'naive', models: [{ id: 'naive' }, { id: 'model' }],
    series: [
      { dates: ['2025-01-01', '2025-01-02'], expected: [1, 1], maseScale: 1, models: {
        naive: { absSum: [1, 9], pinballSum: [1, 9], intervalHits: [1, 1], n: [1, 1] },
        model: { absSum: [1, 1], pinballSum: [1, 1], intervalHits: [1, 1], n: [1, 1] },
      } },
      { dates: ['2025-01-01', '2025-01-02'], expected: [1, 1], maseScale: 2, models: {
        naive: { absSum: [2, 2], pinballSum: [2, 2], intervalHits: [1, 1], n: [1, 1] },
        model: { absSum: [1, 1], pinballSum: [1, 1], intervalHits: [1, 1], n: [1, 1] },
      } },
    ],
  }
  const scores = scoreModels(summary, 0, 1)
  assert.equal(scores[0].id, 'model')
  assert.equal(scores[0].mase, (2 / 1 + 2 / 2) / 4)
  assert.equal(scores[0].rank, 1)
  assert.equal(scores[0].mae, 1)
  assert.equal(scores[0].runCoverage, 1)
})

test('Elo uses daily wins while RMSE and sMAPE use selected-period errors', () => {
  const summary = {
    baseline: 'naive', models: [{ id: 'naive' }, { id: 'model' }],
    series: [{
      dates: ['2025-01-01', '2025-01-02', '2025-01-03'], expected: [1, 1, 1], maseScale: 2,
      models: {
        naive: { absSum: [2, 2, 2], squaredSum: [4, 4, 4], smapeSum: [0.2, 0.2, 0.2], pinballSum: [0, 0, 0], intervalHits: [0, 0, 0], n: [1, 1, 1] },
        model: { absSum: [1, 1, 100], squaredSum: [1, 1, 10000], smapeSum: [0.1, 0.1, 1.5], pinballSum: [0, 0, 0], intervalHits: [0, 0, 0], n: [1, 1, 1] },
      },
    }],
  }
  const [winner, baseline] = scoreModels(summary, 0, 2)
  assert.equal(winner.id, 'model')
  assert.ok(winner.elo > baseline.elo)
  assert.ok(winner.mae > baseline.mae)
  assert.ok(Math.abs(winner.rmse - Math.sqrt(10002 / 3)) < 1e-10)
  assert.ok(Math.abs(winner.mase - (102 / 3) / 2) < 1e-10)
  assert.ok(Math.abs(winner.smape - 100 * 1.7 / 3) < 1e-10)
  assert.equal(winner.crps, null)
})

test('Elo gives MASE its declared weight in the daily rank average', () => {
  const summary = {
    baseline: 'baseline', models: [{ id: 'baseline' }, { id: 'lower_mae' }],
    series: [{
      dates: ['2025-01-01'], expected: [2], maseScale: 2,
      models: {
        baseline: { absSum: [3.5], squaredSum: [6.25], smapeSum: [0.4], pinballSum: [0], intervalHits: [0], n: [2] },
        lower_mae: { absSum: [3], squaredSum: [9], smapeSum: [0.4], pinballSum: [0], intervalHits: [0], n: [2] },
      },
    }],
  }
  const [winner, other] = scoreModels(summary, 0, 0)
  assert.equal(winner.id, 'lower_mae')
  assert.ok(winner.elo > other.elo)
  assert.ok(winner.mae < other.mae)
  assert.ok(winner.rmse > other.rmse)
})

test('coverage deviations use selected dates and nominal interval widths', () => {
  const summary = { baseline: 'naive', models: [{ id: 'naive' }], series: [{
    dates: ['2025-01-01', '2025-01-02'], expected: [2, 2], maseScale: 1, models: {
      naive: { absSum: [0, 0], squaredSum: [0, 0], smapeSum: [0, 0],
        pinballSum: [0, 0], intervalHits: [2, 2], n: [2, 2],
        coverage33Hits: [1, 0], coverage90Hits: [2, 1] },
    },
  }] }
  const first = scoreModels(summary, 0, 0)[0]
  assert.equal(first.coverage33, 0.5)
  assert.ok(Math.abs(first.coverageDev33 - 0.17) < 1e-12)
  assert.equal(first.coverage90, 1)
  assert.ok(Math.abs(first.coverageDev90 - 0.1) < 1e-12)
  const both = scoreModels(summary, 0, 1)[0]
  assert.equal(both.coverage33, 0.25)
  assert.ok(Math.abs(both.coverageDev33 - 0.08) < 1e-12)
  assert.equal(both.coverage90, 0.75)
  assert.ok(Math.abs(both.coverageDev90 - 0.15) < 1e-12)
})

test('model comparison sums full-period Elo across datasets and ranks by the sum', () => {
  const makeSummary = (modelError) => ({
    baseline: 'naive', models: [{ id: 'naive', label: 'Naive' }, { id: 'model', label: 'Model' }],
    series: [{ dates: ['2025-01-01'], expected: [1], maseScale: 1, models: {
      naive: { absSum: [2], squaredSum: [4], smapeSum: [0.2], pinballSum: [0], intervalHits: [1], n: [1] },
      model: { absSum: [modelError], squaredSum: [modelError ** 2], smapeSum: [modelError / 10], pinballSum: [0], intervalHits: [1], n: [1] },
    } }],
  })
  const summaries = { a: makeSummary(1), b: makeSummary(1), c: makeSummary(3) }
  const rows = aggregateModelElo(summaries, ['a', 'b', 'c'])
  assert.equal(rows[0].id, 'model')
  assert.equal(rows[0].rank, 1)
  assert.equal(rows[0].eloSum, rows[0].datasetElo.a + rows[0].datasetElo.b + rows[0].datasetElo.c)
  assert.ok(rows[0].datasetElo.a > rows[1].datasetElo.a)
  assert.ok(rows[0].datasetElo.c < rows[1].datasetElo.c)
  assert.deepEqual(aggregateModelElo({ a: summaries.a }, ['a', 'b']), [])
})
