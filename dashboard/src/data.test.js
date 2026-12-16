import assert from 'node:assert/strict'
import test from 'node:test'
import { scoreModels } from './data.js'

test('relative MAE pools errors within each series before averaging across series', () => {
  const summary = {
    baseline: 'naive', models: [{ id: 'naive' }, { id: 'model' }],
    series: [
      { dates: ['2025-01-01', '2025-01-02'], expected: [1, 1], models: {
        naive: { absSum: [1, 9], pinballSum: [1, 9], intervalHits: [1, 1], n: [1, 1] },
        model: { absSum: [1, 1], pinballSum: [1, 1], intervalHits: [1, 1], n: [1, 1] },
      } },
      { dates: ['2025-01-01', '2025-01-02'], expected: [1, 1], models: {
        naive: { absSum: [2, 2], pinballSum: [2, 2], intervalHits: [1, 1], n: [1, 1] },
        model: { absSum: [1, 1], pinballSum: [1, 1], intervalHits: [1, 1], n: [1, 1] },
      } },
    ],
  }
  const scores = scoreModels(summary, 0, 1)
  assert.equal(scores[0].id, 'model')
  assert.equal(scores[0].relativeMae, (0.2 + 0.5) / 2)
  assert.equal(scores[0].rank, 1)
  assert.equal(scores[0].mae, 1)
  assert.equal(scores[0].runCoverage, 1)
})
