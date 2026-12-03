/** The columns of the strip of a track and the rule that joins several values into one. */
import type { TrackFound } from '../../api'

/** The columns a strip draws at most. More values are joined, each column from its share of them. */
export const MAX_COLUMNS = 400

type Column = { at: number; width: number; value: number }

/**
 * Returns the columns of a strip from the values of a track. A column of a signal has the mean of
 * its values, a column of intervals their highest share and a column of states the state most of
 * them have. A column with no value is left out.
 */
export function columns(kind: TrackFound['kind'], values: (number | null)[], max = MAX_COLUMNS): Column[] {
  const n = values.length
  const count = Math.min(n, max)
  const out: Column[] = []
  for (let c = 0; c < count; c++) {
    const from = Math.floor((c * n) / count)
    const to = Math.max(from + 1, Math.floor(((c + 1) * n) / count))
    const value = joined(kind, values.slice(from, to))
    if (value === null || (kind === 'intervals' && value <= 0)) continue
    out.push({ at: c / count, width: 1 / count, value })
  }
  return out
}

/**
 * Returns several values of a track as one: the mean of a signal, the highest share of intervals
 * and the state most of them have. None of them a value gives null.
 */
export function joined(kind: TrackFound['kind'], values: (number | null)[]): number | null {
  const seen = values.filter((v): v is number => v !== null && v !== undefined)
  if (seen.length === 0) return null
  if (kind === 'signal') return seen.reduce((a, b) => a + b, 0) / seen.length
  if (kind === 'intervals') return Math.max(...seen)
  const tally = new Map<number, number>()
  for (const v of seen) tally.set(v, (tally.get(v) ?? 0) + 1)
  return [...tally].sort((a, b) => b[1] - a[1] || a[0] - b[0])[0][0]
}
