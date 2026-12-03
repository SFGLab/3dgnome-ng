/** The values of a track over a view of the genome. */
import type { Structure } from '../../api'
import { joined, MAX_COLUMNS } from '../../components/tracks/columns'
import type { Drawn } from '../../components/tracks/palette'
import { beadAt } from '../structure'

/**
 * Returns the values of a track over a view of the genome, one per column. A column has the beads
 * its stretch touches, joined as a strip joins values, and null where no bead is.
 */
export function viewValues(d: Drawn, beads: Structure['beads'], view: [number, number], count = MAX_COLUMNS): (number | null)[] {
  const values = d.track.values
  const span = Math.max(view[1] - view[0], 1)
  const n = Math.min(count, Math.max(1, Math.round(span / 1000)))
  if (beads.length === 0 || values.length === 0) return new Array(n).fill(null)
  return Array.from({ length: n }, (_, c) => {
    const from = view[0] + (c * span) / n
    const to = view[0] + ((c + 1) * span) / n
    let k = beadAt(beads, from)
    const seen: (number | null)[] = []
    for (; k < beads.length && beads[k][0] < to; k++) if (beads[k][1] > from) seen.push(values[k] ?? null)
    return joined(d.track.kind, seen)
  })
}
