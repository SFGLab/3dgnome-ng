import type { TrackFound, TrackState } from '../../api'
import { columns } from './columns'
import { placeIn, rampAt, stateColours, trackColour } from './palette'
import { scoped } from '../../lib/css'
import sheet from './tracks.module.css'

const cn = scoped(sheet)

/**
 * A track drawn as a strip over a stretch of the genome. A signal is a row of bars whose height
 * and colour follow the value, intervals are boxes and states are boxes in the colour of the state.
 * @param values one value or null per bin or bead of the stretch, in order
 * @param colour the slot of the colour of the track
 * @param range the two ends of the scale of a signal
 */
export function TrackStrip({
  kind,
  values,
  colour,
  range,
  states = [],
  height = 22,
  label,
}: {
  kind: TrackFound['kind']
  values: (number | null)[]
  colour: number
  range?: [number, number] | null
  states?: TrackState[]
  height?: number
  label: string
}) {
  const base = trackColour(colour)
  const shades = stateColours(states, colour)
  const cols = columns(kind, values)
  return (
    <svg className={cn('track-strip')} viewBox="0 0 1000 100" preserveAspectRatio="none" style={{ height }} role="img" aria-label={label}>
      {cols.map((c) => {
        const t = kind === 'signal' ? placeIn(range, c.value) : 1
        // A bar of the lowest value keeps a sliver, which sets it apart from a bin without data.
        const tall = kind === 'signal' ? 12 + 88 * t : 100
        const fill = kind === 'signal' ? rampAt(base, t) : kind === 'states' ? (shades[c.value] ?? base) : base
        return <rect key={c.at} x={c.at * 1000} y={100 - tall} width={c.width * 1000 + 0.6} height={tall} fill={fill} opacity={kind === 'intervals' ? 0.35 + 0.65 * Math.min(1, c.value) : 1} />
      })}
    </svg>
  )
}
