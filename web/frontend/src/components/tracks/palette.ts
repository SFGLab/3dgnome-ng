/** The colours of the tracks: the six slots, the ramp of a signal, the colours of states and the colour of a bead. */
import type { Track, TrackState } from '../../api'

/**
 * The colours a track takes, by slot. They are none of promoters, enhancers, CTCF and RNAPII, and
 * neighbours in the list stay apart for a reader with a colour vision deficiency.
 */
export const TRACK_COLOURS = ['#C2338B', '#7FA32A', '#5A4FCF', '#B7791F', '#0E8FA3', '#A8322D'] as const
export const COLOUR_NAMES = ['magenta', 'green', 'indigo', 'amber', 'teal', 'brick'] as const

export const trackColour = (slot: number) => TRACK_COLOURS[((slot % TRACK_COLOURS.length) + TRACK_COLOURS.length) % TRACK_COLOURS.length]

const rgb = (c: string) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16))
const hex = (v: number[]) => `#${v.map((x) => Math.round(Math.min(255, Math.max(0, x))).toString(16).padStart(2, '0')).join('')}`
const mix = (a: number[], b: number[], t: number) => a.map((v, i) => v + t * (b[i] - v))

/** The share of white in the low end of a ramp and of black in its high end. The low end stays visible on a white view. */
const TINT = 0.62
const SHADE = 0.3

/**
 * Returns the colour of a signal at a place of its range, 0 for the low end and 1 for the high
 * end. The ramp is one hue, light at the low end and dark at the high end.
 */
export function rampAt(colour: string, t: number): string {
  const c = rgb(colour)
  const lo = mix(c, [255, 255, 255], TINT)
  const hi = mix(c, [0, 0, 0], SHADE)
  const u = Math.min(1, Math.max(0, t))
  return hex(u < 0.5 ? mix(lo, c, u * 2) : mix(c, hi, (u - 0.5) * 2))
}

/** Returns the place of a value in the range of a signal, cut to the two ends. */
export function placeIn(range: [number, number] | null | undefined, v: number): number {
  if (!range || range[1] <= range[0]) return 0.5
  return Math.min(1, Math.max(0, (v - range[0]) / (range[1] - range[0])))
}

/**
 * Returns the colour of each state. A state has the colour its file gives. The others take the
 * slots in order, the first one after the slot of the track.
 */
export function stateColours(states: TrackState[], slot: number): string[] {
  let next = slot
  return states.map((s) => s.rgb ?? trackColour(next++))
}

/**
 * Returns the background of the mark of a track in a list. A signal and intervals have the colour
 * of the track. States have no colour of their own and the mark has a stripe for each of the
 * first four.
 */
export function markOf(kind: Track['kind'], colour: string, states: string[]): string {
  if (kind !== 'states' || states.length === 0) return colour
  const shown = states.slice(0, 4)
  return `linear-gradient(90deg, ${shown.map((c, i) => `${c} ${(i / shown.length) * 100}% ${((i + 1) / shown.length) * 100}%`).join(', ')})`
}

/** A track with the colours the page draws it in. */
export type Drawn = { track: Track; colour: string; states: string[] }

export const drawn = (track: Track): Drawn => ({ track, colour: trackColour(track.colour), states: stateColours(track.states, track.colour) })

/**
 * Returns the colour of a value of a track, null for a bead the track says nothing about. A value
 * is the mean of a signal, the covered share of intervals or the number of a state.
 */
export function valueColour(d: Drawn, v: number | null | undefined): string | null {
  if (v === null || v === undefined) return null
  if (d.track.kind === 'signal') return rampAt(d.colour, placeIn(d.track.range, v))
  if (d.track.kind === 'intervals') return v > 0 ? d.colour : null
  return d.states[v] ?? null
}

const short = (v: number) => (Math.abs(v) >= 1000 || (Math.abs(v) < 0.01 && v !== 0) ? v.toExponential(2) : String(Number(v.toPrecision(3))))

/** Returns a value of a track in words, for the box at the pointer. */
export function valueText(track: Track, v: number | null | undefined): string {
  if (v === null || v === undefined) return 'no data'
  if (track.kind === 'signal') return short(v)
  if (track.kind === 'intervals') return v > 0 ? 'inside' : 'outside'
  return track.states[v]?.name ?? 'no data'
}

/** Returns what a track holds in a few words, for its row in the card. */
export function kindText(track: Pick<Track, 'kind' | 'range' | 'states'>): string {
  if (track.kind === 'signal') return track.range ? `signal, ${short(track.range[0])} to ${short(track.range[1])}` : 'signal'
  if (track.kind === 'states') return `${track.states.length} state${track.states.length === 1 ? '' : 's'}`
  return 'intervals'
}

export const formatValue = short
