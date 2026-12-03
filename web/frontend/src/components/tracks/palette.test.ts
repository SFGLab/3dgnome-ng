import { describe, expect, it } from 'vitest'
import type { Track } from '../../api'
import { drawn, kindText, placeIn, rampAt, stateColours, TRACK_COLOURS, trackColour, valueColour, valueText } from './palette'
import { columns, joined } from './columns'

const track = (more: Partial<Track>): Track => ({ id: 't1', name: 'methylation', kind: 'signal', format: 'bedgraph', colour: 0, range: [0, 1], limits: [0, 1], states: [], source: 'm.bedGraph', created: 1, values: [], ...more })

describe('the colours of a track', () => {
  it('has six slots and reads a slot past the last from the first', () => {
    expect(TRACK_COLOURS).toHaveLength(6)
    expect(trackColour(7)).toBe(TRACK_COLOURS[1])
  })

  it('draws a signal as one hue, light at the low end and dark at the high end', () => {
    const light = (c: string) => [1, 3, 5].reduce((sum, i) => sum + parseInt(c.slice(i, i + 2), 16), 0)
    const [lo, mid, hi] = [0, 0.5, 1].map((t) => rampAt(TRACK_COLOURS[0], t))
    expect(mid.toUpperCase()).toBe(TRACK_COLOURS[0])
    expect(light(lo)).toBeGreaterThan(light(mid))
    expect(light(mid)).toBeGreaterThan(light(hi))
    expect(rampAt(TRACK_COLOURS[0], -3)).toBe(lo)
    expect(rampAt(TRACK_COLOURS[0], 9)).toBe(hi)
  })

  it('places a value in the range of the scale and cuts it to the ends', () => {
    expect(placeIn([0, 2], 0.5)).toBe(0.25)
    expect(placeIn([0, 2], 5)).toBe(1)
    expect(placeIn([0, 2], -1)).toBe(0)
    expect(placeIn(null, 3)).toBe(0.5)
  })

  it('gives a state the colour of its file and the others the next slots', () => {
    expect(stateColours([{ name: 'Quiet', rgb: null }, { name: 'Active', rgb: '#FF0000' }, { name: 'Poised', rgb: null }], 4)).toEqual([TRACK_COLOURS[4], '#FF0000', TRACK_COLOURS[5]])
  })

  it('colours a bead by its value and leaves a bead without one to the chromatin', () => {
    const signal = drawn(track({ range: [0, 10] }))
    expect(valueColour(signal, null)).toBeNull()
    expect(valueColour(signal, 10)).toBe(rampAt(TRACK_COLOURS[0], 1))
    const intervals = drawn(track({ kind: 'intervals', range: null, colour: 2 }))
    expect(valueColour(intervals, 0.4)).toBe(TRACK_COLOURS[2])
    expect(valueColour(intervals, 0)).toBeNull()
    const states = drawn(track({ kind: 'states', range: null, states: [{ name: 'Quiet', rgb: null }, { name: 'Active', rgb: '#FF0000' }] }))
    expect(valueColour(states, 1)).toBe('#FF0000')
    expect(valueColour(states, 5)).toBeNull()
  })

  it('says a value and a track in words', () => {
    expect(valueText(track({}), 0.123456)).toBe('0.123')
    expect(valueText(track({}), null)).toBe('no data')
    expect(valueText(track({ kind: 'intervals' }), 0.2)).toBe('inside')
    expect(valueText(track({ kind: 'intervals' }), 0)).toBe('outside')
    expect(valueText(track({ kind: 'states', states: [{ name: 'Quiet', rgb: null }] }), 0)).toBe('Quiet')
    expect(kindText(track({ range: [0, 87.5] }))).toBe('signal, 0 to 87.5')
    expect(kindText(track({ kind: 'states', states: [{ name: 'Quiet', rgb: null }, { name: 'Active', rgb: null }] }))).toBe('2 states')
    expect(kindText(track({ kind: 'intervals' }))).toBe('intervals')
  })
})

describe('the strip of a track', () => {
  it('joins several values as the kind of the track asks', () => {
    expect(joined('signal', [1, null, 3])).toBe(2)
    expect(joined('intervals', [0, 0.3, 0.1])).toBe(0.3)
    expect(joined('states', [1, 0, 1, null])).toBe(1)
    expect(joined('signal', [null, null])).toBeNull()
  })

  it('has a column per value up to its width and leaves out a column without data', () => {
    expect(columns('signal', [1, null, 3]).map((c) => c.value)).toEqual([1, 3])
    expect(columns('intervals', [0, 0.5]).map((c) => c.at)).toEqual([0.5])
    const wide = columns('signal', Array.from({ length: 1000 }, (_, i) => i), 10)
    expect(wide).toHaveLength(10)
    expect(wide[0].value).toBe(49.5)
  })
})
