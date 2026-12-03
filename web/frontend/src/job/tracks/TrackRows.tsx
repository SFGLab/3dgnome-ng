import type { Structure } from '../../api'
import { type Drawn } from '../../components/tracks/palette'
import { TrackStrip } from '../../components/tracks/TrackStrip'
import type { Mode } from '../colors'
import { viewValues } from './viewValues'
import { scoped } from '../../lib/css'
import sheet1 from '../../components/feature-tracks.module.css'
import sheet2 from './tracks-card.module.css'

const cn = scoped(sheet1, sheet2)

/** The id of the row of the loop factor in the choice of rows. The ids of the other rows are genes, enhancers and the ids of the tracks. */
export const FACTOR_ROW = 'factor'

const place = (p: number) => p.toLocaleString('en-US')

/**
 * The colourings of a job as rows under the loops, each over the part of the region in view: the
 * loop factor, the anchors of the loops in the colour of their factor, then the tracks of the job.
 * A click on a row colours the model by it.
 * @param anchors the anchors of the structure with the loops that end at each
 * @param hidden the ids of the rows that are not drawn
 * @param mode the colouring of the model while no track colours it
 * @param paint the id of the track that colours the model, or null
 */
export function TrackRows({
  tracks,
  anchors,
  chrom,
  beads,
  view,
  hidden,
  mode,
  onMode,
  paint,
  onPaint,
}: {
  tracks: Drawn[]
  anchors: Structure['anchors']
  chrom: string
  beads: Structure['beads']
  view: [number, number]
  hidden: ReadonlySet<string>
  mode: Mode
  onMode: (m: Mode) => void
  paint: string | null
  onPaint: (id: string | null) => void
}) {
  const span = Math.max(view[1] - view[0], 1)
  const pct = (p: number) => ((Math.min(Math.max(p, view[0]), view[1]) - view[0]) / span) * 100
  const byFactor = paint === null && mode === 'factor'
  const looped = anchors.filter((a) => a.loops.length > 0 && a.end > view[0] && a.start < view[1])
  return (
    <>
      {!hidden.has(FACTOR_ROW) && anchors.some((a) => a.loops.length > 0) && (
        <button
          type="button"
          className={cn(`track custom-track factor-row${byFactor ? ' on' : ''}`)}
          aria-pressed={byFactor}
          aria-label="Colour the model by loop factor"
          title={byFactor ? 'The model is coloured by loop factor' : 'Colour the model by loop factor'}
          onClick={() => onMode('factor')}
        >
          {looped.map((a) => {
            const factors = [...new Set(a.loops.map((l) => l.factor))]
            // An anchor of both factors has the colour of CTCF, as its bead has in the model.
            return (
              <span
                key={`${a.start}-${a.end}`}
                className={cn('anchor-box')}
                style={{ left: `${pct(a.start)}%`, width: `max(2px, ${pct(a.end) - pct(a.start)}%)`, background: factors.includes('CTCF') ? 'var(--ctcf)' : 'var(--rnapii)' }}
                title={`${factors.join(' and ')} anchor, ${chrom}:${place(a.start)}-${place(a.end)}`}
                data-testid="anchor"
              />
            )
          })}
          <span className={cn('track-name')}>loop factor</span>
        </button>
      )}
      {tracks
        .filter((d) => !hidden.has(d.track.id))
        .map((d) => {
          const on = paint === d.track.id
          return (
            <button
              key={d.track.id}
              type="button"
              className={cn(`track custom-track${on ? ' on' : ''}`)}
              aria-pressed={on}
              aria-label={`Colour the model by ${d.track.name}`}
              title={on ? `The model is coloured by ${d.track.name}` : `Colour the model by ${d.track.name}`}
              onClick={() => onPaint(d.track.id)}
            >
              <TrackStrip kind={d.track.kind} values={viewValues(d, beads, view)} colour={d.track.colour} range={d.track.range} states={d.track.states} height={16} label={`${d.track.name} over the view`} />
              <span className={cn('track-name')}>{d.track.name}</span>
            </button>
          )
        })}
    </>
  )
}
