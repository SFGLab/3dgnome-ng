import type { Structure } from '../../api'
import { type Drawn } from '../../components/tracks/palette'
import { TrackStrip } from '../../components/tracks/TrackStrip'
import { viewValues } from './viewValues'
import { scoped } from '../../lib/css'
import sheet1 from '../../components/feature-tracks.module.css'
import sheet2 from './tracks-card.module.css'

const cn = scoped(sheet1, sheet2)

/**
 * The tracks of a job as rows under the loops, each over the part of the region in view. A click
 * on a row colours the model by its track and a second click lets it go.
 */
export function TrackRows({ tracks, beads, view, paint, onPaint }: { tracks: Drawn[]; beads: Structure['beads']; view: [number, number]; paint: string | null; onPaint: (id: string | null) => void }) {
  return (
    <>
      {tracks.map((d) => {
        const on = paint === d.track.id
        return (
          <button
            key={d.track.id}
            type="button"
            className={cn(`track custom-track${on ? ' on' : ''}`)}
            aria-pressed={on}
            aria-label={`Colour the model by ${d.track.name}`}
            title={on ? `The model is coloured by ${d.track.name}` : `Colour the model by ${d.track.name}`}
            onClick={() => onPaint(on ? null : d.track.id)}
          >
            <TrackStrip kind={d.track.kind} values={viewValues(d, beads, view)} colour={d.track.colour} range={d.track.range} states={d.track.states} height={16} label={`${d.track.name} over the view`} />
            <span className={cn('track-name')}>{d.track.name}</span>
          </button>
        )
      })}
    </>
  )
}
