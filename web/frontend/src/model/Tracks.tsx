import { Plus, X } from 'lucide-react'
import type { TrackChoice } from '../components/tracks/entries'
import { kindText, markOf, stateColours, trackColour } from '../components/tracks/palette'
import { scoped } from '../lib/css'
import sheet from './model.module.css'

const cn = scoped(sheet)

/**
 * The tracks step of the form. It lists the tracks of the request, each with its colour, its name
 * and what it holds, and opens the Your own data dialog at its tracks step.
 */
export function Tracks({ tracks, onOpen, onRemove }: { tracks: TrackChoice[]; onOpen: () => void; onRemove: (index: number) => void }) {
  return (
    <>
      <p className={cn('catalog-note')}>
        A track is your own data along the genome, such as a methylation level, a histone mark or chromatin states. The job page shows it as colour on the model and as a row under the loops. A track does not change the structures. You can also add one later on the page of a finished job. A job with a track is private.
      </p>
      {tracks.map((t, i) => (
        <div key={t.upload.id} className={cn('upload chosen own-table')}>
          <span className={cn('track-dot')} style={{ background: markOf(t.upload.track?.kind ?? 'signal', trackColour(t.colour), stateColours(t.upload.track?.states ?? [], t.colour)) }} aria-hidden />
          <span>{`${t.name || t.upload.name}, ${t.upload.track ? kindText({ kind: t.upload.track.kind, range: t.upload.track.range, states: t.upload.track.states }) : 'track'}`}</span>
          <button type="button" className="icon-button" aria-label={`Remove ${t.name || t.upload.name}`} onClick={() => onRemove(i)}>
            <X size={14} aria-hidden />
          </button>
        </div>
      ))}
      <button type="button" className={cn('add-tracks')} onClick={onOpen}>
        <Plus size={14} aria-hidden /> {tracks.length ? 'Add or change tracks' : 'Add tracks'}
      </button>
    </>
  )
}
