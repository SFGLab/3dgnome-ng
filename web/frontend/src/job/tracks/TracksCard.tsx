import { useQueryClient } from '@tanstack/react-query'
import { Pencil, Plus } from 'lucide-react'
import { Waiting } from '../../components/Unanswered'
import { useMemo, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { type ApiError, carryAnswers, changeTrack, type JobApi, removeTrack, type Track } from '../../api'
import { recentJobs, rememberJob } from '../../myjobs/recent'
import { MAX_TRACKS } from '../../components/tracks/entries'
import { type Drawn, formatValue, kindText, markOf } from '../../components/tracks/palette'
import { MODES, type Mode, readPalette } from '../colors'
import { ColourChoice, StateKey } from '../../components/tracks/TrackPicker'
import { AddTrackDialog } from './AddTrackDialog'
import { scoped } from '../../lib/css'
import sheet1 from '../job.module.css'
import sheet2 from './tracks-card.module.css'

const cn = scoped(sheet1, sheet2)

/** The fields of a track that its job lets a visitor change, with the removal of the track after a second step. */
function TrackEditor({ url, track, states, onDone }: { url: string; track: Track; states: string[]; onDone: (changed: boolean) => void }) {
  const [name, setName] = useState(track.name)
  const [colour, setColour] = useState(track.colour)
  const [lo, setLo] = useState(track.range ? String(track.range[0]) : '')
  const [hi, setHi] = useState(track.range ? String(track.range[1]) : '')
  const [asking, setAsking] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const signal = track.kind === 'signal'
  const range = signal && lo.trim() !== '' && hi.trim() !== '' ? { lo: Number(lo), hi: Number(hi) } : {}
  const run = (work: Promise<unknown>) => {
    setBusy(true)
    setError('')
    work.then(
      () => onDone(true),
      (e: ApiError) => {
        setError(e.message)
        setBusy(false)
      },
    )
  }
  return (
    <div className={cn('track-editor')} role="group" aria-label={`Edit ${track.name}`}>
      <label>
        Name
        <input value={name} maxLength={60} onChange={(e) => setName(e.target.value)} />
      </label>
      {/* States have the colours of their file. The editor shows them and offers no colour. */}
      {track.kind === 'states' ? (
        <div className={cn('editor-states')}>
          <span className={cn('track-sub')}>The colours of the states come from the file.</span>
          <StateKey names={track.states.map((s) => s.name)} colours={states} />
        </div>
      ) : (
        <div className={cn('editor-row')}>
          <span className={cn('track-sub')}>Colour</span>
          <ColourChoice value={colour} onChange={setColour} label={`Colour of ${track.name}`} />
        </div>
      )}
      {signal && (
        <>
          <fieldset className={cn('range-fields')}>
            <legend>Colour scale</legend>
            <label>
              Light end
              <input inputMode="decimal" value={lo} onChange={(e) => setLo(e.target.value)} />
            </label>
            <label>
              Dark end
              <input inputMode="decimal" value={hi} onChange={(e) => setHi(e.target.value)} />
            </label>
          </fieldset>
          {track.limits && (
            <p className={cn('track-sub scale-note')}>
              {`The values in this track range from ${formatValue(track.limits[0])} to ${formatValue(track.limits[1])}. `}
              <button
                type="button"
                className={cn('inline-link')}
                onClick={() => {
                  setLo(String(track.limits![0]))
                  setHi(String(track.limits![1]))
                }}
              >
                Use this range
              </button>
            </p>
          )}
        </>
      )}
      {error && (
        <p className={cn('editor-error')} role="alert">
          {error}
        </p>
      )}
      {asking ? (
        <div className={cn('editor-row')}>
          <span className={cn('track-sub')}>This removes the track and its file from the job.</span>
          <span className={cn('spacer')} />
          <button type="button" className={cn('text-button')} onClick={() => setAsking(false)}>
            Keep the track
          </button>
          <button type="button" className={cn('text-button danger')} disabled={busy} onClick={() => run(removeTrack(url, track.id))}>
            Remove the track
          </button>
        </div>
      ) : (
        <div className={cn('editor-row')}>
          <button type="button" className={cn('text-button outline-danger')} onClick={() => setAsking(true)}>
            Remove
          </button>
          <span className={cn('spacer')} />
          <button type="button" className={cn('text-button')} onClick={() => onDone(false)}>
            Cancel
          </button>
          <button type="button" className={cn('text-button primary')} disabled={busy} onClick={() => run(changeTrack(url, track.id, { name, colour, ...range }))}>
            Save
          </button>
        </div>
      )}
    </div>
  )
}

/** What each colouring of every job shows, under its name. */
const ABOUT: Record<Mode, string> = {
  elements: 'shown in colour on a grey chain',
  position: 'from light at the start of the region to dark at its end',
  factor: 'the anchors of CTCF and RNAPII loops',
}

/**
 * The card beside the model that says what colours it. It is one list with one choice: the three
 * colourings every job has, then the tracks of the job. On a private job a track also opens its
 * fields. The card adds tracks through a dialog. A track added to a shared job is in a private copy
 * of the job and the page moves there.
 * @param mode the colouring in use when no track is
 * @param paint the id of the track the model is coloured by, null for a colouring of every job
 * @param where the cell type and the region of the job, which the server checks a new track against
 * @param label the words My jobs shows a private copy of this job by
 */
export function TracksCard({
  api,
  tracks,
  waiting = false,
  where,
  label,
  mode,
  onMode,
  paint,
  onPaint,
}: {
  api: JobApi
  tracks: Drawn[]
  /** True while the tracks of the job are read. */
  waiting?: boolean
  where: { cell: string; region: string }
  label: string
  mode: Mode
  onMode: (m: Mode) => void
  paint: string | null
  onPaint: (id: string | null) => void
}) {
  const client = useQueryClient()
  const navigate = useNavigate()
  const location = useLocation()
  const [adding, setAdding] = useState(false)
  const [editing, setEditing] = useState<string | null>(null)
  const palette = useMemo(readPalette, [])
  const own = api.url.startsWith('/p/')
  const copied = (location.state as { copied?: boolean } | null)?.copied === true
  const refresh = () => void client.invalidateQueries({ queryKey: ['tracks', api.base] })
  const added = (url: string) => {
    setAdding(false)
    if (url === api.url) return refresh()
    // The track is in a private copy of this shared job. The copy joins My jobs and the page moves to it.
    const listed = recentJobs().find((j) => j.url === api.url)
    rememberJob({ url, label: `${listed?.label ?? label}, with tracks`, name: listed?.name ?? '', at: Date.now() })
    // The copy has the structures of this job. The page keeps what it shows and reads the tracks.
    carryAnswers(client, api.base, `/api${url}`)
    navigate(`${url}${location.search}`, { state: { copied: true } })
  }
  const swatches: Record<Mode, string[]> = { elements: [palette.promoter, palette.enhancer], position: ['#D6E6F8', '#1C3F7A'], factor: [palette.ctcf, palette.rnapii] }
  return (
    <section className={cn('side-card tracks-card')} aria-label="Colour the model by">
      <h3 id="colour-by-title">Colour the model by</h3>
      {copied && <p className={cn('card-note copy-note')}>This is your private copy of the job with your tracks. Only people who have its link can open it. It is deleted after 14 days, or earlier if you remove it on the My jobs page.</p>}
      <div className={cn('track-list')} role="radiogroup" aria-labelledby="colour-by-title">
        {MODES.map(([id, name]) => {
          const on = paint === null && mode === id
          return (
            <div key={id} className={cn(`track-row${on ? ' on' : ''}`)}>
              <button type="button" role="radio" aria-checked={on} className={cn('track-pick')} onClick={() => onMode(id)}>
                <span className={cn('track-dot pair')} style={{ background: `linear-gradient(135deg, ${swatches[id][0]} 50%, ${swatches[id][1]} 50%)` }} aria-hidden />
                <span className={cn('track-text')}>
                  <span className={cn('track-title')}>{name}</span>
                  <span className={cn('track-sub')}>{ABOUT[id]}</span>
                </span>
              </button>
            </div>
          )
        })}
        <div className={cn('list-head')}>
          <span>Your tracks</span>
          {tracks.length > 0 && tracks.length < MAX_TRACKS && (
            <button type="button" className={cn('add-track')} onClick={() => setAdding(true)}>
              <Plus size={14} aria-hidden /> Add a track
            </button>
          )}
        </div>
        {tracks.map((d) => {
          const t = d.track
          const on = paint === t.id
          return (
            <div key={t.id}>
              <div className={cn(`track-row${on ? ' on' : ''}`)}>
                <button type="button" role="radio" aria-checked={on} className={cn('track-pick')} onClick={() => onPaint(t.id)}>
                  <span className={cn(t.kind === 'states' ? 'track-dot striped' : 'track-dot')} style={{ background: markOf(t.kind, d.colour, d.states) }} aria-hidden />
                  <span className={cn('track-text')}>
                    <span className={cn('track-title')}>{t.name}</span>
                    <span className={cn('track-sub')}>{kindText(t)}</span>
                  </span>
                </button>
                {own && (
                  <button type="button" className={cn('row-button')} aria-expanded={editing === t.id} aria-label={`Edit ${t.name}`} title={t.kind === 'signal' ? 'Change the name, the colour or the scale, or remove the track' : t.kind === 'states' ? 'Change the name or remove the track' : 'Change the name or the colour, or remove the track'} onClick={() => setEditing(editing === t.id ? null : t.id)}>
                    <Pencil size={14} aria-hidden />
                  </button>
                )}
              </div>
              {own && editing === t.id && (
                <TrackEditor
                  url={api.url}
                  track={t}
                  states={d.states}
                  onDone={(changed) => {
                    setEditing(null)
                    if (changed) refresh()
                  }}
                />
              )}
            </div>
          )
        })}
      </div>
      {waiting && <Waiting kind="line" label="Loading the tracks." />}
      {!waiting && tracks.length === 0 && (
        <>
          <p className={cn('card-note')}>You can add your own data along the genome, such as a methylation level, a histone mark or chromatin states. A track appears in this list and as a row under the loops.</p>
          <button type="button" className={cn('add-track primary')} onClick={() => setAdding(true)}>
            <Plus size={14} aria-hidden /> Add a track
          </button>
        </>
      )}
      {adding && <AddTrackDialog url={api.url} where={where} has={tracks.filter((d) => d.track.kind !== 'states').map((d) => d.track.colour)} hostedHas={tracks.flatMap((d) => (d.track.hosted ? [d.track.hosted] : []))} onAdded={added} onClose={() => setAdding(false)} />}
    </section>
  )
}
