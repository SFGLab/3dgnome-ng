import { useQueryClient } from '@tanstack/react-query'
import { Paintbrush, Pencil, Plus } from 'lucide-react'
import { useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { type ApiError, changeTrack, type JobApi, removeTrack, type Track } from '../../api'
import { recentJobs, rememberJob } from '../../myjobs/recent'
import { MAX_TRACKS } from '../../components/tracks/entries'
import { type Drawn, formatValue, kindText } from '../../components/tracks/palette'
import { ColourChoice } from '../../components/tracks/TrackPicker'
import { AddTrackDialog } from './AddTrackDialog'
import { scoped } from '../../lib/css'
import sheet1 from '../job.module.css'
import sheet2 from './tracks-card.module.css'

const cn = scoped(sheet1, sheet2)

/** The fields of a track that its job lets a visitor change, with the removal of the track after a second step. */
function TrackEditor({ url, track, onDone }: { url: string; track: Track; onDone: (changed: boolean) => void }) {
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
      <div className={cn('editor-row')}>
        <span className={cn('track-sub')}>Colour</span>
        <ColourChoice value={colour} onChange={setColour} label={`Colour of ${track.name}`} />
      </div>
      {signal && (
        <>
          <div className={cn('range-fields')}>
            <label>
              Light end of the scale
              <input inputMode="decimal" value={lo} onChange={(e) => setLo(e.target.value)} />
            </label>
            <label>
              Dark end of the scale
              <input inputMode="decimal" value={hi} onChange={(e) => setHi(e.target.value)} />
            </label>
          </div>
          {track.limits && (
            <div className={cn('editor-row')}>
              <span className={cn('track-sub')}>{`The values go from ${formatValue(track.limits[0])} to ${formatValue(track.limits[1])}.`}</span>
              <button
                type="button"
                className={cn('text-button')}
                onClick={() => {
                  setLo(String(track.limits![0]))
                  setHi(String(track.limits![1]))
                }}
              >
                Use all of it
              </button>
            </div>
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
          <span className={cn('track-sub')}>The track and its file leave this job.</span>
          <span className={cn('spacer')} />
          <button type="button" className={cn('text-button')} onClick={() => setAsking(false)}>
            Keep it
          </button>
          <button type="button" className={cn('text-button danger')} disabled={busy} onClick={() => run(removeTrack(url, track.id))}>
            Remove the track
          </button>
        </div>
      ) : (
        <div className={cn('editor-row')}>
          <button type="button" className={cn('text-button quiet')} onClick={() => setAsking(true)}>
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

/**
 * The tracks of a job beside its model. A row colours the model by its track and, on a private
 * job, opens the fields of the track. The card adds tracks through a dialog. A track added to a
 * shared job is in a private copy of the job and the page moves there.
 * @param where the cell type and the region of the job, which the server checks a new track against
 * @param label the words My jobs shows a private copy of this job by
 * @param paint the id of the track the model is coloured by
 */
export function TracksCard({ api, tracks, where, label, paint, onPaint }: { api: JobApi; tracks: Drawn[]; where: { cell: string; region: string }; label: string; paint: string | null; onPaint: (id: string | null) => void }) {
  const client = useQueryClient()
  const navigate = useNavigate()
  const location = useLocation()
  const [adding, setAdding] = useState(false)
  const [editing, setEditing] = useState<string | null>(null)
  const own = api.url.startsWith('/p/')
  const copied = (location.state as { copied?: boolean } | null)?.copied === true
  const refresh = () => void client.invalidateQueries({ queryKey: ['tracks', api.base] })
  const added = (url: string) => {
    setAdding(false)
    if (url === api.url) return refresh()
    // The track is in a private copy of this shared job. The copy joins My jobs and the page moves to it.
    const listed = recentJobs().find((j) => j.url === api.url)
    rememberJob({ url, label: `${listed?.label ?? label}, with tracks`, name: listed?.name ?? '', at: Date.now() })
    navigate(`${url}${location.search}`, { state: { copied: true } })
  }
  return (
    <section className={cn('side-card tracks-card')} aria-label="Tracks">
      <div className={cn('card-head')}>
        <h3>Tracks</h3>
        {tracks.length > 0 && tracks.length < MAX_TRACKS && (
          <button type="button" className={cn('add-track')} onClick={() => setAdding(true)}>
            <Plus size={14} aria-hidden /> Add a track
          </button>
        )}
      </div>
      {copied && <p className={cn('card-note copy-note')}>This is your private copy of the job, with your tracks. Anyone with its link sees it. It is deleted after 14 days, or sooner from My jobs.</p>}
      {tracks.length === 0 ? (
        <>
          <p className={cn('card-note')}>Add your own data along the genome, such as a methylation level, a histone mark or chromatin states. The page draws a track on the model and under the loops.</p>
          <button type="button" className={cn('add-track primary')} onClick={() => setAdding(true)}>
            <Plus size={14} aria-hidden /> Add a track
          </button>
        </>
      ) : (
        <ul className={cn('track-list')}>
          {tracks.map((d) => {
            const t = d.track
            const on = paint === t.id
            return (
              <li key={t.id}>
                <div className={cn(`track-row${on ? ' on' : ''}`)}>
                  <span className={cn('track-dot')} style={{ background: d.colour }} aria-hidden />
                  <span className={cn('track-text')}>
                    <span className={cn('track-title')} title={t.source}>
                      {t.name}
                    </span>
                    <span className={cn('track-sub')}>{kindText(t)}</span>
                  </span>
                  <button type="button" className={cn('row-button')} aria-pressed={on} aria-label={`Colour the model by ${t.name}`} title={on ? 'The model is coloured by this track' : 'Colour the model by this track'} onClick={() => onPaint(on ? null : t.id)}>
                    <Paintbrush size={15} aria-hidden />
                  </button>
                  {own && (
                    <button type="button" className={cn('row-button')} aria-expanded={editing === t.id} aria-label={`Edit ${t.name}`} title="Name, colour, scale and removal" onClick={() => setEditing(editing === t.id ? null : t.id)}>
                      <Pencil size={14} aria-hidden />
                    </button>
                  )}
                </div>
                {own && editing === t.id && (
                  <TrackEditor
                    url={api.url}
                    track={t}
                    onDone={(changed) => {
                      setEditing(null)
                      if (changed) refresh()
                    }}
                  />
                )}
              </li>
            )
          })}
        </ul>
      )}
      {tracks.length > 0 && <p className={cn('card-note')}>The brush colours the model by a track. A row under the loops does the same.</p>}
      {adding && <AddTrackDialog url={api.url} where={where} has={tracks.map((d) => d.track.colour)} onAdded={added} onClose={() => setAdding(false)} />}
    </section>
  )
}
