import { Link2, Plus, Trash2, Upload } from 'lucide-react'
import { useState } from 'react'
import type { HostedTrack } from '../../api'
import { CheckLine, FileChip, Rule } from '../upload/parts'
import { MAX_TRACKS, type TrackEntry } from './entries'
import { COLOUR_NAMES, formatValue, stateColours, TRACK_COLOURS } from './palette'
import { TrackStrip } from './TrackStrip'
import { scoped } from '../../lib/css'
import sheet1 from './tracks.module.css'
import sheet2 from '../upload/upload.module.css'

const cn = scoped(sheet1, sheet2)

/** The six colours of a track as a radio group. */
export function ColourChoice({ value, onChange, label }: { value: number; onChange: (slot: number) => void; label: string }) {
  return (
    <span className={cn('swatches')} role="radiogroup" aria-label={label}>
      {TRACK_COLOURS.map((c, slot) => (
        <button key={c} type="button" role="radio" aria-checked={value === slot} aria-label={COLOUR_NAMES[slot]} title={COLOUR_NAMES[slot]} className={cn('swatch-button')} style={{ background: c }} onClick={() => onChange(slot)} />
      ))}
    </span>
  )
}

/** The states of a track, each a dot in its colour with its name. */
export function StateKey({ names, colours }: { names: string[]; colours: string[] }) {
  return (
    <ul className={cn('state-key')} aria-label="States">
      {names.map((name, i) => (
        <li key={name}>
          <span className={cn('dot')} style={{ background: colours[i] }} />
          {name}
        </li>
      ))}
    </ul>
  )
}

/** One track of the picker: its file, its check, what the check found drawn over the region, its name and its colour. */
function EntryRow({ entry, onChange, onRemove }: { entry: TrackEntry; onChange: (patch: Partial<TrackEntry>) => void; onRemove: () => void }) {
  const found = entry.result?.ok ? entry.result.track : null
  const bad = !!entry.failure || entry.result?.ok === false
  return (
    <div className={cn(`track-entry${bad ? ' bad' : ''}`)} role="group" aria-label={`Track ${entry.name}`}>
      <div className={cn('entry-head')}>
        <span className={cn('grow')}>
          <FileChip entry={entry} />
        </span>
        <button type="button" className="icon-button" aria-label={`Remove ${entry.name}`} onClick={onRemove}>
          <Trash2 size={15} aria-hidden />
        </button>
      </div>
      <CheckLine entry={entry} />
      {entry.failure && entry.fix && <p className={cn('check')}>{entry.fix}</p>}
      {found && (
        <>
          <TrackStrip kind={found.kind} values={found.preview} colour={entry.colour} range={found.range} states={found.states} height={26} label={`${entry.label || entry.name} over the region`} />
          {found.kind === 'signal' && found.range && (
            <p className={cn('strip-ends')}>
              <span>{`light ${formatValue(found.range[0])}`}</span>
              <span>{`dark ${formatValue(found.range[1])}`}</span>
            </p>
          )}
          {found.kind === 'states' && (
            <StateKey names={found.states.map((s) => s.name)} colours={stateColours(found.states, entry.colour)} />
          )}
          <div className={cn('entry-fields')}>
            <label className={cn('name-field')}>
              <span>Name</span>
              <input value={entry.label} maxLength={60} onChange={(e) => onChange({ label: e.target.value })} />
            </label>
            {/* States have the colours of their file. A track of states has no colour to choose. */}
            {found.kind !== 'states' && (
              <span className={cn('colour-field')}>
                <span>Colour</span>
                <ColourChoice value={entry.colour} onChange={(colour) => onChange({ colour })} label={`Colour of ${entry.label || entry.name}`} />
              </span>
            )}
          </div>
        </>
      )}
    </div>
  )
}

/**
 * The tracks of a dialog. It has the rule of a track, each file or link with its check and what it
 * holds over the region, a field to choose files and a field for the link of a bigWig.
 * @param hosted the tracks the site holds for the cell type of the job, offered as buttons
 * @param hostedHas the ids of those the job already holds
 * @param cell the name of the cell type, for the words over those buttons
 * @param has the tracks the job already holds, which count towards the most a job takes
 * @param noRegion true while the form has no region. The server keeps the part of a track inside the region.
 * @param maxMb the largest upload the server takes
 */
export function TrackPicker({
  entries,
  onFiles,
  onLink,
  onChange,
  onRemove,
  hosted = [],
  hostedHas = [],
  onHosted,
  cell = '',
  has = 0,
  noRegion = false,
  maxMb = 200,
}: {
  entries: TrackEntry[]
  onFiles: (files: FileList | null) => void
  onLink: (url: string) => void
  onChange: (key: number, patch: Partial<TrackEntry>) => void
  onRemove: (key: number) => void
  hosted?: HostedTrack[]
  hostedHas?: string[]
  onHosted?: (track: HostedTrack) => void
  cell?: string
  has?: number
  noRegion?: boolean
  maxMb?: number
}) {
  const [url, setUrl] = useState('')
  const full = has + entries.length >= MAX_TRACKS
  const link = url.trim()
  return (
    <div className={cn('own-tab picker')}>
      <Rule text="A track is data along the genome, such as a methylation level, a histone mark or chromatin states. The job page shows it as colour on the model and as a row under the loops. A track does not change the structures." />
      {entries.map((e) => (
        <EntryRow key={e.key} entry={e} onChange={(patch) => onChange(e.key, patch)} onRemove={() => onRemove(e.key)} />
      ))}
      {noRegion ? (
        <Rule text="Enter the region in step 1 first. The server reads only the part of a track that is inside the region." />
      ) : full ? (
        <Rule text={`A job can have up to ${MAX_TRACKS} tracks.`} />
      ) : (
        <>
          {hosted.length > 0 && onHosted && (
            <div className={cn('presets')} role="group" aria-label={`Tracks of ${cell}`}>
              <p className={cn('or')}>{`Tracks for ${cell} provided by the site`}</p>
              {hosted.map((t) => {
                const there = hostedHas.includes(t.id) || entries.some((e) => e.hosted === t.id)
                return (
                  <button key={t.id} type="button" className={cn('preset')} disabled={there} onClick={() => onHosted(t)}>
                    <Plus size={14} aria-hidden />
                    <span className={cn('preset-text')}>
                      <span className={cn('preset-title')}>{t.label}</span>
                      {t.note && <span className={cn('preset-note')}>{t.note}</span>}
                    </span>
                    {there && <span className={cn('preset-there')}>added</span>}
                  </button>
                )
              })}
              <p className={cn('or')}>Or your own file</p>
            </div>
          )}
          <label
            className={cn('add-file')}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              onFiles(e.dataTransfer.files)
            }}
          >
            <Upload size={14} aria-hidden /> Choose a BED, bedGraph or bigWig file, or drop one here
            <input type="file" multiple className={cn('visually-hidden')} onChange={(e) => onFiles(e.target.files)} />
          </label>
          <p className={cn('or')}>{`A file can be up to ${maxMb} MB. For a larger bigWig, paste its link here. The server then reads only the region from it.`}</p>
          <form
            className={cn('link-row')}
            onSubmit={(e) => {
              e.preventDefault()
              if (!link) return
              onLink(link)
              setUrl('')
            }}
          >
            <input aria-label="Link to a bigWig file" placeholder="https://… .bigWig" value={url} onChange={(e) => setUrl(e.target.value)} spellCheck={false} autoComplete="off" />
            <button type="submit" disabled={!link}>
              <Link2 size={14} aria-hidden /> Add from the link
            </button>
          </form>
        </>
      )}
    </div>
  )
}
