import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { addTrack, type ApiError, asked } from '../../api'
import { Dialog } from '../../components/Dialog'
import { pending } from '../../components/upload/entry'
import { chosen, useTrackEntries } from '../../components/tracks/entries'
import { TrackPicker } from '../../components/tracks/TrackPicker'
import { scoped } from '../../lib/css'
import sheet from './tracks-card.module.css'

const cn = scoped(sheet)

/**
 * The dialog that adds tracks to a finished job. It has the tracks step of the Your own data
 * dialog. A track sent to a shared job goes to a private copy of the job, and the following ones
 * to that copy.
 * @param url the page path of the job
 * @param where the cell type and the region of the job, which the server checks a track against
 * @param has the colours of the tracks the job holds
 * @param hostedHas the ids of the tracks of the site that the job holds
 * @param onAdded takes the page path of the job that holds the new tracks
 */
export function AddTrackDialog({
  url,
  where,
  has,
  hostedHas = [],
  onAdded,
  onClose,
}: {
  url: string
  where: { cell: string; region: string }
  has: number[]
  hostedHas?: string[]
  onAdded: (url: string) => void
  onClose: () => void
}) {
  const shared = url.startsWith('/jobs/')
  // The tracks the site holds for the cell type of the job. Your own cell type has none.
  const catalog = useQuery(asked.catalog())
  const hosted = catalog.data?.cell_types[where.cell]?.tracks ?? []
  const tracks = useTrackEntries(where, [], has)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const ready = chosen(tracks.entries)
  const checking = tracks.entries.some(pending)
  const blocked = tracks.entries.find((e) => !pending(e) && !e.result?.ok)
  const add = async () => {
    setBusy(true)
    setError('')
    let at = url
    try {
      for (const t of ready) at = (await addTrack(at, t.upload.id, t.name, t.colour)).url
      onAdded(at)
    } catch (e) {
      // A track that reached a private copy before the refusal is there. The page moves to the copy.
      if (at !== url) return onAdded(at)
      setError((e as ApiError).message)
      setBusy(false)
    }
  }
  return (
    <Dialog
      id="track-add-title"
      name={cn('add-dialog')}
      title="Add a track"
      sub={shared ? 'The track is added to a private copy of this job. Your files are private and are deleted after 14 days.' : 'The track is added to this job. Your files are private and are deleted after 14 days.'}
      onClose={onClose}
      inBody
    >
      <div className="dialog-body">
        <TrackPicker entries={tracks.entries} onFiles={tracks.addFiles} onLink={tracks.addLink} onChange={tracks.change} onRemove={tracks.remove} hosted={hosted} hostedHas={hostedHas} onHosted={tracks.addHosted} cell={where.cell} has={has.length} />
      </div>
      <footer className="dialog-foot">
        <p className={cn(`foot-note${error || blocked ? ' bad' : ''}`)} role={error ? 'alert' : undefined}>
          {error || (blocked ? `Fix or remove ${blocked.name} to continue.` : checking ? 'Checking the files.' : shared && ready.length ? 'Every visitor who sends the same request gets this job. The track is therefore added to your own copy of it, which has the same structures and its own link.' : '')}
        </p>
        <button type="button" className="secondary" onClick={onClose}>
          Cancel
        </button>
        <button type="button" className="primary" disabled={busy || checking || !!blocked || ready.length === 0} onClick={() => void add()}>
          {busy ? 'Adding' : ready.length > 1 ? `Add ${ready.length} tracks` : 'Add the track'}
        </button>
      </footer>
    </Dialog>
  )
}
