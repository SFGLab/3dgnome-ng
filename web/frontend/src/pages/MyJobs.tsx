import { ArrowRight, Download, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api } from '../api'
import { served } from '../base'
import { Dialog } from '../components/Dialog'
import { forgetJob, type RecentJob } from '../myjobs/recent'
import { useJobStates } from '../myjobs/useJobStates'
import { useRecentJobs } from '../myjobs/useRecentJobs'
import { ROUTES } from '../routes'
import { SyncPanel } from '../myjobs/SyncPanel'
import { syncState, useSyncStatus } from '../myjobs/sync'
import '../styles/doc.css'
import { scoped } from '../lib/css'
import sheet from './myjobs.module.css'

const cn = scoped(sheet)

const when = new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium', timeStyle: 'short' })

/**
 * Asks before a job leaves the list. A private job is deleted on the server first and stays on the
 * list when the server refuses. Escape and the first button close the dialog.
 * @param shared the list is shared by a sync code that takes this job
 */
function RemoveDialog({ job, shared, onClose }: { job: RecentJob; shared: boolean; onClose: () => void }) {
  const own = job.url.startsWith('/p/')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const remove = () => {
    setBusy(true)
    setError('')
    ;(own ? api.deletePrivate(job.url) : Promise.resolve()).then(
      () => {
        forgetJob(job.url)
        onClose()
      },
      (e: Error) => {
        setError(e.message)
        setBusy(false)
      },
    )
  }
  return (
    <Dialog id="job-remove-title" name={cn('remove-dialog')} title={own ? 'Delete this job' : 'Remove this job from the list'} sub={job.name || job.label} onClose={onClose} closeButton={false} inBody>
      <div className="dialog-body">
        {own ? (
          <p>This job was built from files that you uploaded. Deleting it removes the job, its results and those files from the server. This cannot be undone and the link to the job will stop working.</p>
        ) : (
          <p>This job was built from data hosted on the site and contains none of your files. It is removed from your list only. The job stays on the server and its link keeps working.</p>
        )}
        {shared && <p>Your list is synced with a sync code. The job is also removed from the list on every computer that uses the code.</p>}
        {error && (
          <p className={cn('remove-error')} role="alert">
            {error}
          </p>
        )}
      </div>
      <footer className="dialog-foot">
        <button type="button" className="secondary" autoFocus onClick={onClose}>
          Keep the job
        </button>
        <button type="button" className="danger" disabled={busy} onClick={remove}>
          {own ? 'Delete the job' : 'Remove from the list'}
        </button>
      </footer>
    </Dialog>
  )
}

/** The jobs of this browser, newest first, with their state, the sync of the list, the removal of a job and the export. */
export function MyJobs() {
  const jobs = useRecentJobs()
  const [params, setParams] = useSearchParams()
  const [asked, setAsked] = useState<RecentJob | null>(null)
  useSyncStatus()
  const sync = syncState()
  const states = useJobStates(jobs)
  return (
    <div className={cn('doc-page my-jobs')}>
      <div className="reading">
        <header className="page-head">
          <h1>My jobs</h1>
          <p className="lead">
            {sync
              ? 'Your jobs, newest first. The list is shared with every computer that has its sync code.'
              : 'The jobs started in this browser, newest first. The list is stored in this browser only. A sync code shares it with your other computers.'}
          </p>
        </header>
        <SyncPanel initialCode={params.get('sync') ?? ''} onCodeUsed={() => setParams({}, { replace: true })} />
        {jobs.length === 0 ? (
          <div className={cn('no-jobs')}>
            <p>You have no jobs in this browser yet.</p>
            <Link className="button primary" to={ROUTES.model}>
              Model a region <ArrowRight size={16} aria-hidden />
            </Link>
          </div>
        ) : (
          <>
            <table className={cn('jobs-table')}>
              <thead>
                <tr>
                  <th>Job</th>
                  <th>State</th>
                  <th>Started</th>
                  <th aria-label="Remove" />
                </tr>
              </thead>
              <tbody>
                {jobs.map((j, i) => (
                  <tr key={j.url}>
                    <td>
                      <Link to={j.url} reloadDocument>
                        {j.name || j.label}
                      </Link>
                      {j.name && <span className={cn('job-label')}>{j.label}</span>}
                      {sync && !sync.private && j.url.startsWith('/p/') && <span className={cn('job-label')}>private, on this computer only</span>}
                    </td>
                    <td>{states[i]?.missing ? 'removed or not found' : states[i]?.text}</td>
                    <td>{when.format(j.at)}</td>
                    <td className={cn('job-remove')}>
                      <button type="button" className={cn('remove-button')} aria-label={`Remove ${j.name || j.label}`} title="Remove" onClick={() => setAsked(j)}>
                        <Trash2 size={16} aria-hidden />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <form className={cn('jobs-export')} method="post" action={served('/api/export')}>
              <input type="hidden" name="jobs" value={JSON.stringify(jobs)} />
              <div>
                <h2>Your data</h2>
                <p>You can download everything as one ZIP file. It contains this list, the request and the result files of every job and the files that you uploaded for your private jobs.</p>
              </div>
              <button type="submit" className={cn('export-button')}>
                <Download size={14} aria-hidden /> Export my data
              </button>
            </form>
          </>
        )}
      </div>
      {asked && <RemoveDialog job={asked} shared={sync !== null && (sync.private || !asked.url.startsWith('/p/'))} onClose={() => setAsked(null)} />}
    </div>
  )
}
