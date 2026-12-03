import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes, useNavigate } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { mockApi } from '../test/api'
import { checkCopy } from '../test/copy'
import { ANNOTATIONS, GENES, KEY, PICKS, STRUCTURE, SUMMARY_DONE } from '../test/job'
import { recentJobs } from '../myjobs/recent'
import { Job } from './Job'

function Back() {
  const navigate = useNavigate()
  return (
    <button type="button" onClick={() => navigate(-1)}>
      history back
    </button>
  )
}

function renderJob(path = `/jobs/${KEY}`, back = false) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route path="/jobs/:key" element={<Job kind="jobs" pollMs={50} />} />
          <Route path="/p/:key" element={<Job kind="p" pollMs={50} />} />
        </Routes>
        {back && <Back />}
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('Job explorer', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    localStorage.clear()
  })

  it('shows the tabs of a done job with their counts', async () => {
    mockApi([[/summary$/, () => [200, SUMMARY_DONE]]])
    renderJob()
    const tabs = await screen.findByRole('tablist')
    expect(within(tabs).getAllByRole('tab').map((t) => t.textContent)).toEqual(['Structure', 'Genes312', 'Contact map', 'Loops182', 'Log'])
  })

  it('shows the page of a missing address for a job the site does not have, shared or private', async () => {
    for (const path of ['/jobs/sdfsdfd', '/p/werewwerwe']) {
      const f = mockApi([[/summary$/, () => [404, { detail: 'Not Found' }]]])
      const view = renderJob(path)
      expect(await screen.findByRole('heading', { level: 1, name: 'No structure at this address' })).toBeInTheDocument()
      expect(screen.getByText('404')).toBeInTheDocument()
      // The site asks once. A job that is not there is not asked for again.
      expect(f.mock.calls.filter(([u]) => String(u).endsWith('/summary'))).toHaveLength(1)
      view.unmount()
      vi.unstubAllGlobals()
    }
  })

  it('keeps the message of the server for a failure that is not a missing job', async () => {
    mockApi([[/summary$/, () => [500, { error: 'The results directory cannot be read.' }]]])
    renderJob()
    // Such a failure is asked for again three times before the page gives up.
    expect(await screen.findByText('The results directory cannot be read.', {}, { timeout: 12000 })).toBeInTheDocument()
    expect(screen.queryByText('404')).toBeNull()
  }, 15000)

  it('shows the facts and the files in the side panel', async () => {
    mockApi([[/summary$/, () => [200, SUMMARY_DONE]]])
    renderJob()
    expect(await screen.findByText('Done in 6 min 12 s')).toBeInTheDocument()
    expect(screen.getByText('118 CTCF, 64 RNAPII')).toBeInTheDocument()
    expect(screen.getByText('CTCF and RNAPII')).toBeInTheDocument()
    // Every file the summary lists is a download of the panel.
    for (const f of SUMMARY_DONE.files) expect(screen.getByRole('link', { name: f.name })).toHaveAttribute('href', `/jobs/${KEY}/files/${f.name}`)
    expect(within(screen.getByRole('list', { name: 'Structure files' })).getAllByRole('listitem')).toHaveLength(SUMMARY_DONE.models.length)
    // Every file in one archive is the Download all button of the tabs. The list does not repeat it.
    expect(screen.queryByRole('link', { name: /all files, zip/ })).not.toBeInTheDocument()
  })

  it('lists the HiCDiffusion prediction of a job that kept it among the files', async () => {
    mockApi([[/summary$/, () => [200, { ...SUMMARY_DONE, files: [...SUMMARY_DONE.files, { name: 'hicdiffusion.bedpe', size: 1_700_000 }] }]]])
    renderJob()
    expect(await screen.findByRole('link', { name: /hicdiffusion\.bedpe/ })).toHaveAttribute('href', `/jobs/${KEY}/files/hicdiffusion.bedpe`)
  })

  it('folds the facts and the files of the side panel behind a button, for a narrow screen', async () => {
    mockApi([[/summary$/, () => [200, SUMMARY_DONE]]])
    const { container } = renderJob()
    const toggle = await screen.findByRole('button', { name: 'Details and files' })
    // The styles show the button and hide the folded parts on a narrow screen alone.
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(container.querySelector('.job-side')).toHaveClass('folded')
    fireEvent.click(toggle)
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    expect(container.querySelector('.job-side')).not.toHaveClass('folded')
  })

  it('survives a browser whose scroll returns a promise when the structure changes', async () => {
    const scroll = vi.fn(() => Promise.resolve())
    const before = Element.prototype.scrollIntoView
    Element.prototype.scrollIntoView = scroll as unknown as typeof before
    try {
      mockApi([[/summary$/, () => [200, SUMMARY_DONE]]])
      renderJob()
      await screen.findByText('Done in 6 min 12 s')
      fireEvent.click(screen.getByRole('button', { name: 'Next structure' }))
      fireEvent.click(screen.getByRole('button', { name: 'Next structure' }))
      expect(scroll).toHaveBeenCalled()
      expect(screen.getByLabelText('Structure')).toHaveValue('3')
    } finally {
      Element.prototype.scrollIntoView = before
    }
  })

  it('names own loops and an uploaded contact map in the side panel', async () => {
    const own = { ...SUMMARY_DONE, request: { ...SUMMARY_DONE.request, cell_type: 'own', own: { loops: ['CTCF', 'H3K27ac'], anchors: false, contacts: true, enhancers: false } } }
    mockApi([[/summary$/, () => [200, own]]])
    renderJob()
    expect(await screen.findByText('CTCF and H3K27ac, your files')).toBeInTheDocument()
    expect(screen.getByText('your map')).toBeInTheDocument()
  })

  it('names the listed cell type your own cell type took its loops from', async () => {
    const own = { ...SUMMARY_DONE, request: { ...SUMMARY_DONE.request, cell_type: 'own', factors: 'CTCF', own: { loops: [], anchors: false, contacts: true, enhancers: false, loops_from: 'H1ESC' } } }
    mockApi([[/summary$/, () => [200, own]]])
    renderJob()
    expect(await screen.findByText('CTCF of H1ESC')).toBeInTheDocument()
  })

  it('goes back to the previous tab with the browser', async () => {
    mockApi([[/summary$/, () => [200, SUMMARY_DONE]]])
    renderJob(`/jobs/${KEY}`, true)
    fireEvent.click(await screen.findByRole('tab', { name: /Genes/ }))
    fireEvent.click(screen.getByRole('tab', { name: /Loops/ }))
    fireEvent.click(screen.getByRole('button', { name: 'history back' }))
    await waitFor(() => expect(screen.getByRole('tab', { name: /Genes/ })).toHaveAttribute('aria-selected', 'true'))
  })

  it('opens with the gene named in the link selected', async () => {
    mockApi([[/summary$/, () => [200, SUMMARY_DONE]], [/genes$/, () => [200, GENES]]])
    renderJob(`/jobs/${KEY}?tab=genes&gene=DHRS3`)
    const row = await screen.findByRole('row', { name: /DHRS3/ })
    expect(row).toHaveClass('selected')
  })

  it('opens the comparison named in the link', async () => {
    mockApi([[/summary$/, () => [200, SUMMARY_DONE]]])
    renderJob(`/jobs/${KEY}?compare=${encodeURIComponent('/jobs/cccc3333dddd4444')}`)
    expect(await screen.findByText('Link rotation and zoom')).toBeInTheDocument()
  })

  it('opens on the medoid of the ensemble, moves between structures and to the picks', async () => {
    const f = mockApi([[/summary$/, () => [200, SUMMARY_DONE]], [/picks$/, () => [200, PICKS]], [/structure\/\d+$/, () => [200, STRUCTURE]], [/annotations$/, () => [200, ANNOTATIONS]], [/genes$/, () => [200, GENES]]])
    renderJob()
    const select = await screen.findByLabelText('Structure')
    await waitFor(() => expect(select).toHaveValue('17'))
    expect(within(select).getByRole('option', { name: '17 of 100, medoid' })).toBeInTheDocument()
    expect(within(select).getByRole('option', { name: '16 of 100' })).toBeInTheDocument()
    // The model of the first view is the medoid. Structure 1 is not asked for on the way.
    await waitFor(() => expect(f.mock.calls.some(([u]) => String(u).endsWith('/structure/17'))).toBe(true))
    expect(f.mock.calls.some(([u]) => String(u).endsWith('/structure/1'))).toBe(false)
    fireEvent.click(screen.getByRole('button', { name: 'Next structure' }))
    expect(select).toHaveValue('18')
    fireEvent.click(screen.getByRole('button', { name: 'Previous structure' }))
    expect(select).toHaveValue('17')
    fireEvent.click(screen.getByRole('button', { name: 'Most compact' }))
    await waitFor(() => expect(select).toHaveValue('42'))
    fireEvent.click(screen.getByRole('button', { name: 'Medoid' }))
    await waitFor(() => expect(select).toHaveValue('17'))
  })

  it('opens on the first structure of a job whose medoid the server cannot give', async () => {
    mockApi([[/summary$/, () => [200, SUMMARY_DONE]], [/picks$/, () => [500, { error: 'no picks' }]]])
    renderJob()
    const select = await screen.findByLabelText('Structure')
    await waitFor(() => expect(screen.getByRole('tabpanel').querySelector('[aria-busy="true"]')).toBeNull())
    expect(select).toHaveValue('1')
  })

  it('shows a queued job and its tabs once it is done, without a reload', async () => {
    let calls = 0
    mockApi([[/summary$/, () => [200, ++calls < 3 ? { ...SUMMARY_DONE, state: 'queued', ahead: 2, models: [], structures: 0 } : SUMMARY_DONE]]])
    renderJob()
    expect(await screen.findByText('Queued, 2 jobs ahead')).toBeInTheDocument()
    expect(await screen.findByRole('tablist', {}, { timeout: 3000 })).toBeInTheDocument()
  })

  it('shows the progress of a running job and its status log', async () => {
    const running = {
      ...SUMMARY_DONE,
      state: 'running',
      stage: 'modelling',
      models: [],
      structures: 0,
      structures_done: 2,
      structures_asked: 5,
      stages: [
        { stage: 'queued', at: 1000 },
        { stage: 'inputs', at: 1012 },
        { stage: 'modelling', at: 1020 },
      ],
      now: 1050,
      log_recent: 'structure 1 written\nstructure 2 written',
    }
    mockApi([[/summary$/, () => [200, running]]])
    const { container } = render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter initialEntries={[`/jobs/${KEY}`]}>
          <Routes>
            <Route path="/jobs/:key" element={<Job kind="jobs" pollMs={100000} />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )
    const bar = await screen.findByRole('progressbar', { name: 'Progress of the job' })
    // The inputs are 5 and two fifths of the 85 of modelling are 34, together 39.
    expect(bar).toHaveAttribute('aria-valuenow', '39')
    expect(screen.getByText('Modelling the structures, 2 of 5 written')).toBeInTheDocument()
    // Every stage of the job, each with the time it took, 12 s in the queue, 8 s on the inputs and
    // 30 s of modelling so far. The stage to come has no time.
    const log = screen.getByRole('list', { name: 'Stages of the job' })
    const rows = within(log).getAllByRole('listitem')
    expect(rows.map((li) => li.textContent)).toEqual(['Queued12 s', 'Building the inputs8 s', 'Modelling the structures30 s', 'Marking promoters and enhancers'])
    expect(rows.map((li) => li.className)).toEqual(['done', 'done', 'now', 'next'])
    expect(rows[2]).toHaveAttribute('aria-current', 'step')
    expect(rows[2].querySelector('.stage-spinner')).not.toBeNull()
    expect(rows[3].querySelector('.status-time')).toBeNull()
    expect(screen.getByText(/structure 2 written/)).toBeInTheDocument()
    expect(screen.getByLabelText('End of the engine log')).toBeInTheDocument()
    expect(checkCopy(container)).toEqual([])
  })

  it('heads a waiting job with the region of the request in megabases', async () => {
    const waiting = { ...SUMMARY_DONE, state: 'queued', stage: null, region: null, ahead: 2, models: [], structures: 0, stages: [{ stage: 'queued', at: 1000 }], now: 1754, request: { ...SUMMARY_DONE.request, region: 'chr3:120,184,079-140,184,000' } }
    mockApi([[/summary$/, () => [200, waiting]]])
    renderJob()
    expect(await screen.findByText('Waiting in the queue behind 2 jobs')).toBeInTheDocument()
    // The whole coordinates do not fit the panel on one line. They are on the line under the heading.
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('GM12878 chr3:120.184-140.184 Mb')
    expect(screen.getByText(/chr3:120,184,079-140,184,000/)).toBeInTheDocument()
    const rows = within(screen.getByRole('list', { name: 'Stages of the job' })).getAllByRole('listitem')
    expect(rows.map((li) => li.textContent)).toEqual(['Queued12 min 34 s', 'Building the inputs', 'Modelling the structures', 'Marking promoters and enhancers'])
    expect(rows.map((li) => li.className)).toEqual(['now', 'next', 'next', 'next'])
    // No engine runs yet. The box of its log is not shown.
    expect(screen.queryByLabelText('End of the engine log')).toBeNull()
  })

  it('shows a failed job with its error and log', async () => {
    mockApi([[/summary$/, () => [200, { ...SUMMARY_DONE, state: 'failed', error: 'RuntimeError: engine exploded', log_tail: 'line 1\nengine exploded', models: [] }]]])
    renderJob()
    expect(await screen.findByText('RuntimeError: engine exploded')).toBeInTheDocument()
    expect(document.querySelector('pre.log-tail')?.textContent).toBe('line 1\nengine exploded')
  })

  it('links to the form filled with the request of the job', async () => {
    mockApi([[/summary$/, () => [200, SUMMARY_DONE]]])
    renderJob()
    expect(await screen.findByRole('link', { name: /New job from this request/ })).toHaveAttribute('href', `/model?from=${encodeURIComponent(`/jobs/${KEY}`)}`)
  })

  it('renames the job in this browser', async () => {
    mockApi([[/summary$/, () => [200, SUMMARY_DONE]]])
    renderJob()
    fireEvent.click(await screen.findByRole('button', { name: /Rename job/ }))
    fireEvent.change(screen.getByLabelText('Job name'), { target: { value: 'TNFRSF8 with RNAPII loops' } })
    fireEvent.keyDown(screen.getByLabelText('Job name'), { key: 'Enter' })
    expect(await screen.findByRole('heading', { level: 1, name: 'TNFRSF8 with RNAPII loops' })).toBeInTheDocument()
    expect(recentJobs()[0]).toMatchObject({ url: `/jobs/${KEY}`, name: 'TNFRSF8 with RNAPII loops' })
  })

  it('reads a private job under /api/p', async () => {
    const f = mockApi([[/summary$/, () => [200, SUMMARY_DONE]]])
    renderJob(`/p/${KEY}`)
    await screen.findByRole('tablist')
    expect(f.mock.calls.some(([u]) => String(u) === `/api/p/${KEY}/summary`)).toBe(true)
  })

  it('keeps to the writing rules', async () => {
    mockApi([[/summary$/, () => [200, SUMMARY_DONE]]])
    const { container } = renderJob()
    await screen.findByRole('tablist')
    expect(checkCopy(container)).toEqual([])
  })
})
