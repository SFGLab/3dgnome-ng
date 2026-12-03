import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { recentJobs, rememberJob, removedJobs } from '../myjobs/recent'
import { resetSync, syncState } from '../myjobs/sync'
import { mockApi } from '../test/api'
import { checkCopy } from '../test/copy'
import { mockLists } from '../test/lists'
import { MyJobs } from './MyJobs'

function renderPage(path = '/jobs') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <MyJobs />
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('My jobs', () => {
  beforeEach(() => {
    mockApi([
      [/^\/api\/jobs\/states$/, (_u, init) => {
        const asked: string[] = JSON.parse(String(init?.body)).jobs
        return [200, { states: Object.fromEntries(asked.map((url) => [url, url.endsWith('aaaa1111bbbb2222') ? { state: 'done', stage: 'done' } : { state: 'running', stage: 'modelling' }])) }]
      }],
    ])
  })
  afterEach(() => {
    resetSync()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    localStorage.clear()
  })

  it('says so when this browser has no jobs', () => {
    const { container } = renderPage()
    expect(screen.getByText('You have no jobs in this browser yet.')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /Model a region/ })).toHaveAttribute('href', '/model')
    expect(checkCopy(container)).toEqual([])
  })

  it('lists the jobs of this browser with their state', async () => {
    rememberJob({ url: '/jobs/aaaa1111bbbb2222', label: 'GM12878 chr1:11.5-12.6 Mb', name: '', at: Date.UTC(2026, 10, 12, 9, 30) })
    rememberJob({ url: '/p/privatetoken123', label: 'H1ESC chr7:27.0-27.4 Mb', name: 'HOXA run', at: Date.UTC(2026, 10, 12, 10, 0) })
    const { container } = renderPage()
    const rows = screen.getAllByRole('row').slice(1)
    expect(rows).toHaveLength(2)
    expect(within(rows[0]).getByRole('link', { name: 'HOXA run' })).toHaveAttribute('href', '/p/privatetoken123')
    expect(await within(rows[0]).findByText('running, modelling stage')).toBeInTheDocument()
    expect(await within(rows[1]).findByText('done')).toBeInTheDocument()
    expect(within(rows[1]).getByText('GM12878 chr1:11.5-12.6 Mb')).toBeInTheDocument()
    expect(checkCopy(container)).toEqual([])
  })

  it('asks the states of every job of the list in one request', async () => {
    rememberJob({ url: '/jobs/aaaa1111bbbb2222', label: 'GM12878 chr1:11.5-12.6 Mb', name: '', at: 1 })
    rememberJob({ url: '/p/privatetoken123', label: 'H1ESC chr7:27.0-27.4 Mb', name: 'HOXA run', at: 2 })
    renderPage()
    await screen.findByText('running, modelling stage')
    const fetched = vi.mocked(fetch).mock.calls.filter(([u]) => String(u).includes('/api/jobs/'))
    expect(fetched).toHaveLength(1)
    expect(String(fetched[0][0])).toContain('/api/jobs/states')
    expect(JSON.parse(String(fetched[0][1]?.body)).jobs.sort()).toEqual(['/jobs/aaaa1111bbbb2222', '/p/privatetoken123'])
  })

  it('removes a shared job from the list after the dialog and deletes nothing on the server', async () => {
    rememberJob({ url: '/jobs/aaaa1111bbbb2222', label: 'GM12878 chr1:11.5-12.6 Mb', name: '', at: 1 })
    rememberJob({ url: '/jobs/cccc3333dddd4444', label: 'H1ESC chr7:27.0-27.4 Mb', name: '', at: 2 })
    renderPage()
    fireEvent.click(screen.getByRole('button', { name: 'Remove GM12878 chr1:11.5-12.6 Mb' }))
    const dialog = screen.getByRole('dialog', { name: 'Remove this job from the list' })
    expect(within(dialog).getByText('GM12878 chr1:11.5-12.6 Mb')).toBeInTheDocument()
    expect(within(dialog).getByText(/The job stays on the server and its link keeps working/)).toBeInTheDocument()
    expect(within(dialog).queryByText(/sync code/)).not.toBeInTheDocument()
    expect(checkCopy(dialog)).toEqual([])
    fireEvent.click(within(dialog).getByRole('button', { name: 'Keep the job' }))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(recentJobs()).toHaveLength(2)
    fireEvent.click(screen.getByRole('button', { name: 'Remove GM12878 chr1:11.5-12.6 Mb' }))
    fireEvent.click(screen.getByRole('button', { name: 'Remove from the list' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(recentJobs().map((j) => j.url)).toEqual(['/jobs/cccc3333dddd4444'])
    expect(screen.getAllByRole('row').slice(1)).toHaveLength(1)
    expect(removedJobs()['/jobs/aaaa1111bbbb2222']).toBeGreaterThan(0)
    expect(vi.mocked(fetch).mock.calls.filter(([, init]) => init?.method === 'DELETE')).toHaveLength(0)
  })

  it('deletes a private job on the server before it leaves the list', async () => {
    const fetched = mockApi([
      [/^\/api\/jobs\/states$/, () => [200, { states: {} }]],
      [/^\/api\/p\/privatetoken123$/, (_u, init) => (init?.method === 'DELETE' ? [204, {}] : [200, { state: 'done' }])],
    ])
    rememberJob({ url: '/p/privatetoken123', label: 'H1ESC chr7:27.0-27.4 Mb', name: 'HOXA run', at: 2 })
    renderPage()
    fireEvent.click(screen.getByRole('button', { name: 'Remove HOXA run' }))
    const dialog = screen.getByRole('dialog', { name: 'Delete this job' })
    expect(within(dialog).getByText(/Deleting it removes the job, its results and those files from the server/)).toBeInTheDocument()
    expect(checkCopy(dialog)).toEqual([])
    fireEvent.click(within(dialog).getByRole('button', { name: 'Delete the job' }))
    await waitFor(() => expect(recentJobs()).toEqual([]))
    expect(fetched.mock.calls.filter(([u, init]) => init?.method === 'DELETE' && String(u).endsWith('/api/p/privatetoken123'))).toHaveLength(1)
    expect(screen.getByText('You have no jobs in this browser yet.')).toBeInTheDocument()
  })

  it('keeps a private job on the list when the server refuses the deletion', async () => {
    mockApi([
      [/^\/api\/jobs\/states$/, () => [200, { states: {} }]],
      [/^\/api\/p\/privatetoken123$/, () => [500, { error: 'The server could not delete the job.' }]],
    ])
    rememberJob({ url: '/p/privatetoken123', label: 'H1ESC chr7:27.0-27.4 Mb', name: '', at: 2 })
    renderPage()
    fireEvent.click(screen.getByRole('button', { name: 'Remove H1ESC chr7:27.0-27.4 Mb' }))
    fireEvent.click(screen.getByRole('button', { name: 'Delete the job' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('The server could not delete the job.')
    expect(recentJobs()).toHaveLength(1)
    expect(screen.getByRole('button', { name: 'Delete the job' })).toBeEnabled()
  })

  it('counts a private job that the server no longer has as deleted', async () => {
    mockApi([
      [/^\/api\/jobs\/states$/, () => [200, { states: {} }]],
      [/^\/api\/p\/privatetoken123$/, () => [404, {}]],
    ])
    rememberJob({ url: '/p/privatetoken123', label: 'H1ESC chr7:27.0-27.4 Mb', name: '', at: 2 })
    renderPage()
    fireEvent.click(screen.getByRole('button', { name: 'Remove H1ESC chr7:27.0-27.4 Mb' }))
    fireEvent.click(screen.getByRole('button', { name: 'Delete the job' }))
    await waitFor(() => expect(recentJobs()).toEqual([]))
  })

  it('says in the dialog that a shared list loses the job on every computer', async () => {
    mockLists({ 'K7M2-9QXD-4THP-W3RZ': { private: false, jobs: [] } })
    localStorage.setItem('gnome3d.sync', JSON.stringify({ code: 'K7M2-9QXD-4THP-W3RZ', private: false }))
    rememberJob({ url: '/jobs/aaaa1111bbbb2222', label: 'GM12878 chr1', name: '', at: 1 })
    rememberJob({ url: '/p/privatetoken123', label: 'H1ESC chr7', name: '', at: 2 })
    renderPage()
    fireEvent.click(await screen.findByRole('button', { name: 'Remove GM12878 chr1' }))
    expect(screen.getByText('Your list is synced with a sync code. The job is also removed from the list on every computer that uses the code.')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Keep the job' }))
    fireEvent.click(screen.getByRole('button', { name: 'Remove H1ESC chr7' }))
    expect(screen.queryByText(/The job leaves the list on every computer/)).not.toBeInTheDocument()
  })

  it('exports the list as a form posted to the server', () => {
    rememberJob({ url: '/jobs/aaaa1111bbbb2222', label: 'GM12878 chr1:11.5-12.6 Mb', name: '', at: 1 })
    rememberJob({ url: '/p/privatetoken123', label: 'H1ESC chr7:27.0-27.4 Mb', name: 'HOXA run', at: 2 })
    const { container } = renderPage()
    const button = screen.getByRole('button', { name: /Export my data/ })
    const form = button.closest('form')!
    expect(form).toHaveAttribute('method', 'post')
    expect(form).toHaveAttribute('action', '/api/export')
    const sent = JSON.parse((form.querySelector('input[name="jobs"]') as HTMLInputElement).value)
    expect(sent.map((j: { url: string }) => j.url)).toEqual(['/p/privatetoken123', '/jobs/aaaa1111bbbb2222'])
    expect(screen.getByRole('heading', { name: 'Your data' })).toBeInTheDocument()
    expect(checkCopy(container)).toEqual([])
  })

  it('offers no export without a job', () => {
    renderPage()
    expect(screen.queryByRole('button', { name: /Export my data/ })).not.toBeInTheDocument()
  })

  it('shows the empty state when storage throws', () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    renderPage()
    expect(screen.getByText('You have no jobs in this browser yet.')).toBeInTheDocument()
  })

  it('offers a sync code and a place to enter one, with no jobs too', () => {
    const { container } = renderPage()
    expect(screen.getByRole('heading', { name: 'Your jobs on every computer' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Get a sync code' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Enter a code' })).toBeInTheDocument()
    expect(checkCopy(container)).toEqual([])
  })

  it('makes a code, private jobs left out unless the box is ticked', async () => {
    const { lists } = mockLists()
    rememberJob({ url: '/jobs/aaaa1111bbbb2222', label: 'GM12878 chr1', name: '', at: 1 })
    rememberJob({ url: '/p/privatetoken123', label: 'H1ESC chr7', name: '', at: 2 })
    const { container } = renderPage()
    fireEvent.click(screen.getByRole('button', { name: 'Get a sync code' }))
    expect(screen.getByRole('checkbox', { name: /Include private jobs/ })).not.toBeChecked()
    expect(checkCopy(container)).toEqual([])
    fireEvent.click(screen.getByRole('button', { name: 'Create the code' }))
    expect(await screen.findByLabelText('Sync code')).toHaveTextContent('AAAA-BBBB-CCCC-DDDD')
    expect(screen.getByRole('heading', { name: 'This list is synced' })).toBeInTheDocument()
    expect(screen.getByText('Private jobs stay on this computer. They are not on the shared list.')).toBeInTheDocument()
    expect(screen.getByText('private, on this computer only')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Copy code' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Copy link' })).toBeInTheDocument()
    expect(lists['AAAA-BBBB-CCCC-DDDD'].jobs.map((j) => j.url)).toEqual(['/jobs/aaaa1111bbbb2222'])
    expect(checkCopy(container)).toEqual([])
  })

  it('shows what a typed code holds, then joins it', async () => {
    mockLists({ 'K7M2-9QXD-4THP-W3RZ': { private: false, jobs: [{ url: '/jobs/far0000000000000', label: 'HFFc6 chr2', name: 'From the lab', at: 5 }] } })
    rememberJob({ url: '/jobs/aaaa1111bbbb2222', label: 'GM12878 chr1', name: '', at: 1 })
    const { container } = renderPage()
    fireEvent.click(screen.getByRole('button', { name: 'Enter a code' }))
    const input = screen.getByRole('textbox', { name: 'Sync code' })
    expect(screen.getByRole('button', { name: 'Join this list' })).toBeDisabled()
    fireEvent.change(input, { target: { value: 'k7m29qxd4thpw3rz' } })
    expect(input).toHaveValue('K7M2-9QXD-4THP-W3RZ')
    expect(await screen.findByText('This list has 1 job. Private jobs are not on it. 1 job of this computer will be added to it.')).toBeInTheDocument()
    expect(checkCopy(container)).toEqual([])
    fireEvent.click(screen.getByRole('button', { name: 'Join this list' }))
    expect(await screen.findByRole('link', { name: 'From the lab' })).toHaveAttribute('href', '/jobs/far0000000000000')
    expect(syncState()?.code).toBe('K7M2-9QXD-4THP-W3RZ')
    expect(screen.getAllByRole('row').slice(1)).toHaveLength(2)
  })

  it('says so for a code no list has', async () => {
    mockLists()
    renderPage()
    fireEvent.click(screen.getByRole('button', { name: 'Enter a code' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Sync code' }), { target: { value: '0000-0000-0000-0000' } })
    expect(await screen.findByRole('alert')).toHaveTextContent('No list has this code')
    expect(screen.getByRole('button', { name: 'Join this list' })).toBeDisabled()
  })

  it('opens the form with the code of a link', async () => {
    mockLists({ 'K7M2-9QXD-4THP-W3RZ': { private: true, jobs: [] } })
    renderPage('/jobs?sync=K7M2-9QXD-4THP-W3RZ')
    expect(screen.getByRole('textbox', { name: 'Sync code' })).toHaveValue('K7M2-9QXD-4THP-W3RZ')
    expect(await screen.findByText('This list has 0 jobs. It includes private jobs.')).toBeInTheDocument()
  })

  it('stops syncing after a second step and keeps the jobs', async () => {
    mockLists({ 'K7M2-9QXD-4THP-W3RZ': { private: false, jobs: [{ url: '/jobs/far0000000000000', label: 'HFFc6 chr2', name: '', at: 5 }] } })
    localStorage.setItem('gnome3d.sync', JSON.stringify({ code: 'K7M2-9QXD-4THP-W3RZ', private: false }))
    const { container } = renderPage()
    expect(await screen.findByRole('link', { name: 'HFFc6 chr2' })).toBeInTheDocument()
    // The button is beside the code and its two copy buttons.
    const open = screen.getByRole('button', { name: 'Stop syncing on this computer' })
    expect(open.parentElement).toBe(screen.getByRole('button', { name: 'Copy link' }).parentElement)
    fireEvent.click(open)
    const dialog = screen.getByRole('dialog', { name: 'Stop syncing on this computer' })
    expect(dialog).toHaveTextContent('The jobs stay on this computer and the code keeps working on the others.')
    expect(checkCopy(container)).toEqual([])
    expect(checkCopy(dialog)).toEqual([])
    // Stop syncing is the red button at the end, the place of the action of a dialog. Keep syncing
    // is plain, at the place of Cancel. It has the focus, closes the dialog and changes nothing.
    const [keep, stop] = within(dialog).getAllByRole('button').slice(-2)
    expect(keep).toHaveTextContent('Keep syncing')
    expect(keep).toHaveClass('secondary')
    expect(keep).toHaveFocus()
    expect(stop).toHaveTextContent('Stop syncing')
    expect(stop).toHaveClass('danger')
    fireEvent.click(within(dialog).getByRole('button', { name: 'Keep syncing' }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(syncState()).not.toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Stop syncing on this computer' }))
    fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Stop syncing' }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(screen.getByRole('button', { name: 'Get a sync code' })).toBeInTheDocument()
    expect(syncState()).toBeNull()
    expect(recentJobs()).toHaveLength(1)
  })

  it('says so when the server cannot be reached and keeps the list', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => Promise.reject(new TypeError('offline'))))
    localStorage.setItem('gnome3d.sync', JSON.stringify({ code: 'K7M2-9QXD-4THP-W3RZ', private: false }))
    rememberJob({ url: '/jobs/aaaa1111bbbb2222', label: 'GM12878 chr1', name: '', at: 1 })
    const { container } = renderPage()
    expect(await screen.findByRole('heading', { name: 'The last sync failed' })).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('The server did not answer. The jobs on this computer are unchanged.')
    expect(screen.getByRole('button', { name: /Try again/ })).toBeInTheDocument()
    expect(screen.getAllByRole('row').slice(1)).toHaveLength(1)
    expect(checkCopy(container)).toEqual([])
  })
})
