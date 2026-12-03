import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { jobApi, type Track } from '../../api'
import { drawn, rampAt, TRACK_COLOURS } from '../../components/tracks/palette'
import { recentJobs } from '../../myjobs/recent'
import { mockApi } from '../../test/api'
import { checkCopy } from '../../test/copy'
import { ANNOTATIONS, GENES, KEY, STRUCTURE, SUMMARY_DONE } from '../../test/job'
import { StructureTab } from '../StructureTab'
import { viewValues } from './viewValues'
import { hiddenRows } from '../../lib/hiddenRows'

vi.mock('../Scene', () => ({
  Scene: (p: { colors: string[]; onHover?: (i: number | null, x: number, y: number) => void }) => (
    <div data-testid="scene" data-colors={p.colors.join(' ')}>
      <button type="button" onClick={() => p.onHover?.(1, 10, 10)}>
        point 1
      </button>
    </div>
  ),
}))

const track = (more: Partial<Track>): Track => ({ id: 'track00001', name: 'methylation', kind: 'signal', format: 'bedgraph', colour: 0, range: [0, 1], limits: [0, 1.4], states: [], source: 'm.bedGraph', created: 1, values: [0, 1, null], ...more })
const SIGNAL = track({})
const STATES = track({ id: 'track00002', name: 'ChromHMM', kind: 'states', colour: 1, range: null, limits: null, states: [{ name: 'Quiet', rgb: null }, { name: 'Active', rgb: '#FF0000' }], source: 's.bed', values: [1, null, 0] })
const LOOPS = { ...ANNOTATIONS, loops: [{ factor: 'CTCF', chrom: 'chr1', a: [12_062_000, 12_064_000], b: [12_448_000, 12_450_000], span: 386_000, pets: 7 }] }
const FOUND = { kind: 'signal', format: 'bedgraph', rows: 3, limits: [0, 1], range: [0, 1], states: [], preview: [0.2, 0.8], chroms: ['chr1'] }

function Where() {
  const l = useLocation()
  return <span data-testid="where">{`${l.pathname}${l.search}`}</span>
}

function renderTab(kind: 'jobs' | 'p', tracks: Track[], more: Parameters<typeof mockApi>[0] = []) {
  const fetched = mockApi([
    ...more,
    [/structure\/\d+$/, () => [200, STRUCTURE]],
    [/annotations$/, () => [200, LOOPS]],
    [/genes$/, () => [200, GENES]],
    [/\/tracks$/, (_u, init) => (init?.method === 'POST' ? [201, { url: '/p/copytoken0001', id: 'tracknew01' }] : [200, tracks])],
  ])
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const summary = { ...SUMMARY_DONE, structures: 5, region: 'chr1:11500000-12600000' }
  const view = render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[`/${kind}/${KEY}?tab=structure`]}>
        <Routes>
          <Route path={`/${kind}/${KEY}`} element={<StructureTab api={jobApi(kind, KEY)} summary={summary} selected={2} />} />
          <Route path="/p/copytoken0001" element={<span>the private copy</span>} />
        </Routes>
        <Where />
      </MemoryRouter>
    </QueryClientProvider>,
  )
  return { fetched, client, ...view }
}

describe('the tracks of a job', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    localStorage.clear()
  })

  it('lists the three colourings of every job and offers a first track', async () => {
    const { container } = renderTab('jobs', [])
    const card = await screen.findByRole('region', { name: 'Colour the model by' })
    const choices = within(card).getAllByRole('radio')
    expect(choices.map((c) => c.querySelector('.track-title')?.textContent)).toEqual(['Promoters and enhancers', 'Genomic position', 'Loop factor'])
    expect(choices[0]).toBeChecked()
    expect(within(card).getByText(/You can add your own data along the genome, such as a methylation level/)).toBeInTheDocument()
    expect(within(card).getByRole('button', { name: /Add a track/ })).toBeInTheDocument()
    // The colouring is chosen in the card. The view has no bar of its own.
    expect(screen.queryByRole('group', { name: 'Colour by' })).not.toBeInTheDocument()
    const before = screen.getByTestId('scene').getAttribute('data-colors')
    fireEvent.click(choices[1])
    expect(choices[1]).toBeChecked()
    expect(choices[0]).not.toBeChecked()
    expect(screen.getByTestId('scene').getAttribute('data-colors')).not.toBe(before)
    expect(checkCopy(container)).toEqual([])
  })

  it('lists the tracks with the other colourings, draws each as a row under the loops and colours the model by one', async () => {
    const { container } = renderTab('p', [SIGNAL, STATES])
    const card = await screen.findByRole('region', { name: 'Colour the model by' })
    const methylation = await within(card).findByRole('radio', { name: /methylation/ })
    const hmm = within(card).getByRole('radio', { name: /ChromHMM/ })
    const elements = within(card).getByRole('radio', { name: /Promoters and enhancers/ })
    expect(within(card).getAllByRole('radio')).toHaveLength(5)
    expect(within(card).getByText('signal, 0 to 1')).toBeInTheDocument()
    expect(within(card).getByText('2 states')).toBeInTheDocument()
    expect(screen.getByRole('img', { name: 'methylation over the view' })).toBeInTheDocument()
    expect(screen.getByRole('img', { name: 'ChromHMM over the view' })).toBeInTheDocument()
    expect(elements).toBeChecked()
    const before = screen.getByTestId('scene').getAttribute('data-colors')

    fireEvent.click(methylation)
    expect(methylation).toBeChecked()
    expect(elements).not.toBeChecked()
    const colours = screen.getByTestId('scene').getAttribute('data-colors')!.split(' ')
    expect(colours.slice(0, 2)).toEqual([rampAt(TRACK_COLOURS[0], 0), rampAt(TRACK_COLOURS[0], 1)])
    expect(colours[2]).not.toBe(colours[1])
    const legend = screen.getByRole('list', { name: 'Colours of methylation' })
    expect(within(legend).getByText('no data')).toBeInTheDocument()
    expect(legend.querySelector('li')).toHaveTextContent('01 methylation')
    expect(legend.querySelector('.legend-ramp')).toHaveStyle({ background: `linear-gradient(to right, ${rampAt(TRACK_COLOURS[0], 0)}, ${rampAt(TRACK_COLOURS[0], 0.5)}, ${rampAt(TRACK_COLOURS[0], 1)})` })

    // A row under the loops colours the model by its track too, and the card follows.
    fireEvent.click(screen.getByRole('button', { name: 'Colour the model by ChromHMM' }))
    expect(hmm).toBeChecked()
    expect(methylation).not.toBeChecked()
    const states = screen.getByRole('list', { name: 'Colours of ChromHMM' })
    expect(within(states).getByText('Quiet')).toBeInTheDocument()
    expect(within(states).getByText('Active')).toBeInTheDocument()
    expect(within(states).getByText('no state')).toBeInTheDocument()
    expect(screen.getByTestId('scene').getAttribute('data-colors')!.split(' ')[0]).toBe('#FF0000')

    // A colouring of every job takes the place of the track.
    fireEvent.click(elements)
    expect(screen.getByTestId('scene').getAttribute('data-colors')).toBe(before)
    expect(elements).toBeChecked()
    expect(hmm).not.toBeChecked()
    expect(checkCopy(container)).toEqual([])
  })

  it('draws the loop factor as a row, selects a colouring by a click on its row and hides the rows a visitor unchecks', async () => {
    const end = { factor: 'CTCF', other: [12_448_000, 12_450_000] as [number, number], pets: 7 }
    const anchored = { ...STRUCTURE, anchors: [{ bead: 0, start: 12_062_000, end: 12_064_000, loops: [end] }, { bead: 2, start: 12_448_000, end: 12_450_000, loops: [{ ...end, factor: 'RNAPII' }] }, { bead: 1, start: 12_199_000, end: 12_201_000, loops: [] }] }
    const { container } = renderTab('p', [SIGNAL, STATES], [[/structure\/\d+$/, () => [200, anchored]]])
    const card = await screen.findByRole('region', { name: 'Colour the model by' })
    const factor = within(card).getByRole('radio', { name: /Loop factor/ })
    const hmm = await within(card).findByRole('radio', { name: /ChromHMM/ })
    const row = screen.getByRole('button', { name: 'Colour the model by loop factor' })
    expect([...row.querySelectorAll('[data-testid=anchor]')].map((a) => (a as HTMLElement).style.background)).toEqual(['var(--ctcf)', 'var(--rnapii)'])
    expect(row).toHaveAttribute('aria-pressed', 'false')

    // A click on a row selects its colouring. A second click on the row keeps it.
    fireEvent.click(screen.getByRole('button', { name: 'Colour the model by ChromHMM' }))
    fireEvent.click(screen.getByRole('button', { name: 'Colour the model by ChromHMM' }))
    expect(hmm).toBeChecked()
    fireEvent.click(row)
    expect(factor).toBeChecked()
    expect(hmm).not.toBeChecked()
    expect(row).toHaveAttribute('aria-pressed', 'true')

    const rows = screen.getByRole('button', { name: /^Rows/ })
    fireEvent.click(rows)
    const list = screen.getByRole('group', { name: 'Rows under the loops' })
    expect(within(list).getAllByRole('checkbox').map((c) => [c.closest('label')!.textContent, (c as HTMLInputElement).checked])).toEqual([['Genes', true], ['Enhancers', true], ['Loop factor', true], ['methylation', true], ['ChromHMM', true]])
    fireEvent.click(within(list).getByRole('checkbox', { name: 'methylation' }))
    fireEvent.click(within(list).getByRole('checkbox', { name: 'Genes' }))
    fireEvent.click(within(list).getByRole('checkbox', { name: 'Loop factor' }))
    expect(screen.queryByRole('img', { name: 'methylation over the view' })).not.toBeInTheDocument()
    expect(screen.queryByRole('group', { name: 'Genes' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Colour the model by loop factor' })).not.toBeInTheDocument()
    expect(screen.getByRole('img', { name: 'ChromHMM over the view' })).toBeInTheDocument()
    expect(screen.getByRole('group', { name: 'Enhancers' })).toBeInTheDocument()
    expect(rows).toHaveTextContent('Rows, 2 of 5')
    // A hidden row stays a colouring of the card. The choice is kept for the job.
    expect(within(card).getByRole('radio', { name: /methylation/ })).toBeInTheDocument()
    expect(factor).toBeChecked()
    expect(hiddenRows(`/p/${KEY}`)).toEqual(['track00001', 'genes', 'factor'])
    fireEvent.click(within(list).getByRole('checkbox', { name: 'Genes' }))
    expect(screen.getByRole('group', { name: 'Genes' })).toBeInTheDocument()
    expect(hiddenRows(`/p/${KEY}`)).toEqual(['track00001', 'factor'])
    expect(checkCopy(container)).toEqual([])
  })

  it('says the value of every track on the bead under the pointer', async () => {
    renderTab('p', [SIGNAL, STATES])
    await within(await screen.findByRole('region', { name: 'Colour the model by' })).findByRole('radio', { name: /methylation/ })
    fireEvent.click(screen.getByRole('button', { name: 'point 1' }))
    expect(await screen.findByText('methylation: 1')).toBeInTheDocument()
    expect(screen.getByText('ChromHMM: no data')).toBeInTheDocument()
  })

  it('changes the name, the colour and the scale of a track of a private job', async () => {
    const { fetched } = renderTab('p', [SIGNAL], [[/\/tracks\/track00001$/, (_u, init) => (init?.method === 'PATCH' ? [200, { ...SIGNAL, name: 'CpG' }] : [204, {}])]])
    const card = await screen.findByRole('region', { name: 'Colour the model by' })
    fireEvent.click(await within(card).findByRole('button', { name: 'Edit methylation' }))
    const editor = within(card).getByRole('group', { name: 'Edit methylation' })
    fireEvent.change(within(editor).getByLabelText('Name'), { target: { value: 'CpG' } })
    fireEvent.click(within(editor).getByRole('radio', { name: 'amber' }))
    expect(within(editor).getByText(/The values in this track range from 0 to 1.4\./)).toBeInTheDocument()
    expect(within(editor).getByRole('group', { name: 'Colour scale' })).toBeInTheDocument()
    fireEvent.click(within(editor).getByRole('button', { name: 'Use this range' }))
    expect(within(editor).getByLabelText('Dark end')).toHaveValue('1.4')
    fireEvent.click(within(editor).getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(within(card).queryByRole('group', { name: 'Edit methylation' })).not.toBeInTheDocument())
    const sent = fetched.mock.calls.find(([, init]) => init?.method === 'PATCH')!
    const body = sent[1]!.body as FormData
    expect(String(sent[0])).toBe(`/api/p/${KEY}/tracks/track00001`)
    expect([body.get('name'), body.get('colour'), body.get('lo'), body.get('hi')]).toEqual(['CpG', '3', '0', '1.4'])
  })

  it('offers no colour for a track of states and shows the states with the colours of the file', async () => {
    const { container } = renderTab('p', [SIGNAL, STATES])
    const card = await screen.findByRole('region', { name: 'Colour the model by' })
    fireEvent.click(await within(card).findByRole('button', { name: 'Edit ChromHMM' }))
    const editor = within(card).getByRole('group', { name: 'Edit ChromHMM' })
    expect(within(editor).queryByRole('radiogroup')).not.toBeInTheDocument()
    const key = within(editor).getByRole('list', { name: 'States' })
    expect([...key.querySelectorAll('li')].map((li) => [li.textContent, (li.querySelector('.dot') as HTMLElement).style.background])).toEqual([['Quiet', 'rgb(127, 163, 42)'], ['Active', 'rgb(255, 0, 0)']])
    // The mark of the row has a stripe for each state. The mark of a signal has the colour of its track.
    expect(within(card).getByRole('radio', { name: /ChromHMM/ }).querySelector('.track-dot')!.className).toContain('striped')
    expect(within(card).getByRole('radio', { name: /methylation/ }).querySelector('.track-dot')!.className).not.toContain('striped')
    fireEvent.click(within(card).getByRole('button', { name: 'Edit methylation' }))
    expect(within(within(card).getByRole('group', { name: 'Edit methylation' })).getByRole('radiogroup', { name: 'Colour of methylation' })).toBeInTheDocument()
    expect(checkCopy(container)).toEqual([])
  })

  it('removes a track after a second step', async () => {
    const { fetched } = renderTab('p', [SIGNAL], [[/\/tracks\/track00001$/, () => [204, {}]]])
    const card = await screen.findByRole('region', { name: 'Colour the model by' })
    fireEvent.click(await within(card).findByRole('button', { name: 'Edit methylation' }))
    fireEvent.click(within(card).getByRole('button', { name: 'Remove' }))
    expect(within(card).getByText('This removes the track and its file from the job.')).toBeInTheDocument()
    expect(fetched.mock.calls.filter(([, init]) => init?.method === 'DELETE')).toHaveLength(0)
    fireEvent.click(within(card).getByRole('button', { name: 'Remove the track' }))
    await waitFor(() => expect(fetched.mock.calls.filter(([u, init]) => init?.method === 'DELETE' && String(u) === `/api/p/${KEY}/tracks/track00001`)).toHaveLength(1))
  })

  it('has no fields of a track on a shared job', async () => {
    renderTab('jobs', [SIGNAL])
    const card = await screen.findByRole('region', { name: 'Colour the model by' })
    expect(await within(card).findByRole('radio', { name: /methylation/ })).toBeInTheDocument()
    expect(within(card).queryByRole('button', { name: 'Edit methylation' })).not.toBeInTheDocument()
  })

  it('adds a track to a shared job into a private copy and moves there', async () => {
    const { fetched, client } = renderTab('jobs', [], [[/^\/api\/uploads$/, () => [201, { id: 'trackup01', kind: 'track', name: 'm.bedGraph', size: 2000, ok: true, error: null, samples: [], counts: false, summary: 'A signal from a bedGraph file. 3 rows are in the region, with values from 0 to 1.', track: FOUND }]]])
    fireEvent.click(await screen.findByRole('button', { name: /Add a track/ }))
    const dialog = screen.getByRole('dialog', { name: 'Add a track' })
    expect(within(dialog).getByText('The track is added to a private copy of this job. Your files are private and are deleted after 14 days.')).toBeInTheDocument()
    expect(within(dialog).getByRole('button', { name: 'Add the track' })).toBeDisabled()
    expect(checkCopy(dialog)).toEqual([])
    fireEvent.change(within(dialog).getByLabelText(/Choose a BED, bedGraph or bigWig file/), { target: { files: [new File(['x'], 'm.bedGraph')] } })
    expect(await within(dialog).findByText(/A signal from a bedGraph file/)).toBeInTheDocument()
    expect(within(dialog).getByText(/Every visitor who sends the same request gets this job/)).toBeInTheDocument()
    const upload = fetched.mock.calls.find(([u]) => String(u) === '/api/uploads')![1]!.body as FormData
    expect([upload.get('kind'), upload.get('cell'), upload.get('region')]).toEqual(['track', 'GM12878', 'chr1:11,500,000-12,600,000'])
    fireEvent.click(within(dialog).getByRole('button', { name: 'Add the track' }))
    expect(await screen.findByText('the private copy')).toBeInTheDocument()
    expect(screen.getByTestId('where')).toHaveTextContent('/p/copytoken0001?tab=structure')
    const added = fetched.mock.calls.find(([u, init]) => init?.method === 'POST' && String(u) === `/api/jobs/${KEY}/tracks`)![1]!.body as FormData
    expect([added.get('upload'), added.get('name'), added.get('colour')]).toEqual(['trackup01', 'm', '0'])
    expect(recentJobs().map((j) => [j.url, j.label])).toEqual([['/p/copytoken0001', 'GM12878 chr1:11500000-12600000, with tracks']])
    // The page of the copy draws from the answers the page of the shared job had. It reads the tracks anew.
    expect(client.getQueryData(['structure', '/api/p/copytoken0001', 2])).toEqual(STRUCTURE)
    expect(client.getQueryData(['annotations', '/api/p/copytoken0001'])).toEqual(LOOPS)
    expect(client.getQueryData(['tracks', '/api/p/copytoken0001'])).toBeUndefined()
  })

  it('reads the values of a track over a part of the region', () => {
    const d = drawn(track({ values: [0.2, 0.6, 1.0] }))
    expect(viewValues(d, STRUCTURE.beads, [12_062_000, 12_066_000], 2)).toEqual([0.2, null])
    expect(viewValues(d, STRUCTURE.beads, [12_000_000, 12_500_000], 1)).toEqual([0.6])
    expect(viewValues(drawn(track({ values: [] })), STRUCTURE.beads, [12_000_000, 12_500_000], 3)).toEqual([null, null, null])
  })

  it('offers the tracks of the cell type in the dialog and marks the one the job has', async () => {
    const held = track({ id: 'track00009', name: 'CpG methylation, WGBS', hosted: 'methylation', source: 'CpG methylation, WGBS' })
    const { fetched } = renderTab('p', [held], [[/^\/api\/uploads\/hosted$/, () => [201, { id: 'hostedstates', kind: 'track', name: 'Chromatin states, ChromHMM', size: 5_000_000, ok: true, error: null, samples: [], counts: false, summary: '2 states from a BED file. 12 stretches are in the region.', track: { ...FOUND, kind: 'states', format: 'bed', limits: null, range: null, states: [{ name: 'Quiet', rgb: null }, { name: 'Active', rgb: '#FF0000' }], preview: [0, 1] } }]]])
    fireEvent.click(await screen.findByRole('button', { name: /Add a track/ }))
    const dialog = screen.getByRole('dialog', { name: 'Add a track' })
    const presets = await within(dialog).findByRole('group', { name: 'Tracks of GM12878' })
    expect(within(presets).getByRole('button', { name: /CpG methylation, WGBS/ })).toBeDisabled()
    fireEvent.click(within(presets).getByRole('button', { name: /Chromatin states, ChromHMM/ }))
    expect(await within(dialog).findByText('2 states from a BED file. 12 stretches are in the region.')).toBeInTheDocument()
    fireEvent.click(within(dialog).getByRole('button', { name: 'Add the track' }))
    await waitFor(() => expect(fetched.mock.calls.some(([u, init]) => init?.method === 'POST' && String(u) === `/api/p/${KEY}/tracks`)).toBe(true))
    const added = fetched.mock.calls.find(([u, init]) => init?.method === 'POST' && String(u) === `/api/p/${KEY}/tracks`)![1]!.body as FormData
    expect([added.get('upload'), added.get('name')]).toEqual(['hostedstates', 'Chromatin states, ChromHMM'])
  })
})
