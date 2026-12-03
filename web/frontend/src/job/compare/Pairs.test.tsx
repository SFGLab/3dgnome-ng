import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { jobApi } from '../../api'
import { addPairLines, pairLines, pairsText, setPairsText } from '../../lib/pairsList'
import { mockApi } from '../../test/api'
import { checkCopy } from '../../test/copy'
import { ANNOTATIONS, DISTANCE, GENES, KEY, STRUCTURE, SUMMARY_DONE } from '../../test/job'
import { DistanceCard } from '../Measure'
import { Compare } from './Compare'

vi.mock('../Scene', () => ({ Scene: (p: { markers?: { label: string }[] }) => <div data-testid="scene">{(p.markers ?? []).map((m) => m.label).join('')}</div> }))

const OTHER = 'fedcba9876543210'
const CTCF_SUMMARY = { ...SUMMARY_DONE, request: { ...SUMMARY_DONE.request, factors: 'CTCF' } }
const LOOPS = [
  { factor: 'CTCF', chrom: 'chr1', a: [12_062_000, 12_064_000], b: [12_448_000, 12_450_000], span: 386_000, pets: 7 },
  { factor: 'RNAPII', chrom: 'chr1', a: [12_100_000, 12_101_000], b: [12_300_000, 12_301_000], span: 200_000, pets: 4 },
]
const ROWS = [
  { line: 1, name: 'promoter to enhancer', chrom: 'chr1', a_bp: 12_063_302, b_bp: 12_449_000, linear_bp: 385_698, a: { mean: 10.04, sd: 2.1 }, b: { mean: 8.76, sd: 1.8 }, ratio: 0.872, p: 0.00114 },
  { line: 2, name: '', chrom: 'chr1', a_bp: 11_800_000, b_bp: 12_300_000, linear_bp: 500_000, a: { mean: 9.03, sd: 2.0 }, b: { mean: 9.1, sd: 2.2 }, ratio: 1.008, p: 0.81 },
]
const SKIPPED = [{ line: 3, text: 'NOPE chr1:5', reason: 'NOPE is neither a position, as chr1:12,063,000, nor a gene of the cell type.' }]

function renderCompare(tracks: unknown[] = [], kind: 'jobs' | 'p' = 'jobs') {
  const fetched = mockApi([
    [new RegExp(`${OTHER}/summary$`), () => [200, CTCF_SUMMARY]],
    [/summary$/, () => [200, SUMMARY_DONE]],
    [/structure\/\d+$/, () => [200, STRUCTURE]],
    [new RegExp(`${OTHER}/annotations$`), () => [200, { ...ANNOTATIONS, loops: [LOOPS[0]] }]],
    [/annotations$/, () => [200, { ...ANNOTATIONS, loops: LOOPS }]],
    [/genes$/, () => [200, GENES]],
    [/\/tracks\/[\w-]+\/intervals$/, () => [200, { chrom: 'chr1', intervals: [{ start: 12_100_000, end: 12_102_000, name: '' }, { start: 12_400_000, end: 12_401_000, name: '' }], more: 0 }]],
    [/\/tracks$/, () => [200, tracks]],
    [/\/api\/compare\/pairs$/, () => [200, { rows: ROWS, skipped: SKIPPED }]],
    [/\/api\/compare$/, () => [200, { same_region: true, differ: 0, shared: false, shared_enhancers: null, rows: [] }]],
  ])
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const view = render(
    <QueryClientProvider client={client}>
      <Compare api={jobApi(kind, KEY)} summary={SUMMARY_DONE} selected={1} gene="TNFRSF8" initial={`/jobs/${OTHER}`} onClose={vi.fn()} />
    </QueryClientProvider>,
  )
  return { fetched, ...view }
}

describe('the pairs of a visitor in the comparison', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    localStorage.clear()
  })

  it('compares the typed pairs, lists the lines without a pair and marks a clicked pair in both structures', async () => {
    const { fetched, container } = renderCompare()
    const section = await screen.findByRole('region', { name: 'Your pairs' })
    const list = within(section).getByRole('textbox', { name: 'Pairs of places, one per line' })
    expect(within(section).getByRole('button', { name: 'Your list, 0 pairs' })).toHaveAttribute('aria-expanded', 'true')
    expect(within(section).getByRole('button', { name: /Compare 0 pairs/ })).toBeDisabled()
    fireEvent.change(list, { target: { value: 'TNFRSF8 chr1:12,449,000 promoter to enhancer\nchr1:11,800,000 chr1:12,300,000\n# a note\nNOPE chr1:5\n' } })
    expect(pairsText(`/jobs/${KEY}`)).toContain('promoter to enhancer')
    fireEvent.click(within(section).getByRole('button', { name: 'Compare 3 pairs' }))
    const table = await within(section).findByRole('table', { name: 'Distances of your pairs' })
    const rows = within(table).getAllByRole('row').slice(1)
    expect(rows.map((r) => within(r).getAllByRole('cell').map((c) => c.textContent))).toEqual([
      ['promoter to enhancer', '386 kb', '10.0 ± 2.1', '8.8 ± 1.8', '1.1 times closer', '0.001'],
      ['chr1:11.800 Mb and 12.300 Mb', '500 kb', '9.0 ± 2.0', '9.1 ± 2.2', '1.0 times farther', '0.810'],
    ])
    expect(rows[1].className).toContain('insignificant')
    const sent = fetched.mock.calls.find(([u]) => String(u) === '/api/compare/pairs')![1]!.body as FormData
    expect([sent.get('a'), sent.get('b')]).toEqual([`/jobs/${KEY}`, `/jobs/${OTHER}`])
    expect(String(sent.get('text'))).toContain('NOPE chr1:5')
    const skipped = within(section).getByRole('group', { name: 'Skipped lines' })
    expect(within(skipped).getByText('1 line could not be read as a pair.')).toBeInTheDocument()
    expect(within(skipped).getByText(/NOPE is neither a position/)).toBeInTheDocument()
    expect(checkCopy(container)).toEqual([])
    // The list folds away once it is compared, which leaves the table by the structures. Its head opens it again.
    const head = within(section).getByRole('button', { name: 'Your list, 3 pairs' })
    expect(head).toHaveAttribute('aria-expanded', 'false')
    expect(within(section).queryByRole('textbox', { name: 'Pairs of places, one per line' })).not.toBeInTheDocument()
    fireEvent.click(head)
    expect(head).toHaveAttribute('aria-expanded', 'true')
    expect(within(section).getByRole('textbox', { name: 'Pairs of places, one per line' })).toBeVisible()
    fireEvent.click(head)
    // A click marks the pair on both sides with its distance in each job. A second click lets it go.
    fireEvent.click(rows[0])
    await waitFor(() => expect([...document.querySelectorAll('.ab-label')].map((e) => e.textContent)).toEqual(['A to B 10.0 ± 2.1', 'A to B 8.8 ± 1.8']))
    expect(screen.getAllByTestId('scene').map((e) => e.textContent)).toEqual(['AB', 'AB'])
    expect(rows[0]).toHaveAttribute('aria-selected', 'true')
    fireEvent.click(rows[0])
    await waitFor(() => expect(rows[0]).toHaveAttribute('aria-selected', 'false'))
  })

  it('takes the loops of each job and the lines of a file', async () => {
    renderCompare()
    const section = await screen.findByRole('region', { name: 'Your pairs' })
    const list = within(section).getByRole('textbox', { name: 'Pairs of places, one per line' }) as HTMLTextAreaElement
    fireEvent.click(await within(section).findByRole('button', { name: 'Add 1 RNAPII loop of this job' }))
    expect(list.value).toBe('chr1:12100000-12101000 chr1:12300000-12301000 RNAPII loop\n')
    expect(within(section).getByRole('status')).toHaveTextContent('1 RNAPII loops of this job added.')
    fireEvent.click(within(section).getByRole('button', { name: 'Add 1 CTCF loop of the other job' }))
    fireEvent.click(within(section).getByRole('button', { name: 'Add 1 CTCF loop of this job' }))
    expect(pairLines(list.value)).toBe(2)
    expect(within(section).getByRole('status')).toHaveTextContent('0 of 1 CTCF loops of this job added.')
    const file = new File(['# from a file\nchr1\t11900000\t11901000\tchr1\t12100000\t12102000\tloopA\t5\n'], 'mine.bedpe')
    fireEvent.change(within(section).getByLabelText('A file with a list of pairs'), { target: { files: [file] } })
    await waitFor(() => expect(list.value).toContain('loopA'))
    expect(pairLines(list.value)).toBe(3)
    fireEvent.click(within(section).getByRole('button', { name: /Clear the list/ }))
    expect(list.value).toBe('')
    expect(pairsText(`/jobs/${KEY}`)).toBe('')
  })

  it('pairs the stretches of a track with a place', async () => {
    const peaks = { id: 'track00001', name: 'H3K27ac peaks', kind: 'intervals', format: 'bed', colour: 3, range: null, limits: null, states: [], source: 'p.bed', created: 1, values: [] }
    const signal = { ...peaks, id: 'track00002', name: 'methylation', kind: 'signal' }
    renderCompare([peaks, signal], 'p')
    const section = await screen.findByRole('region', { name: 'Your pairs' })
    const group = await within(section).findByRole('group', { name: 'Intervals of a track' })
    expect(within(group).getAllByRole('option').map((o) => o.textContent)).toEqual(['H3K27ac peaks'])
    // The selected gene is the place until another is typed.
    fireEvent.click(within(group).getByRole('button', { name: /Add to the list/ }))
    const list = within(section).getByRole('textbox', { name: 'Pairs of places, one per line' }) as HTMLTextAreaElement
    await waitFor(() => expect(list.value).toBe('chr1:12100000-12102000 TNFRSF8 H3K27ac peaks\nchr1:12400000-12401000 TNFRSF8 H3K27ac peaks\n'))
  })

  it('offers no stretches on a job without a track of intervals', async () => {
    renderCompare()
    const section = await screen.findByRole('region', { name: 'Your pairs' })
    expect(within(section).queryByRole('group', { name: 'Intervals of a track' })).not.toBeInTheDocument()
  })
  it('is a tab beside the tables of the genes when the jobs share genes', async () => {
    setPairsText(`/jobs/${KEY}`, 'chr1:1 chr1:9\nchr1:2 chr1:8\n')
    mockApi([
      [new RegExp(`${OTHER}/summary$`), () => [200, CTCF_SUMMARY]],
      [/summary$/, () => [200, SUMMARY_DONE]],
      [/structure\/\d+$/, () => [200, STRUCTURE]],
      [/annotations$/, () => [200, ANNOTATIONS]],
      [/genes$/, () => [200, GENES]],
      [/\/api\/compare\/gene$/, () => [200, { gene: 'TNFRSF8', a: [5, 6], b: [12, 15], p: 0.004 }]],
      [/\/api\/compare$/, () => [200, { same_region: true, differ: 0, shared: false, shared_enhancers: null, rows: [{ gene: 'TNFRSF8', linear_bp: 385000, linear_bp_b: 385000, enhancer_bead_a: 2, enhancer_bead_b: 2, a: { mean: 6.7, sd: 1.9 }, b: { mean: 15.8, sd: 3.4 }, ratio: 2.36, p: 0.004 }] }]],
    ])
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <Compare api={jobApi('jobs', KEY)} summary={SUMMARY_DONE} selected={1} gene={null} initial={`/jobs/${OTHER}`} onClose={vi.fn()} />
      </QueryClientProvider>,
    )
    const tab = await screen.findByRole('tab', { name: /Your pairs/ })
    expect(tab).toHaveTextContent('Your pairs 2')
    expect(tab).toHaveAttribute('aria-selected', 'false')
    expect(screen.getByRole('table', { name: 'Changes in enhancer to promoter distance' })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'Your pairs' })).not.toBeInTheDocument()
    fireEvent.click(tab)
    expect(screen.getByRole('region', { name: 'Your pairs' })).toBeInTheDocument()
    expect(screen.queryByRole('table', { name: 'Changes in enhancer to promoter distance' })).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Your pairs' })).not.toBeInTheDocument()
    fireEvent.change(screen.getByRole('textbox', { name: 'Pairs of places, one per line' }), { target: { value: 'chr1:1 chr1:9\n' } })
    expect(tab).toHaveTextContent('Your pairs 1')
  })
})

describe('the list of pairs of a job', () => {
  afterEach(() => localStorage.clear())

  it('keeps a list for each job and adds a line once', () => {
    expect(pairsText('/jobs/a')).toBe('')
    expect(addPairLines('/jobs/a', ['chr1:1 chr1:9 first', ' chr1:1 chr1:9 first ', ''])).toBe(1)
    expect(addPairLines('/jobs/a', ['chr1:1 chr1:9 first', 'chr1:2 chr1:8'])).toBe(1)
    expect(pairsText('/jobs/a')).toBe('chr1:1 chr1:9 first\nchr1:2 chr1:8\n')
    expect(pairsText('/jobs/b')).toBe('')
    setPairsText('/jobs/a', '  ')
    expect(pairsText('/jobs/a')).toBe('')
    expect(pairLines('# note\n\nchr1:1 chr1:2\n')).toBe(1)
  })

  it('adds the pair of the distance card to the list', () => {
    render(<DistanceCard d={DISTANCE} current={1} labels={['A', 'B']} list={{ url: '/jobs/a', chrom: 'chr1', name: 'TNFRSF8 to its enhancer' }} />)
    fireEvent.click(screen.getByRole('button', { name: /Add to your pairs/ }))
    expect(pairsText('/jobs/a')).toBe('chr1:12063000 chr1:12449000 TNFRSF8 to its enhancer\n')
    expect(screen.getByRole('status')).toHaveTextContent('Added to your list. Open Compare with another job to see the distance of each pair of the list in both jobs.')
    fireEvent.click(screen.getByRole('button', { name: /Add to your pairs/ }))
    expect(screen.getByRole('status')).toHaveTextContent('This pair is already in your list.')
    expect(pairLines(pairsText('/jobs/a'))).toBe(1)
  })
})
