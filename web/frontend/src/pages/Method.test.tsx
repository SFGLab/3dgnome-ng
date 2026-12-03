import { render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it } from 'vitest'
import { checkCopy } from '../test/copy'
import { Method } from './Method'
import { METHOD_REFERENCES } from '../content/methodReferences'

function renderMethod() {
  return render(
    <MemoryRouter>
      <Method />
    </MemoryRouter>,
  )
}

describe('Method page', () => {
  it('tells the story in the design order', () => {
    const { container } = renderMethod()
    const headings = [...container.querySelectorAll('h2')].map((h) => h.textContent)
    expect(headings).toEqual([
      '1. Inputs',
      '2. Blocks and target distances',
      '3. The two chains',
      '4. Anchor phase',
      '5. Chain phase',
      '6. Ensemble and output',
      '7. Engine',
      '8. Structural variants',
      '9. Validation',
      '10. Limitations',
      'References',
    ])
  })

  it('states for each phase what the two chains share and where they differ, with the equations of the second chain', () => {
    renderMethod()
    const rows = (name: string) =>
      within(screen.getByRole('table', { name }))
        .getAllByRole('row')
        .slice(1)
        .map((r) => within(r).getAllByRole('cell').map((c) => c.textContent))
    expect(rows('The two chains').map((r) => r[0])).toEqual([
      'Beads of a block',
      'An anchor of 3 kb',
      'End of a loop',
      'Two anchors that overlap',
      'Loops and contact map used',
      'Beads placed in the anchor phase',
      'Beads moved in the chain phase',
    ])
    const anchor = rows('The two chains in the anchor phase')
    // A row of one cell after the rule holds for both chains.
    expect(anchor.filter((r) => r.length === 2).map((r) => r[0])).toEqual(['Loop spring, background spring under 100 kb, window term', 'Start and fit'])
    expect(anchor.find((r) => r[0] === 'Loops of a structure')).toEqual(['Loops of a structure', 'every loop', 'a loop is kept with the probability q / (q + 1)'])
    const chain = rows('The two chains in the chain phase')
    expect(chain.find((r) => r[0] === 'Constants of the bond')).toEqual(['Constants of the bond', 'k_s = 0.1 and k_q = 0.1', 'k_s = 0.1 and k_q = 1'])
    const h4 = (id: string) => within(document.getElementById(id)!).getAllByRole('heading', { level: 4 }).map((h) => h.textContent)
    expect(h4('anchors')).toEqual(['Loops of one structure', 'Radius of a node', 'Reach of the chain between two nodes', 'Cells of the Hi-C map', 'Stretches of 100 kb'])
    expect(h4('chain')).toEqual(['Move of a node', 'Bond with two constants'])
    for (const tex of ['p_{\\mathrm{keep}}', 'r_{ij} = r_0', 'E_{\\mathrm{reach}}', 'z = \\frac{O - E}', 'E + 1/2', 's_{ab} \\leq 5', 'E_{\\mathrm{bond}}', '\\mathbf{x}_{i-1}'])
      expect(screen.getByAltText((alt) => alt.includes(tex))).toBeInTheDocument()
    // The worked numbers of the test of a cell: 3 deviations of 4 about an expected count of 16.
    expect(16 + 3 * Math.sqrt(16)).toBe(28)
    expect(document.getElementById('anchors')).toHaveTextContent('enriched at 29 contacts or more and depleted at 3 or fewer')
  })

  it('numbers every figure once, in the order of the page', () => {
    const { container } = renderMethod()
    const labels = [...container.querySelectorAll('figcaption b, p.panel-caption > b')].map((b) => b.textContent).filter((s) => s?.startsWith('Figure'))
    expect(labels).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9].map((n) => `Figure ${n}`).concat(['Figure 10a', 'Figure 10b']))
    // The figure of the beads is in the section on the two chains, before the figure of the terms.
    expect(document.querySelector('#chains figcaption b')?.textContent).toBe('Figure 6')
    expect([...document.querySelectorAll('#anchors figcaption b')].map((b) => b.textContent)).toEqual(['Figure 7', 'Figure 8'])
    expect(document.getElementById('engine')).toHaveTextContent('figure 10a')
    expect(document.getElementById('engine')).toHaveTextContent('figure 10b')
  })

  it('points at the sections by their numbers in the lead', () => {
    const { container } = renderMethod()
    expect(container).toHaveTextContent('which section 3 describes. Sections 4 and 5 describe the two phases of a job')
    expect(container).not.toHaveTextContent('${')
  })

  it('leaves the chain of one bead per kilobase out where the site turns it off', () => {
    const meta = document.createElement('meta')
    meta.name = 'site-hide'
    meta.content = 'uniform_chain'
    document.head.appendChild(meta)
    try {
      const { container } = renderMethod()
      expect(screen.getAllByRole('heading', { level: 2 }).map((h) => h.textContent)).toEqual([
        '1. Inputs',
        '2. Blocks and target distances',
        '3. Anchor phase',
        '4. Chain phase',
        '5. Ensemble and output',
        '6. Engine',
        '7. Structural variants',
        '8. Validation',
        '9. Limitations',
        'References',
      ])
      expect(document.getElementById('chains')).toBeNull()
      expect(screen.queryByRole('table', { name: /The two chains/ })).toBeNull()
      expect(container.querySelectorAll('h4')).toHaveLength(0)
      expect(document.querySelector('#anchors figcaption b')?.textContent).toBe('Figure 6')
      expect(document.getElementById('targets')).toHaveTextContent('sections 3 and 4, then move the beads')
      expect(container).not.toHaveTextContent('two chains')
      expect(container).not.toHaveTextContent('one bead per kilobase')
      expect(document.getElementById('engine')).toHaveTextContent('figure 8a')
      expect([...container.querySelectorAll('#engine figcaption b')].map((b) => b.textContent)).toEqual(['Figure 8a', 'Figure 8b'])
      expect(checkCopy(container)).toEqual([])
    } finally {
      meta.remove()
    }
  })

  it('gives every image a description', () => {
    const { container } = renderMethod()
    for (const img of container.querySelectorAll('img')) expect(img.getAttribute('alt'), img.getAttribute('src') ?? '').toBeTruthy()
  })

  it('numbers the references as the design does', () => {
    expect(METHOD_REFERENCES).toEqual([
      'szalaj2016', 'cudammc', 'lieberman2009', 'shi2023', 'multimm', 'byrd1995', 'zhu1997', 'kirkpatrick1983',
      'metropolis1953', 'enhancer3d', 'jax2018', 'sadowski2019', 'hicrep2017', 'kremer1990', 'rosa2008', 'tang2015', 'mirny2011',
    ])
    renderMethod()
    const list = screen.getByRole('list', { name: 'References' })
    expect(within(list).getAllByRole('listitem')).toHaveLength(17)
  })

  it('explains the target distances with a figure per step', () => {
    renderMethod()
    const section = document.getElementById('targets')!
    expect(within(section).getAllByRole('heading', { level: 3 }).map((h) => h.textContent)).toEqual([
      'Blocks',
      'Distance of a pair without a loop',
      'The default exponent',
      'Distance of a loop',
      'Distance from the Hi-C map',
    ])
    const figures = [...section.querySelectorAll('figure')]
    expect(figures.map((f) => f.querySelector('figcaption b')?.textContent)).toEqual(['Figure 1', 'Figure 2', 'Figure 3', 'Figure 4', 'Figure 5'])
    // The default is the mean of the three exponents the page gives.
    expect(section).toHaveTextContent('The three values, 0.309, 0.269 and 0.277, are close to each other')
    expect(((0.309 + 0.269 + 0.277) / 3).toFixed(3)).toBe('0.285')
    expect(section).toHaveTextContent('uses ν = 0.285')
  })

  it('tells the anchor phase and the chain phase by their terms and the additions of this work', () => {
    renderMethod()
    const h3 = (id: string) => within(document.getElementById(id)!).getAllByRole('heading', { level: 3 }).map((h) => h.textContent)
    expect(h3('anchors')).toEqual(['The four terms', 'The start and the fit', 'The two chains in the anchor phase'])
    expect(h3('chain')).toEqual(['The five terms', 'The start and the wall', 'Annealing', 'The last pass', 'The two chains in the chain phase'])
    const anchors = document.getElementById('anchors')!
    // The three kinds of pair of the figure add up to its pairs.
    expect(46 + 55 + 1277).toBe((53 * 52) / 2)
    expect(anchors).toHaveTextContent('53 anchors and 1,378 pairs of anchors')
    expect(anchors.querySelector('figure figcaption b')?.textContent).toBe('Figure 7')
    expect(anchors).toHaveTextContent('two are new in this work, the background spring and the window term')
  })

  it('cites the sources of the shared terms', () => {
    renderMethod()
    const anchorTerms = screen.getByRole('table', { name: 'Anchor energy terms' })
    const chainTerms = screen.getByRole('table', { name: 'Chain energy terms' })
    const source = (table: HTMLElement, term: string) =>
      within(within(table).getByRole('row', { name: new RegExp(term) })).getAllByRole('cell').at(-1)?.textContent
    expect(source(anchorTerms, 'Window size')).toBe('this work')
    expect(source(anchorTerms, 'Excluded volume')).toBe('[5, 14]')
    expect(source(chainTerms, 'Excluded volume')).toBe('[5, 14]')
    expect(source(chainTerms, 'Confinement')).toBe('[5, 15]')
  })

  it('draws every term on a small chain with a sentence on what the term does', () => {
    renderMethod()
    const anchorTerms = screen.getByRole('table', { name: 'Anchor energy terms' })
    const chainTerms = screen.getByRole('table', { name: 'Chain energy terms' })
    expect(anchorTerms.querySelectorAll('svg.term-sketch')).toHaveLength(4)
    expect(chainTerms.querySelectorAll('svg.term-sketch')).toHaveLength(5)
    expect(within(within(chainTerms).getByRole('row', { name: /Bending/ })).getByRole('img', { name: 'Straightens sharp turns of the chain.' })).toBeInTheDocument()
    expect(within(within(anchorTerms).getByRole('row', { name: /Loop spring/ })).getByRole('img', { name: /two anchors of a loop/ })).toBeInTheDocument()
    // The orientation term is least for motifs that point the same way, as the engine scores it.
    const orientation = within(chainTerms).getByRole('row', { name: /CTCF orientation/ })
    expect(within(orientation).getByRole('img', { name: /point the same way in space.*face each other along the genome give a hairpin/ })).toBeInTheDocument()
    expect(within(orientation).getByAltText(/1 - \\mathbf\{o\}_i \\cdot \\mathbf\{o\}_j/)).toBeInTheDocument()
  })

  it('gives the rule of each kind of variant, tandem duplications among them', () => {
    renderMethod()
    const section = document.getElementById('variants')!
    expect(within(section).getAllByRole('heading', { level: 3 }).map((h) => h.textContent)).toEqual(['Deletion', 'Insertion', 'Inversion', 'Duplication'])
    expect(section).toHaveTextContent('a loop to an anchor after it moves to the second')
  })

  it('links a citation to its reference', () => {
    renderMethod()
    const links = screen.getAllByRole('link', { name: '17' })
    expect(links[0]).toHaveAttribute('href', '#ref-17')
  })

  it('keeps to the writing rules', () => {
    const { container } = renderMethod()
    expect(checkCopy(container)).toEqual([])
  })
})
