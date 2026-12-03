import { DocPage } from '../components/DocPage'
import { Copy, ExternalLink, Github, Type } from 'lucide-react'
import { ReferenceEntry } from '../components/ReferenceEntry'
import { DATA_SOURCES, REFERENCES, referenceLink } from '../content/references'
import { hidden, type Part } from '../flags'
import { scoped } from '../lib/css'
import sheet from './cite.module.css'

const cn = scoped(sheet)

const PRIMARY =
  'Authors and title to be set. 3D-GNOMEᴺᴳ: 3D chromatin models from CTCF and RNAPII loops, contacts and structural variants on the GPU. Manuscript in preparation.'
const PRIMARY_BIBTEX = `@unpublished{gnome3d_ng,
  title  = {3D-GNOME\\textsuperscript{NG}: 3D chromatin models from CTCF and RNAPII loops, contacts and structural variants on the GPU},
  author = {Authors to be set},
  note   = {Manuscript in preparation}
}`

const SECTIONS = [
  ['cite-gnome3d', 'Cite 3D-GNOMEᴺᴳ'],
  ['methods', '3D-GNOME and its methods'],
  ['algorithms', 'Algorithms and measures'],
  ['data', 'Data on this server'],
  ['related', 'Related tools'],
  ['contact', 'Contact'],
] as const

function copy(text: string) {
  void navigator.clipboard?.writeText(text)
}

/** Every citation for models made on this server. */
export function Cite() {
  const shown = (x: { feature?: Part }) => !x.feature || !hidden(x.feature)
  const group = (g: string) => REFERENCES.filter((r) => r.group === g && shown(r))
  return (
    <DocPage
      title="Cite"
      sections={SECTIONS}
      lead={
        <>
          This page lists the works to cite for models made on this server. Please cite 3D-GNOMEᴺᴳ, the earlier 3D-GNOME papers and the data that your models used.
        </>
      }
    >

      <section id="cite-gnome3d">
        <h2>
          Cite 3D-GNOME<sup className="ng">NG</sup>
        </h2>
        <div className={cn('primary-citation')}>
          <p>{PRIMARY}</p>
          <div className={cn('buttons')}>
            <button type="button" onClick={() => copy(PRIMARY_BIBTEX)}>
              <Copy size={13} aria-hidden /> Copy BibTeX
            </button>
            <button type="button" onClick={() => copy(PRIMARY)}>
              <Type size={13} aria-hidden /> Copy text
            </button>
            <a className="button-link" href="https://github.com/SFGLab/3dgnome-ng">
              <Github size={13} aria-hidden /> Source code
            </a>
          </div>
        </div>
      </section>

      <section id="methods">
        <h2>3D-GNOME and its methods</h2>
        <p className="intro">
          3D-GNOMEᴺᴳ is a new implementation of the multiscale Monte Carlo method of 3D-GNOME and of its GPU version, cudaMMC. The way it changes the loops at structural variants extends the rules of Sadowski and colleagues. The enhancer to promoter distance profiles of the job page were introduced by enhancer3D.
        </p>
        {group('gnome').map((r) => (
          <ReferenceEntry key={r.key} r={r} />
        ))}
      </section>

      <section id="algorithms">
        <h2>Algorithms and measures</h2>
        <p className="intro">{`${hidden('method') ? 'The method builds on these works' : 'The Method page cites these works'} for the multiscale approach, the distance law, the optimisers and the measure of agreement.`}</p>
        {group('algorithms').map((r) => (
          <ReferenceEntry key={r.key} r={r} />
        ))}
      </section>

      <section id="data">
        <h2>Data on this server</h2>
        <p className="intro">
          {`The table lists every data set used for the models${hidden('results') ? '' : ' and for the Results page'}, with its accession numbers.`} Each row gives the experiment or the set first and then its files. An entry marked as to be confirmed has no recorded accession yet.
        </p>
        <table className="data-table">
          <thead>
            <tr>
              <th>Data</th>
              <th>Accession</th>
              <th>Used for</th>
              <th>Cite</th>
            </tr>
          </thead>
          <tbody>
            {DATA_SOURCES.filter(shown).map((d) => {
              const r = REFERENCES.find((x) => x.key === d.ref)
              return (
                <tr key={d.data}>
                  <td className="data-name">
                    {d.data}
                    {d.note && <span className={cn('data-note')}>{d.note}</span>}
                  </td>
                  <td className={cn('accessions')}>
                    {d.accessions.map((a) => (
                      <a key={a.id} href={a.url}>
                        {a.id}
                      </a>
                    ))}
                    {d.pending && <span className={cn('unconfirmed')}>{d.pending}</span>}
                    {d.accessions.length === 0 && !d.pending && <span className={cn('no-accession')}>not available</span>}
                  </td>
                  <td>{d.usedFor}</td>
                  <td>{r && !r.unconfirmed ? <a href={referenceLink(r)}>{d.label}</a> : <span className={cn('unconfirmed')}>{d.label}</span>}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </section>

      <section id="related">
        <h2>Related tools</h2>
        {group('related').map((r) => (
          <ReferenceEntry key={r.key} r={r} />
        ))}
      </section>

      <section id="contact">
        <h2>Contact</h2>
        <p className="intro">
          Laboratory of Functional and Structural Genomics, led by prof. Dariusz Plewczyński, at the Faculty of Mathematics and Information Science, Warsaw University of Technology and the Centre of New Technologies, University of Warsaw.
        </p>
        <a className={cn('lab-link')} href="https://sfglab.mini.pw.edu.pl">
          <ExternalLink size={13} aria-hidden /> sfglab.mini.pw.edu.pl
        </a>
      </section>
    </DocPage>
  )
}
