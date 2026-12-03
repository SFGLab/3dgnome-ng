import { useMutation, useQuery } from '@tanstack/react-query'
import { ChevronDown, ChevronRight, ListPlus, Play, Trash2, Upload } from 'lucide-react'
import { useEffect, useState } from 'react'
import { type ApiError, askedOf, comparePairs, type JobApi, type PairChange, trackIntervals } from '../../api'
import { CsvButton } from '../../components/CsvButton'
import { kb } from '../../lib/format'
import { PAIRS_CHANGED, pairLines, pairsText, setPairsText } from '../../lib/pairsList'
import { pText } from './names'
import { scoped } from '../../lib/css'
import sheet1 from '../job.module.css'
import sheet2 from './pairs.module.css'

const cn = scoped(sheet1, sheet2)

/** The most pairs a list holds, as the server has it. */
const MAX_PAIRS = 500
/** A file of a list is text of this size at most. */
const MAX_FILE = 200_000
const EXAMPLE = 'TNFRSF8 chr1:12,449,000 promoter to enhancer\nchr1:11,800,000 chr1:12,300,000'

const mbText = (bp: number) => `${(bp / 1e6).toFixed(3)} Mb`
/** Returns the words of a pair, its name or its two places. */
const pairName = (r: PairChange) => r.name || `${r.chrom}:${mbText(r.a_bp)} and ${mbText(r.b_bp)}`

/**
 * The list of pairs of places of a visitor in the comparison of two jobs. The list is text, a
 * pair a line. It is typed, read from a file, or takes the loops of a job or the stretches of a
 * track. The server gives the distance of each pair in both jobs. A click on a row marks the pair
 * in both structures. The list folds away under its head once it is compared, which leaves the
 * table next to the structures, and its head opens it again.
 * @param api this job, whose list it is
 * @param other the other job
 * @param names the short names of the two jobs
 * @param gene the selected gene, the place the stretches of a track are paired with at first
 * @param picked the pair marked in the structures
 * @param embedded true inside the tab of the comparison, which has the heading
 */
export function PairsSection({
  api,
  other,
  names,
  gene,
  picked,
  onPick,
  embedded = false,
}: {
  api: JobApi
  other: JobApi
  names: [string, string]
  gene: string | null
  picked: PairChange | null
  onPick: (pair: PairChange | null) => void
  embedded?: boolean
}) {
  const [text, setText] = useState(() => pairsText(api.url))
  const [note, setNote] = useState('')
  const [against, setAgainst] = useState('')
  const [trackId, setTrackId] = useState('')
  // The list is open until it is compared. Its head folds it and opens it.
  const [open, setOpen] = useState(true)
  const [A, B] = names
  // Another part of the page adds lines to the list, the distance card of the Structure tab for one.
  useEffect(() => {
    const read = () => setText(pairsText(api.url))
    window.addEventListener(PAIRS_CHANGED, read)
    return () => window.removeEventListener(PAIRS_CHANGED, read)
  }, [api.url])
  const write = (next: string) => {
    setText(next)
    setPairsText(api.url, next)
  }
  const add = (lines: string[], what: string) => {
    const room = MAX_PAIRS - pairLines(text)
    const have = new Set(text.split('\n').map((l) => l.trim()))
    const fresh: string[] = []
    for (const line of lines.map((l) => l.trim())) {
      if (!line || have.has(line) || fresh.length >= room) continue
      have.add(line)
      fresh.push(line)
    }
    if (fresh.length) write([text.trimEnd(), ...fresh].filter(Boolean).join('\n') + '\n')
    setNote(fresh.length === lines.length ? `${fresh.length} ${what} added.` : `${fresh.length} of ${lines.length} ${what} added. The rest are already in the list, or the list has reached its limit of ${MAX_PAIRS} pairs.`)
  }
  const mine = useQuery(askedOf(api).annotations())
  const theirs = useQuery(askedOf(other).annotations())
  const tracks = useQuery(askedOf(api).tracks())
  const stretches = (tracks.data ?? []).filter((t) => t.kind !== 'signal')
  const chosenTrack = stretches.find((t) => t.id === trackId) ?? stretches[0]
  const place = against.trim() || gene || ''
  const run = useMutation({ mutationFn: (list: string) => comparePairs(api.url, other.url, list), onSuccess: (found) => setOpen(found.rows.length === 0) })
  const compare = () => {
    setNote('')
    onPick(null)
    run.mutate(text)
  }
  const loopLines = (loops: { factor: string; chrom: string; a: number[]; b: number[] }[], factor: string) =>
    loops.filter((l) => l.factor === factor).map((l) => `${l.chrom}:${l.a[0]}-${l.a[1]} ${l.chrom}:${l.b[0]}-${l.b[1]} ${factor} loop`)
  const factors = (loops: { factor: string }[] | undefined) => [...new Set((loops ?? []).map((l) => l.factor))]
  const addFile = (file: File | undefined) => {
    if (!file) return
    if (file.size > MAX_FILE) return setNote(`${file.name} is larger than ${MAX_FILE / 1000} kB. A list can have up to ${MAX_PAIRS} pairs.`)
    const reader = new FileReader()
    reader.onload = () =>
      add(
        String(reader.result ?? '')
          .split('\n')
          .filter((l) => l.trim() && !l.trim().startsWith('#')),
        `lines of ${file.name}`,
      )
    reader.readAsText(file)
  }
  const addStretches = () => {
    if (!chosenTrack || !place) return
    trackIntervals(api.url, chosenTrack.id).then(
      (found) => add(found.intervals.map((s) => `${found.chrom}:${s.start}-${s.end} ${place} ${chosenTrack.name}${s.name ? ` ${s.name}` : ''}`), `intervals of ${chosenTrack.name}`),
      (e: ApiError) => setNote(e.message),
    )
  }
  const result = run.data
  const count = pairLines(text)
  return (
    <section className={cn(embedded ? 'pairs embedded' : 'pairs')} aria-label="Your pairs">
      {!embedded && <h3>Your pairs</h3>}
      <div className={cn('pairs-head')}>
        <button type="button" className={cn('pairs-toggle')} aria-expanded={open} aria-controls="pairs-list" onClick={() => setOpen(!open)}>
          {open ? <ChevronDown size={15} aria-hidden /> : <ChevronRight size={15} aria-hidden />}
          {count === 1 ? 'Your list, 1 pair' : `Your list, ${count} pairs`}
        </button>
        {result && result.rows.length > 0 && (
          <CsvButton
            file="pair_distances"
            head={['pair', 'chromosome', 'position_a_bp', 'position_b_bp', 'separation_bp', `distance_mean_${A}`, `distance_sd_${A}`, `distance_mean_${B}`, `distance_sd_${B}`, `distance_ratio_${B}_over_${A}`, 'mann_whitney_p']}
            rows={() => result.rows.map((r) => [r.name, r.chrom, r.a_bp, r.b_bp, r.linear_bp, r.a.mean, r.a.sd, r.b.mean, r.b.sd, r.ratio, r.p])}
          />
        )}
      </div>
      <div id="pairs-list" className={cn('pairs-list')} hidden={!open}>
      <p className={cn('compare-note')}>
        Enter the pairs of places whose 3D distance you want to compare between the two jobs, one pair per line. Each line has two places and an optional name for the pair. A place can be a position such as chr1:12,449,000, a region or a gene name. You can also paste BEDPE lines, whose two regions form the pair. The list is saved in this browser for this job.
      </p>
      <div className={cn('pairs-edit')}>
        <textarea className={cn('pairs-text mono')} aria-label="Pairs of places, one per line" value={text} placeholder={EXAMPLE} spellCheck={false} rows={Math.min(12, Math.max(4, text.split('\n').length + 1))} onChange={(e) => write(e.target.value)} />
        <div className={cn('pairs-tools')}>
          <label className="action">
            <Upload size={14} aria-hidden /> Load a file
            <input type="file" className={cn('pairs-file')} aria-label="A file with a list of pairs" onChange={(e) => addFile(e.target.files?.[0])} />
          </label>
          {[...factors(mine.data?.loops).map((f) => [f, 'this job', mine.data!.loops] as const), ...factors(theirs.data?.loops).map((f) => [f, 'the other job', theirs.data!.loops] as const)].map(([f, who, loops]) => (
            <button key={`${f} ${who}`} type="button" className="action" onClick={() => add(loopLines(loops, f), `${f} loops of ${who}`)}>
              <ListPlus size={14} aria-hidden /> {((n) => `Add ${n} ${f} loop${n === 1 ? '' : 's'} of ${who}`)(loops.filter((l) => l.factor === f).length)}
            </button>
          ))}
          {text.trim() !== '' && (
            <button
              type="button"
              className="action"
              onClick={() => {
                write('')
                run.reset()
                onPick(null)
                setNote('')
              }}
            >
              <Trash2 size={14} aria-hidden /> Clear the list
            </button>
          )}
        </div>
        {stretches.length > 0 && (
          <div className={cn('pairs-track')} role="group" aria-label="Intervals of a track">
            <label>
              Add the intervals of
              <select value={chosenTrack?.id ?? ''} onChange={(e) => setTrackId(e.target.value)}>
                {stretches.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              each paired with
              <input value={against} placeholder={gene ?? 'a gene or a position'} onChange={(e) => setAgainst(e.target.value)} />
            </label>
            <button type="button" className="action" disabled={!place} onClick={addStretches}>
              <ListPlus size={14} aria-hidden /> Add to the list
            </button>
          </div>
        )}
        <div className={cn('pairs-run')}>
          <button type="button" className="action dark" disabled={count === 0 || run.isPending} onClick={compare}>
            <Play size={14} aria-hidden /> {run.isPending ? 'Comparing' : count === 1 ? 'Compare 1 pair' : `Compare ${count} pairs`}
          </button>
          {note && (
            <span className={cn('pairs-note')} role="status">
              {note}
            </span>
          )}
          {run.isError && (
            <span className={cn('pairs-note bad')} role="alert">
              {(run.error as ApiError).message}
            </span>
          )}
        </div>
      </div>
      </div>
      {result && result.rows.length > 0 && (
        <div className={cn('compare-scroll')}>
          <table className={cn('genes-table compare-table')} aria-label="Distances of your pairs">
            <thead>
              <tr>
                {['Pair', 'Genomic separation', `Distance in ${A}`, `Distance in ${B}`, `${B} compared with ${A}`, 'p'].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.rows.map((r) => {
                const on = picked?.line === r.line
                return (
                  <tr key={r.line} className={cn([on ? 'selected' : '', r.p !== null && r.p >= 0.05 ? 'insignificant' : ''].join(' ').trim() || undefined)} aria-selected={on} onClick={() => onPick(on ? null : r)}>
                    <td>{pairName(r)}</td>
                    <td>{kb(r.linear_bp)}</td>
                    <td>{`${r.a.mean.toFixed(1)} ± ${r.a.sd.toFixed(1)}`}</td>
                    <td>{`${r.b.mean.toFixed(1)} ± ${r.b.sd.toFixed(1)}`}</td>
                    <td>{r.ratio >= 1 ? `${r.ratio.toFixed(1)} times farther` : `${(1 / r.ratio).toFixed(1)} times closer`}</td>
                    <td>{pText(r.p)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
      {result && result.rows.length > 0 && <p className={cn('compare-note')}>Distances are in bead units, given as the mean and the standard deviation over the structures of each job. The p value is from a Mann-Whitney U test between the distances of the two jobs. Click a row to mark the pair in both structures.</p>}
      {result && result.skipped.length > 0 && (
        <div className={cn('pairs-skipped')} role="group" aria-label="Skipped lines">
          <p className={cn('compare-note')}>{`${result.skipped.length} line${result.skipped.length === 1 ? '' : 's'} could not be read as a pair.`}</p>
          <ul>
            {result.skipped.slice(0, 20).map((s) => (
              <li key={s.line}>
                <span className="mono">{`Line ${s.line}, ${s.text}`}</span> {s.reason}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}
