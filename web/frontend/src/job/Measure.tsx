import { ListPlus } from 'lucide-react'
import { useState } from 'react'
import type { Distance } from '../api'
import { addPairLines } from '../lib/pairsList'
import { scoped } from '../lib/css'
import sheet from './job.module.css'

const cn = scoped(sheet)

/**
 * The Distance A to B card, with the mean and SD over the ensemble, the value in this structure, a
 * dot per structure and the two positions. With `list` the card adds its pair to the list of
 * pairs of the job, which the comparison with another job measures.
 * @param list the page path of the job, the chromosome and the name of the pair
 */
export function DistanceCard({ d, current, labels, list }: { d: Distance; current: number; labels: [string, string]; list?: { url: string; chrom: string; name: string } }) {
  // The pair the button was last pressed for and whether it was new to the list. The words under
  // the button are for that pair alone.
  const [added, setAdded] = useState<{ line: string; fresh: boolean } | null>(null)
  const line = list ? `${list.chrom}:${d.a.bp} ${list.chrom}:${d.b.bp} ${list.name}`.trim() : ''
  const lo = Math.min(...d.values)
  const hi = Math.max(...d.values)
  const x = (v: number) => (hi > lo ? ((v - lo) / (hi - lo)) * 100 : 50)
  const here = d.values[current - 1]
  return (
    <section className={cn('side-card dark-border')} aria-label="Distance A to B">
      <p className={cn('card-label')}>Distance A to B</p>
      <p className={cn('big')}>
        <span className={cn('big-value')}>{`${d.mean.toFixed(1)} ± ${d.sd.toFixed(1)}`}</span> <span className={cn('unit')}>bead units</span>
      </p>
      <p className={cn('card-text')}>
        {`Mean and standard deviation over ${d.n} structure${d.n === 1 ? '' : 's'}.`}
        {here !== undefined && ` The value in this structure is ${here.toFixed(1)}.`}
      </p>
      <div className={cn('strip')} aria-hidden>
        <span className={cn('axis')} />
        {d.values.map((v, i) => (
          <span key={i} className={cn(i === current - 1 ? 'dot current' : 'dot')} style={{ left: `${x(v)}%` }} />
        ))}
      </div>
      <p className={cn('point')}>
        <span className={cn('marker')}>A</span> {labels[0]}
      </p>
      <p className={cn('point')}>
        <span className={cn('marker')}>B</span> {labels[1]}
      </p>
      {list && (
        <>
          <button type="button" className={cn('card-action')} onClick={() => setAdded({ line, fresh: addPairLines(list.url, [line]) > 0 })}>
            <ListPlus size={14} aria-hidden /> Add to your pairs
          </button>
          {added?.line === line && (
            <p className={cn('card-text')} role="status">
              {added.fresh ? 'Added to your list. Open Compare with another job to see the distance of each pair of the list in both jobs.' : 'This pair is already in your list.'}
            </p>
          )}
        </>
      )}
    </section>
  )
}
