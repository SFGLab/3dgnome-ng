import { askedOf, ApiError, jobApi, type Loop } from '../api'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { useParams, useSearchParams } from 'react-router-dom'
import { JobSidePanel } from '../job/SidePanel'
import { Compare } from '../job/compare/Compare'
import { Progress } from '../job/Progress'
import { ContactMapTab } from '../job/ContactMapTab'
import { GenesPanel } from '../job/GenesPanel'
import { LogTab } from '../job/LogTab'
import { LoopsTab } from '../job/LoopsTab'
import { StructureTab } from '../job/StructureTab'
import { JobTabs, type Tab } from '../job/Tabs'
import { Unanswered, Waiting } from '../components/Unanswered'
import { NotFound } from './NotFound'
import { scoped } from '../lib/css'
import sheet from '../job/job.module.css'

const cn = scoped(sheet)

/** Returns true for an answer of the server that it has no such job. */
const missing = (error: unknown) => error instanceof ApiError && error.status === 404

/** The explorer of one job, with its side panel, its tabs and its state while it is not done. */
export function Job({ kind, pollMs = 5000 }: { kind: 'jobs' | 'p'; pollMs?: number }) {
  const { key = '' } = useParams()
  const api = useMemo(() => jobApi(kind, key), [kind, key])
  const [params, setParams] = useSearchParams()
  const tab = (params.get('tab') as Tab) ?? 'structure'
  // The structure the visitor chose. Until they choose, the page shows the medoid of the ensemble.
  const [chosen, setSelected] = useState<number | null>(null)
  // The tab and the comparison are history entries in the URL. Back returns to the previous tab
  // or closes the comparison.
  const compareTo = params.get('compare')
  const comparing = compareTo !== null
  const go = (next: Record<string, string>) => setParams(next)
  const [gene, setGeneState] = useState<string | null>(params.get('gene'))
  // An example names the enhancer of its gene. It is marked until another gene is selected.
  const [enhancer, setEnhancer] = useState<number | null>(Number(params.get('enhancer')) || null)
  const setGene = (g: string | null) => {
    if (g !== gene) setEnhancer(null)
    setGeneState(g)
  }
  const [geneFilter, setGeneFilter] = useState('')
  const [loop, setLoop] = useState<Loop | null>(null)
  const summary = useQuery({
    ...askedOf(api).summary(),
    // A finished job is not asked for again. A job the site does not have
    // is not asked for again either.
    refetchInterval: (q) => ((q.state.data && ['done', 'failed'].includes(q.state.data.state)) || missing(q.state.error) ? false : pollMs),
    retry: (failures, error) => !missing(error) && failures < 3,
  })
  // The medoid, the most compact and a random structure of a finished job.
  const picks = useQuery({ ...askedOf(api).picks(), enabled: summary.data?.state === 'done' })
  const client = useQueryClient()
  // The address of a job the site does not have, a deleted private job for one, gets the page of a missing address.
  if (summary.isError && missing(summary.error)) return <NotFound />
  if (summary.isError)
    return (
      <div className={cn('job-page')}>
        <p className={cn('job-message')}>{summary.error.message}</p>
      </div>
    )
  if (!summary.data) return <Unanswered of={summary} className={cn('job-page waiting-page')} label="Reading the job." />
  const s = summary.data
  const selected = chosen ?? picks.data?.medoid ?? 1
  // The first view waits for the medoid. A view of structure 1 that then turns into another would load two structures.
  const settled = chosen !== null || !picks.isPending
  const pick = async (which: 'medoid' | 'compact' | 'random') => setSelected((await client.fetchQuery(askedOf(api).picks()))[which])
  return (
    <div className={cn('job-page')}>
      <JobSidePanel api={api} summary={s} selected={selected} medoid={picks.data?.medoid} onSelect={setSelected} onPick={(w) => void pick(w)} />
      <div className={cn('job-main')}>
        {s.state === 'done' ? (
          <>
            <JobTabs
              tab={tab}
              counts={{ genes: s.genes, loops: s.loop_count }}
              comparing={comparing}
              zipUrl={api.zipUrl}
              onTab={(t) => go({ tab: t })}
              onCompare={() => go(comparing ? { tab } : { tab, compare: '' })}
            />
            <div className={cn('tab-body')} role="tabpanel">
              {!settled && (
                <div className={cn('view-box')} aria-busy="true">
                  <Waiting label="Reading the structures." />
                </div>
              )}
              {settled && comparing && (
                <Compare
                  key={compareTo}
                  api={api}
                  summary={s}
                  selected={selected}
                  gene={gene}
                  enhancer={enhancer}
                  onGene={setGene}
                  initial={compareTo || null}
                  onOther={(url) => go({ tab, compare: url ?? '' })}
                  onClose={() => go({ tab })}
                />
              )}
              {settled && !comparing && tab === 'structure' && (
                <StructureTab
                  api={api}
                  summary={s}
                  selected={selected}
                  gene={gene}
                  enhancer={enhancer}
                  onGene={setGene}
                  loop={loop}
                  onLoop={setLoop}
                  onOpenGenes={(g) => {
                    setGeneFilter(g)
                    go({ tab: 'genes' })
                  }}
                />
              )}
              {!comparing && tab === 'genes' && (
                <GenesPanel
                  api={api}
                  summary={s}
                  filter={geneFilter}
                  selected={gene}
                  onSelect={(g) => {
                    setLoop(null)
                    setGene(g)
                    go({ tab: 'structure' })
                  }}
                />
              )}
              {!comparing && tab === 'contacts' && <ContactMapTab api={api} summary={s} />}
              {!comparing && tab === 'loops' && (
                <LoopsTab
                  api={api}
                  onShow={(l) => {
                    setGene(null)
                    setLoop(l)
                    go({ tab: 'structure' })
                  }}
                />
              )}
              {!comparing && tab === 'log' && <LogTab api={api} />}
            </div>
          </>
        ) : s.state === 'failed' ? (
          <div className={cn('job-message')}>
            <p className="field-error">{s.error}</p>
            {s.log_tail && <pre className={cn('log-tail')}>{s.log_tail}</pre>}
          </div>
        ) : (
          <div className={cn('job-message')}>
            <Progress summary={s} />
          </div>
        )}
      </div>
    </div>
  )
}
