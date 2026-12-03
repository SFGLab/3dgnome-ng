/** The rows under the loops that a visitor hid for a job, in the storage of the browser. */
import { useCallback, useState } from 'react'

const KEY = 'gnome3d.rows'
// The jobs whose choices are kept, the ones changed last.
const MAX_JOBS = 60

type Kept = Record<string, { hidden: string[]; at: number }>

function all(): Kept {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? '{}')
    return raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {}
  } catch {
    return {}
  }
}

/** Returns the ids of the rows hidden for a job, by the page path of the job. */
export const hiddenRows = (url: string): string[] => (all()[url]?.hidden ?? []).filter((id) => typeof id === 'string')

/** Keeps the hidden rows of a job. A job with every row shown is forgotten. */
export function setHiddenRows(url: string, hidden: string[]): void {
  const kept = all()
  if (hidden.length) kept[url] = { hidden, at: Date.now() }
  else delete kept[url]
  const newest = Object.fromEntries(
    Object.entries(kept)
      .sort((a, b) => b[1].at - a[1].at)
      .slice(0, MAX_JOBS),
  )
  try {
    localStorage.setItem(KEY, JSON.stringify(newest))
  } catch {
    // A browser without storage keeps the choice for this visit of the page alone.
  }
}

/**
 * Returns the hidden rows of a job as a set and a function that shows or hides one row.
 * @param url the page path of the job
 */
export function useHiddenRows(url: string): [ReadonlySet<string>, (id: string, shown: boolean) => void] {
  const [at, setAt] = useState(() => ({ url, hidden: new Set(hiddenRows(url)) }))
  // The page of another job reads the choice of that job.
  const now = at.url === url ? at : { url, hidden: new Set(hiddenRows(url)) }
  if (now !== at) setAt(now)
  const show = useCallback(
    (id: string, shown: boolean) => {
      setAt((was) => {
        const hidden = new Set(was.url === url ? was.hidden : hiddenRows(url))
        if (shown) hidden.delete(id)
        else hidden.add(id)
        setHiddenRows(url, [...hidden])
        return { url, hidden }
      })
    },
    [url],
  )
  return [now.hidden, show]
}
