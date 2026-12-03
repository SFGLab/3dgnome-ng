/** The list of pairs of places a visitor keeps for a job, in the storage of the browser. */

const KEY = 'gnome3d.pairs'
// The jobs whose lists are kept, the ones changed last.
const MAX_JOBS = 30

/** Fired on the window after a list changed. */
export const PAIRS_CHANGED = 'gnome3d:pairs-changed'

type Kept = Record<string, { text: string; at: number }>

function all(): Kept {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? '{}')
    return raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {}
  } catch {
    return {}
  }
}

/** Returns the list of a job by the page path of the job, empty without one. */
export const pairsText = (url: string) => all()[url]?.text ?? ''

/** Keeps the list of a job. An empty list is forgotten. */
export function setPairsText(url: string, text: string): void {
  const kept = all()
  if (text.trim()) kept[url] = { text, at: Date.now() }
  else delete kept[url]
  const newest = Object.fromEntries(
    Object.entries(kept)
      .sort((a, b) => b[1].at - a[1].at)
      .slice(0, MAX_JOBS),
  )
  try {
    localStorage.setItem(KEY, JSON.stringify(newest))
  } catch {
    // A browser without storage keeps the list for this visit of the page alone.
  }
  window.dispatchEvent(new Event(PAIRS_CHANGED))
}

/** Adds lines to the end of the list of a job. A line the list has is not added again. Returns the lines added. */
export function addPairLines(url: string, lines: string[]): number {
  const have = pairsText(url)
  const seen = new Set(have.split('\n').map((l) => l.trim()))
  const fresh: string[] = []
  for (const line of lines.map((l) => l.trim())) {
    if (!line || seen.has(line)) continue
    seen.add(line)
    fresh.push(line)
  }
  if (fresh.length) setPairsText(url, [have.trimEnd(), ...fresh].filter(Boolean).join('\n') + '\n')
  return fresh.length
}

/** Returns the lines of a list that are pairs, without comments and empty lines. */
export const pairLines = (text: string) => text.split('\n').filter((l) => l.trim() && !l.trim().startsWith('#')).length
