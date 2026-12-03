import { useEffect, useState } from 'react'
import { PAIRS_CHANGED, pairLines, pairsText } from '../../lib/pairsList'

/** Returns the number of pairs in the list of a job, read again after every change of the list. */
export function usePairCount(url: string): number {
  const [count, setCount] = useState(() => pairLines(pairsText(url)))
  useEffect(() => {
    const read = () => setCount(pairLines(pairsText(url)))
    read()
    window.addEventListener(PAIRS_CHANGED, read)
    return () => window.removeEventListener(PAIRS_CHANGED, read)
  }, [url])
  return count
}
