import { afterEach, describe, expect, it, vi } from 'vitest'
import { addRemoved, forgetJob, JOBS_EDITED, recentJobs, rememberJob, removedJobs, withoutRemoved, type RecentJob } from './recent'

const job = (n: number): RecentJob => ({ url: `/jobs/${n}`, label: `GM12878 chr1:${n}`, name: '', at: n })

describe('recent jobs', () => {
  afterEach(() => {
    localStorage.clear()
    vi.restoreAllMocks()
  })

  it('lists the newest first', () => {
    rememberJob(job(1))
    rememberJob(job(2))
    expect(recentJobs().map((j) => j.url)).toEqual(['/jobs/2', '/jobs/1'])
  })

  it('keeps fifty jobs', () => {
    for (let i = 0; i < 52; i++) rememberJob(job(i))
    expect(recentJobs()).toHaveLength(50)
    expect(recentJobs()[0].url).toBe('/jobs/51')
  })

  it('lists a job once', () => {
    rememberJob(job(1))
    rememberJob(job(1))
    expect(recentJobs()).toHaveLength(1)
  })

  it('takes a job off the list and keeps the time of the removal', () => {
    rememberJob(job(1))
    rememberJob(job(2))
    const edited = vi.fn()
    window.addEventListener(JOBS_EDITED, edited)
    const before = Date.now()
    forgetJob('/jobs/1')
    window.removeEventListener(JOBS_EDITED, edited)
    expect(recentJobs().map((j) => j.url)).toEqual(['/jobs/2'])
    expect(removedJobs()['/jobs/1']).toBeGreaterThanOrEqual(before)
    expect(edited).toHaveBeenCalledTimes(1)
  })

  it('keeps a job that was added again after its removal', () => {
    const jobs = [{ ...job(1), edited: 20 }, { ...job(2), edited: 5 }, job(3)]
    expect(withoutRemoved(jobs, { '/jobs/1': 10, '/jobs/2': 10, '/jobs/4': 10 }).map((j) => j.url)).toEqual(['/jobs/1', '/jobs/3'])
  })

  it('keeps the later time of a removal and the newest two hundred removals', () => {
    addRemoved({ '/jobs/a': 5 })
    expect(addRemoved({ '/jobs/a': 3, '/jobs/b': 4 })).toEqual({ '/jobs/a': 5, '/jobs/b': 4 })
    const many = Object.fromEntries(Array.from({ length: 220 }, (_, i) => [`/jobs/k${i}`, 100 + i]))
    const kept = addRemoved(many)
    expect(Object.keys(kept)).toHaveLength(200)
    expect(kept['/jobs/a']).toBeUndefined()
    expect(kept['/jobs/k219']).toBe(319)
  })

  it('returns no jobs when the storage throws', () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    expect(recentJobs()).toEqual([])
  })
})
