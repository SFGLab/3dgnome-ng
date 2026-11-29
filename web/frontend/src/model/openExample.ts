import { api } from '../api'
import type { Example } from './examples'
import type { Factors } from './form'
import { fromExample, toFormData } from './request'

/**
 * Structures an example job asks for. Ten left the mean distance of a pair too uncertain: two runs of one
 * request differed by a third of the difference an example shows. The first run of an example takes minutes.
 * The server gives every later visitor the same job, the first job of the request.
 */
export const EXAMPLE_STRUCTURES = 100

/** Returns the request of an example for one loop set and one cell type, without the settings of the form. */
const request = (e: Example, factors: Factors, cell = e.cell) => toFormData({ ...fromExample(e), cell, factors, structures: EXAMPLE_STRUCTURES }, {}, false)

/**
 * Submits the request of an example, which the server answers with the shared job, finished or
 * running. Returns the page to open, the job on its tab or with the comparison. The job is not
 * added to the list of My jobs. That list holds the jobs submitted from the form.
 */
export async function openExample(e: Example): Promise<string> {
  // The gene the job opens with and, for an example about one enhancer, that enhancer.
  const marked = { ...(e.gene ? { gene: e.gene } : {}), ...(e.gene && e.enhancer ? { enhancer: String(e.enhancer) } : {}) }
  if (e.compareCell) {
    // Two cell types on one region.
    const first = await api.submit(request(e, e.factors))
    const second = await api.submit(request(e, e.factors, e.compareCell))
    return `${first.url}?${new URLSearchParams({ compare: second.url, ...(e.gene ? { gene: e.gene } : {}) })}`
  }
  const { url } = await api.submit(request(e, e.factors))
  if (e.compareFactors) {
    const other = await api.submit(request(e, e.compareFactors))
    return `${url}?${new URLSearchParams({ compare: other.url, ...marked })}`
  }
  const q = new URLSearchParams({ ...(e.tab ? { tab: e.tab } : {}), ...marked }).toString()
  return q ? `${url}?${q}` : url
}
