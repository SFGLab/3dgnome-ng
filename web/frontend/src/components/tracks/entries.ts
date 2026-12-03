/** The tracks a visitor is adding, in the Your own data dialog and on a job page. */
import { useRef, useState } from 'react'
import { ApiError, type HostedTrack, type UploadResult, uploadFile, uploadHosted, uploadLink } from '../../api'
import type { Entry } from '../upload/entry'
import { TRACK_COLOURS } from './palette'

/** A track file, link or track of the site in a dialog, with the name and the colour its track will have. `hosted` is the id of a track of the site. */
export type TrackEntry = Entry & { label: string; colour: number; hosted?: string }
/** A checked track upload with the name and the colour of its track, and the id of a track of the site. */
export type TrackChoice = { upload: UploadResult; name: string; colour: number; hosted?: string }

/** The most tracks a job holds, as the server has it. */
export const MAX_TRACKS = 8

/** Returns the first colour slot that none of the given ones is, and the slot used least when all are taken. */
export function freeSlot(used: number[]): number {
  const count = TRACK_COLOURS.map((_, slot) => used.filter((u) => u === slot).length)
  return count.indexOf(Math.min(...count))
}

/** Returns the name a track gets from the name of its file, without the extensions of a track file. */
export const labelOf = (file: string) => file.replace(/\.gz$/i, '').replace(/\.(bedgraph|bdg|bed|bw|bigwig|cov|txt|tsv)$/i, '') || file

/**
 * Keeps the track entries of a dialog and follows their uploads. An entry is there at once and the
 * outcome of its check is written into it when it arrives.
 * @param where the cell type and the region the server checks a track against
 * @param initial the tracks the dialog opens with
 * @param taken the colours of the tracks the job already has. A new track takes the first colour none of the others has.
 */
export function useTrackEntries(where: { cell: string; region: string }, initial: TrackChoice[] = [], taken: number[] = []) {
  const next = useRef(1000)
  const [entries, setEntries] = useState<TrackEntry[]>(() => initial.map((t, i) => ({ key: 900 + i, factor: '', name: t.upload.name, size: t.upload.size, result: t.upload, label: t.name, colour: t.colour, hosted: t.hosted })))
  const change = (key: number, patch: Partial<TrackEntry>) => setEntries((now) => now.map((e) => (e.key === key ? { ...e, ...patch } : e)))
  const follow = (name: string, size: number, work: () => Promise<UploadResult>, held?: HostedTrack) => {
    const key = next.current++
    setEntries((now) => {
      // A track of states has the colours of its states and takes no colour from the others.
      const used = [...taken, ...now.filter((e) => e.result?.track?.kind !== 'states').map((e) => e.colour)]
      // A track of the site keeps its own colour while no other track of the job has it.
      const colour = held && !used.includes(held.colour) ? held.colour : freeSlot(used)
      return [...now, { key, factor: '', name, size, label: held ? held.label : labelOf(name), colour, hosted: held?.id }]
    })
    work().then(
      (result) => change(key, { result }),
      (e: Error) => change(key, { failure: e.message, fix: e instanceof ApiError ? (e.fix ?? '') : '' }),
    )
  }
  return {
    entries,
    change,
    remove: (key: number) => setEntries((now) => now.filter((e) => e.key !== key)),
    addFiles: (files: FileList | File[] | null) => Array.from(files ?? []).forEach((file) => follow(file.name, file.size, () => uploadFile('track', file, where))),
    addLink: (url: string) => follow(url.split('?')[0].split('/').pop() || url, 0, () => uploadLink(url, where, 'track')),
    addHosted: (held: HostedTrack) => follow(held.label, 0, () => uploadHosted(held.id, where), held),
  }
}

/** Returns the checked tracks of a list of entries. */
export const chosen = (entries: TrackEntry[]): TrackChoice[] => entries.filter((e) => e.result?.ok).map((e) => ({ upload: e.result!, name: e.label.trim(), colour: e.colour, hosted: e.hosted }))
