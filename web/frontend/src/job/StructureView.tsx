import { Expand, Camera, RotateCcw } from 'lucide-react'
import { Waiting } from '../components/Unanswered'
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import type { Annotations, Structure } from '../api'
import { stretch } from './chain'
import { chromatinAt, MODES, readPalette, type Mode } from './colors'
import { type Drawn, formatValue, rampAt, valueColour, valueText } from '../components/tracks/palette'
import { bp as fmt } from '../lib/format'
import { Scene, type Marker, type SceneHandle } from './Scene'
import { saveDataUrl } from './export/savePng'
import { chainColors, beadAt, chainAt, FOCUS_REACH, focusRanges } from './structure'
import { scoped } from '../lib/css'
import sheet1 from './job.module.css'
import sheet2 from './tracks/tracks-card.module.css'

const cn = scoped(sheet1, sheet2)

export type HoverInfo = { lines: string[]; x: number; y: number; index: number }

type Props = {
  structure: Structure
  annotations: Annotations
  region: [number, number]
  chrom?: string
  index: number
  total: number
  mode: Mode
  onMode: (m: Mode) => void
  markers?: Marker[]
  /**
   * The beads of a selection, the promoter and the enhancer of a gene or a measured pair. A short
   * stretch of the chain at each stays solid and the rest is drawn see through.
   */
  focusBeads?: number[]
  onPickBead?: (bead: number) => void
  /** The genomic position of the chain under the pointer, null when the pointer leaves it. */
  onHoverPosition?: (bp: number | null) => void
  /** Drawn between the toolbar and the 3D box. */
  above?: ReactNode
  /** A stretch of the genome, in bp, whose chain stays solid while the rest is see through. */
  focusSpan?: [number, number] | null
  toolbarStart?: ReactNode
  toolbarEnd?: ReactNode
  /** The tracks of the job. The box at the pointer has the value of each on the bead. */
  tracks?: Drawn[]
  /** The track the model is coloured by, in place of the mode. */
  paint?: Drawn | null
  /** False for a view whose colouring is chosen elsewhere on the page. The toolbar then has no colour bar. */
  bar?: boolean
  /** The line of a wait, while the structure shown is the one before the structure asked for. */
  busy?: string
}

const NO_TRACKS: Drawn[] = []
const NO_BEADS: number[] = []

/** The 3D view of the Structure tab, with the toolbar, the coloured chain, the hover box, the legend and the caption. */
export function StructureView({ structure, annotations, region, chrom = '', index, total, mode, onMode, markers, focusBeads = NO_BEADS, onPickBead, onHoverPosition, above, focusSpan = null, toolbarStart, toolbarEnd, tracks = NO_TRACKS, paint = null, bar = true, busy }: Props) {
  const scene = useRef<SceneHandle>(null)
  const box = useRef<HTMLDivElement>(null)
  const [hover, setHover] = useState<HoverInfo | null>(null)
  // The focus follows the pointer with a short delay and leaves with a longer one. A pointer that
  // crosses the model does not flash the whole chain.
  const [held, setHeld] = useState<number | null>(null)
  const over = hover?.index ?? null
  useEffect(() => {
    const t = setTimeout(() => setHeld(over), over === null ? 250 : 120)
    return () => clearTimeout(t)
  }, [over])
  // Keyed on the numbers of the beads. A parent passes a new array each render and a new focus
  // would recolour the whole chain on every pointer move.
  const beadsKey = focusBeads.join(',')
  const focus = useMemo(() => {
    const n = structure.chain.length
    const ranges = focusRanges(structure, focusBeads)
    if (held !== null && held < n) ranges.push(stretch(held, n, FOCUS_REACH))
    if (focusSpan) ranges.push([chainAt(structure.chain, focusSpan[0]), chainAt(structure.chain, focusSpan[1])])
    return ranges
  }, [structure, beadsKey, held, focusSpan?.[0], focusSpan?.[1]]) // eslint-disable-line react-hooks/exhaustive-deps
  const palette = useMemo(readPalette, [])
  const points = useMemo(() => structure.chain.map(([x, y, z]) => [x, y, z] as [number, number, number]), [structure])
  // Keyed on the numbers of the region. A parent passes a new array each render and a new colour
  // array would rebuild every tube of the chain on every hover.
  const colors = useMemo(() => {
    if (!paint) return chainColors(structure, annotations, region, mode, palette)
    // A bead the track says nothing about has the grey of plain chromatin, toned by its position.
    const span = Math.max(region[1] - region[0], 1)
    return structure.chain.map((p) => valueColour(paint, paint.track.values[beadAt(structure.beads, p[3])]) ?? chromatinAt(palette.chromatin, Math.min(1, Math.max(0, (p[3] - region[0]) / span))))
  }, [structure, annotations, region[0], region[1], mode, palette, paint]) // eslint-disable-line react-hooks/exhaustive-deps

  const describe = (i: number): string[] => {
    const k = beadAt(structure.beads, structure.chain[i][3])
    const [s, e] = structure.beads[k]
    const lines = [`${chrom}${chrom ? ':' : ''}${fmt(s)}-${fmt(e)}`]
    const gene = annotations.genes.find((g) => Math.abs(g.tss - (s + e) / 2) <= 5000)
    lines.push(`bead ${fmt(k + 1)}${gene ? `, at the TSS of ${gene.name}` : ''}`)
    const anchor = structure.anchors.find((a) => a.bead === k)
    if (anchor && anchor.loops.length) {
      const factors = [...new Set(anchor.loops.map((l) => l.factor))].join(' and ')
      lines.push(`${factors} anchor, ${anchor.loops.length} loop${anchor.loops.length === 1 ? '' : 's'}`)
    }
    // The track the model is coloured by is first.
    for (const d of [...tracks].sort((a, b) => Number(b === paint) - Number(a === paint))) lines.push(`${d.track.name}: ${valueText(d.track, d.track.values[k])}`)
    return lines
  }

  const painted: [string, string][] = !paint
    ? []
    : paint.track.kind === 'signal'
      ? [['no data', palette.chromatin]]
      : paint.track.kind === 'intervals'
        ? [
            [paint.track.name, paint.colour],
            ['outside', palette.chromatin],
          ]
        : [...paint.track.states.map((s, i) => [s.name, paint.states[i]] as [string, string]), ['no state', palette.chromatin]]
  const legend: [string, string][] = paint
    ? painted
    : mode === 'elements'
      ? [
          ['promoters', palette.promoter],
          ['enhancers', palette.enhancer],
          ['chromatin', palette.chromatin],
        ]
      : mode === 'factor'
        ? [
            ['CTCF anchors', palette.ctcf],
            ['RNAPII anchors', palette.rnapii],
            ['chromatin', palette.chromatin],
          ]
        : [
            ['region start', '#D6E6F8'],
            ['region end', '#1C3F7A'],
          ]

  return (
    <div className={cn(above ? 'structure-view with-above' : 'structure-view')}>
      <div className={cn('view-toolbar')}>
        {toolbarStart}
        {bar && (
          <div className="segmented" role="group" aria-label="Colour by">
            {MODES.map(([id, label]) => (
              <button key={id} type="button" aria-pressed={!paint && mode === id} onClick={() => onMode(id)}>
                {label}
              </button>
            ))}
          </div>
        )}
        {toolbarEnd}
        {/* One group. The three wrap together and none is left alone on a row. */}
        <div className={cn('tool-group')}>
        <button type="button" className={cn('icon-tool')} aria-label="Reset view" onClick={() => scene.current?.reset()}>
          <RotateCcw size={15} aria-hidden />
        </button>
        <button
          type="button"
          className={cn('icon-tool')}
          aria-label="Save as PNG"
          onClick={() => {
            const url = scene.current?.png()
            if (url) saveDataUrl(url, `structure_${index}`)
          }}
        >
          <Camera size={15} aria-hidden />
        </button>
        <button type="button" className={cn('icon-tool')} aria-label="Full screen" onClick={() => void box.current?.requestFullscreen?.()}>
          <Expand size={15} aria-hidden />
        </button>
        </div>
      </div>
      {above}
      <div className={cn(busy ? 'view-box busy' : 'view-box')} ref={box} aria-busy={busy ? true : undefined}>
        {busy && <Waiting kind="over" label={busy} />}
        <Scene
          ref={scene}
          points={points}
          colors={colors}
          markers={markers}
          focus={focus}
          hovered={hover?.index ?? null}
          onHover={(i, x, y) => {
            setHover(i === null ? null : { lines: describe(i), x, y, index: i })
            onHoverPosition?.(i === null ? null : structure.chain[i][3])
          }}
          onPick={(i) => onPickBead?.(beadAt(structure.beads, structure.chain[i][3]))}
        />
        {hover && (
          <div className={cn('hover-box')} style={{ left: hover.x + 22, top: hover.y + 22 }}>
            {hover.lines.map((l, i) => (
              <span key={i} className={i === 0 ? 'mono' : undefined}>
                {l}
              </span>
            ))}
          </div>
        )}
        <ul className={cn(legend.length > 4 ? 'view-legend column' : 'view-legend')} aria-label={paint ? `Colours of ${paint.track.name}` : 'Colours'}>
          {paint?.track.kind === 'signal' && paint.track.range && (
            <li>
              {formatValue(paint.track.range[0])}
              <span className={cn('legend-ramp')} style={{ background: `linear-gradient(to right, ${rampAt(paint.colour, 0)}, ${rampAt(paint.colour, 0.5)}, ${rampAt(paint.colour, 1)})` }} />
              {`${formatValue(paint.track.range[1])} ${paint.track.name}`}
            </li>
          )}
          {legend.map(([label, color]) => (
            <li key={label}>
              <span className={cn('swatch')} style={{ background: color }} />
              {label}
            </li>
          ))}
        </ul>
      </div>
      <p className={cn('view-caption')}>
        Structure {index} of {total}, about one bead per kb. Drag to rotate and scroll to zoom. Hover over a bead to see its position. The chain at the pointer and at each selected bead stays solid and the rest turns see through. Click two beads to measure the distance between them.
      </p>
    </div>
  )
}
