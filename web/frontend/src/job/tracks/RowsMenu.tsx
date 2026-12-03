import { ChevronDown } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { scoped } from '../../lib/css'
import sheet from './tracks-card.module.css'

const cn = scoped(sheet)

/** One row under the loops, by its id and the name the list shows. */
export type Row = { id: string; name: string }

/**
 * The choice of the rows drawn under the loops, a button that opens a list with a checkbox for
 * each row.
 * @param rows every row the view can draw, in the order it draws them
 * @param hidden the ids of the rows that are not drawn
 * @param onShow takes the id of a row and true to draw it, false to hide it
 */
export function RowsMenu({ rows, hidden, onShow }: { rows: Row[]; hidden: ReadonlySet<string>; onShow: (id: string, shown: boolean) => void }) {
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  // A press outside the button and its list closes the list.
  useEffect(() => {
    if (!open) return
    const away = (e: PointerEvent) => {
      if (!box.current?.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', away)
    return () => document.removeEventListener('pointerdown', away)
  }, [open])
  const shown = rows.filter((r) => !hidden.has(r.id)).length
  return (
    <div className={cn('rows-pick')} ref={box} onKeyDown={(e) => e.key === 'Escape' && setOpen(false)}>
      <button type="button" className={cn('rows-button')} aria-haspopup="true" aria-expanded={open} title="Choose the rows that are shown under the loops" onClick={() => setOpen(!open)}>
        {shown === rows.length ? 'Rows' : `Rows, ${shown} of ${rows.length}`}
        <ChevronDown size={13} aria-hidden />
      </button>
      {open && (
        <div className={cn('rows-menu')} role="group" aria-label="Rows under the loops">
          {rows.map((r) => (
            <label key={r.id} className={cn('rows-item')}>
              <input type="checkbox" checked={!hidden.has(r.id)} onChange={(e) => onShow(r.id, e.target.checked)} />
              <span>{r.name}</span>
            </label>
          ))}
        </div>
      )}
    </div>
  )
}
