import { scoped } from '../lib/css'
import sheet from './waiting.module.css'

const cn = scoped(sheet)

/** One question of a page to the server, with its failure and the message of the failure. */
type Asked = { isError: boolean; error: Error | null }

/** The mark of a wait, a turning ring. */
export function Spinner() {
  return <span className={cn('ring')} aria-hidden />
}

/**
 * The ring with a line that says what the page reads. It fills its box. It appears when the wait
 * is longer than a moment.
 * @param label the line, a sentence
 * @param kind over lays it on a view that keeps what it showed, line makes it one line of a card
 */
export function Waiting({ label, kind }: { label: string; kind?: 'over' | 'line' }) {
  return (
    <div className={cn(kind ? `waiting ${kind}` : 'waiting')} role="status">
      <span className={cn('waiting-mark')}>
        <Spinner />
        <span>{label}</span>
      </span>
    </div>
  )
}

/**
 * The place of an answer that is not there. A question the server refused or did not answer shows
 * its message. A question still asked shows the ring and the line of a wait.
 * @param of the questions the view waits for
 * @param label the line of the wait
 */
export function Unanswered({ of, className, label = 'Reading the data.' }: { of: Asked | Asked[]; className?: string; label?: string }) {
  const failed = [of].flat().find((q) => q.isError)
  if (!failed)
    return (
      <div className={className} aria-busy="true">
        <Waiting label={label} />
      </div>
    )
  return (
    <div className={className}>
      <p className="field-error" role="alert">
        {failed.error?.message}
      </p>
    </div>
  )
}
