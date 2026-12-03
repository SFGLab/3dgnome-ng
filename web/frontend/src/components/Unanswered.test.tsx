import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { checkCopy } from '../test/copy'
import { Unanswered, Waiting } from './Unanswered'

const asked = { isError: false, error: null }
const refused = { isError: true, error: new Error('The server answered 500.') }

describe('the place of an answer that is not there', () => {
  it('is a busy mark while the question is asked', () => {
    const { container } = render(<Unanswered of={asked} className="view-box" />)
    expect(container.querySelector('.view-box')).toHaveAttribute('aria-busy', 'true')
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('shows a ring and the line of the wait', () => {
    const { container } = render(<Unanswered of={asked} label="Loading the genes." />)
    expect(screen.getByRole('status')).toHaveTextContent('Loading the genes.')
    expect(container.querySelector('.ring')).toHaveAttribute('aria-hidden')
    expect(checkCopy(container)).toEqual([])
  })

  it('is one line of a card or lies over a view', () => {
    const { container } = render(
      <>
        <Waiting kind="line" label="Loading the tracks." />
        <Waiting kind="over" label="Loading structure 5." />
      </>,
    )
    expect(container.querySelector('.waiting.line')).toHaveTextContent('Loading the tracks.')
    expect(container.querySelector('.waiting.over')).toHaveTextContent('Loading structure 5.')
  })

  it('has the message of the first question that failed', () => {
    const { container } = render(<Unanswered of={[asked, refused, { isError: true, error: new Error('another') }]} />)
    expect(screen.getByRole('alert')).toHaveTextContent('The server answered 500.')
    expect(container.querySelector('[aria-busy]')).toBeNull()
    expect(checkCopy(container)).toEqual([])
  })
})
