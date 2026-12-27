import { useEffect, useRef } from 'react'
import type { ComponentProps, KeyboardEvent, ReactNode, RefObject } from 'react'
import { Background } from '../shell/Background'
import type { DataProblem, Example } from './data'
import type { Loaded } from './useStatic'

export type Visit = { item: string | null; moves: number }
export type Tone = 'blue' | 'orange' | 'amber' | 'grey' | 'peach'

/** The band on top of a page. `side` is the summary card. */
export function Hero({ id = 'view-heading', title, text, side, headingRef }: {
  id?: string; title: string; text: ReactNode; side?: ReactNode; headingRef?: RefObject<HTMLHeadingElement | null>
}) {
  return <div className="hero">
    <Background />
    <div className={`wrap hero-inner${side ? ' hero-with-side' : ''}`}>
      <div><h1 id={id} tabIndex={-1} ref={headingRef}>{title}</h1><p className="hero-text">{text}</p></div>
      {side}
    </div>
  </div>
}

/** Counts as a bar and as a list. Before the data arrives (`count` is null) the card already has its final height. */
export function Summary({ title, items }: { title: ReactNode; items: { count: number | null; label: string; tone: Tone }[] }) {
  return <div className="summary">
    <p className="summary-title">{title}</p>
    <div className="summary-bar" aria-hidden="true">{items.map(({ count, tone }, index) =>
      <span key={index} className={`tone-${tone}`} style={{ flexGrow: count ?? 0 }} />)}</div>
    <ul>{items.map(({ count, label, tone }) => <li key={label}>
      <span className={`mark tone-${tone}`} aria-hidden="true" /><strong>{count ?? '–'}</strong><span>{label}</span></li>)}</ul>
  </div>
}

/** One page: its heading, its introduction and the part that needs a file. `side` gets null until the file is there. */
export function Page<T>({ name, visit, title, intro, side, state, retry, children }: {
  name: string; visit: Visit; title: string; intro: ReactNode; state: Loaded<T>; retry: () => void
  side?: (data: T | null) => ReactNode; children: (data: T) => ReactNode
}) {
  const { heading, again } = useVisit(name, visit, state.kind, retry)
  return <main className={`page-${name}`}>
    <Hero title={title} text={intro} headingRef={heading} side={side?.(state.kind === 'ready' ? state.data : null)} />
    <Waiting state={state} again={again} />
    {state.kind === 'ready' && children(state.data)}
  </main>
}

/** True from the press of a button that goes away until the focus is anywhere again. So a visitor who moved on is left alone. */
export function useFreeFocus() {
  const free = useRef(false)
  useEffect(() => {
    const taken = () => { free.current = false }
    document.addEventListener('focusin', taken)
    return () => document.removeEventListener('focusin', taken)
  }, [])
  return free
}

/** For a button that can get the focus from a pressed one: an Enter key that is still held down must not press it too. */
export function ignoreHeldEnter(event: KeyboardEvent) {
  if (event.repeat && event.key === 'Enter') event.preventDefault()
}

/**
 * The place that a link names gets the focus, as after the load of a new page. The first load leaves it alone.
 * "Try again" goes away when it is pressed. Then the page gets the focus, or the new button after another failure.
 */
export function useVisit(name: string, { item, moves }: Visit, kind: Loaded<unknown>['kind'], retry: () => void) {
  const heading = useRef<HTMLHeadingElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  const retried = useRef(false)
  const free = useFreeFocus()
  useEffect(() => {
    retried.current = false
    if (item || !moves) return
    window.scrollTo(0, 0)
    heading.current?.focus({ preventScroll: true })
  }, [item, moves])
  useEffect(() => {
    if (kind === 'loading') return
    if (retried.current && (!item || kind === 'failed')) {
      if (free.current) (kind === 'failed' ? button : heading).current?.focus({ preventScroll: true })
      return
    }
    if (!item) return
    // One picture later: new content and a jump in the same picture would count as a page that moves by itself.
    let timer = 0
    const frame = requestAnimationFrame(() => {
      timer = window.setTimeout(() => {
        if (retried.current && !free.current) return
        const found = document.getElementById(`${name}-${item}`) ?? heading.current
        found?.scrollIntoView?.({ block: 'start' })
        found?.focus({ preventScroll: true })
      })
    })
    return () => {
      cancelAnimationFrame(frame)
      window.clearTimeout(timer)
    }
  }, [name, item, moves, kind, free])
  const onClick = () => {
    retried.current = free.current = true
    retry()
  }
  return { heading, again: { ref: button, onClick, onKeyDown: ignoreHeldEnter } }
}

/** What a page shows while its file is on the way or missing. Nothing for a file that is there. */
export function Waiting<T>({ state, again }: { state: Loaded<T>; again: ComponentProps<'button'> }) {
  return <>
    <p className="sr-only" role="status">{state.kind === 'loading' ? 'Loading saved data.' : ''}</p>
    {state.kind === 'loading' && <div className="wrap page-wait" aria-hidden="true">Loading saved data…</div>}
    {state.kind === 'failed' && <Problem problem={state.problem} again={again} />}
  </>
}

function Problem({ problem, again }: { problem: DataProblem; again: ComponentProps<'button'> }) {
  const words = {
    missing: ['The data of this page is missing', 'The website was published without the file. Nothing on your side is wrong.'],
    unreachable: ['The data of this page did not arrive', 'Check the connection and try again.'],
    damaged: ['The data of this page is damaged', 'The file has another shape than expected, so no number from it is shown.'],
  }[problem.kind]
  return <div className="wrap"><section className="page-problem" role="alert">
    <h2>{words[0]}</h2>
    <p>{words[1]} File: <code>{problem.file}</code>. The Migration Lab and the debugger do not need it.</p>
    <button type="button" className="button" {...again}>Try again</button>
  </section></div>
}

export function AnswerLabel({ status }: { status: Example['status'] }) {
  return <span className={`tone-${answers[status].tone} tone-ink`}>{answers[status].label}</span>
}

export const answers: Record<Example['status'], { label: string; tone: Tone; meaning: string; limits?: string }> = {
  preserved: {
    label: 'Preserved', tone: 'blue', meaning: 'Saved runs show the same result.',
    limits: 'Small rounding differences are allowed. Two groupings count as equal when they put the same points together, even if the groups have other numbers. Other data can behave differently.',
  },
  changed: { label: 'Changed', tone: 'orange', meaning: 'Saved runs or a listed change show a difference.' },
  documented: { label: 'Documented only', tone: 'amber', meaning: 'The documentation says so. No run confirms it.' },
  undecided: { label: 'Undecided', tone: 'grey', meaning: 'Not enough evidence, so no answer.' },
}
