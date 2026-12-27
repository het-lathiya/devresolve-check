import type { ReactNode } from 'react'

/**
 * Keeps room for the longest of several texts, at every width and in every font, so that a new text moves nothing.
 * The others are drawn invisibly by the style sheet: neither a screen reader nor a search in the page finds them.
 */
export function Steady({ texts, children }: { texts: string[]; children: ReactNode }) {
  return <div className="steady">
    {texts.map((text) => <span key={text} aria-hidden="true" data-text={text} />)}{children}
  </div>
}
