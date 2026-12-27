import { useEffect, useState } from 'react'

export type View = 'home' | 'check' | 'changes' | 'results' | 'how' | 'debugger' | 'lab'
/** `item` names one example, change, table or run inside a view. */
export type Place = { view: View; item: string | null }

export const VIEWS: { view: View; label: string; title: string }[] = [
  { view: 'home', label: 'Start', title: 'DevResolve: when an upgrade changes results without an error' },
  { view: 'check', label: 'Sample checks', title: 'Sample checks | DevResolve' },
  { view: 'changes', label: 'Changes', title: 'Changes from 1.3.2 to 1.8.0 | DevResolve' },
  { view: 'results', label: 'Results', title: 'Results | DevResolve' },
  { view: 'how', label: 'How it works', title: 'How it works | DevResolve' },
  { view: 'debugger', label: 'Debugger', title: 'Debugger | DevResolve' },
  { view: 'lab', label: 'Migration Lab', title: 'Migration Lab | DevResolve' },
]

export const address = (view: View, item?: string) => `#${view}${item ? `/${item}` : ''}`

/** Null for a hash that is not a view, for example the link to a source inside a debugger result. */
export function readPlace(hash: string): Place | null {
  const match = /^#([a-z]+)(?:\/([a-z0-9-]{1,120}))?$/.exec(hash)
  const known = VIEWS.find((item) => item.view === match?.[1])
  return known ? { view: known.view, item: match![2] ?? null } : null
}

const HOME: Place = { view: 'home', item: null }

/** `moves` tells a view that the visitor asked for it, so that only then the focus moves. */
export function usePlace(): Place & { moves: number } {
  const [place, setPlace] = useState(() => ({ ...(readPlace(window.location.hash) ?? HOME), moves: 0 }))

  useEffect(() => {
    const follow = () => {
      const next = window.location.hash ? readPlace(window.location.hash) : HOME
      if (next) setPlace((previous) => ({ ...next, moves: previous.moves + 1 }))
    }
    window.addEventListener('hashchange', follow)
    return () => window.removeEventListener('hashchange', follow)
  }, [])

  return place
}
