import { useEffect, useRef, useState } from 'react'
import type { MouseEvent } from 'react'
import { address, VIEWS } from '../views'
import type { View } from '../views'
import './shell.css'

const skips: Partial<Record<View, { id: string; label: string }>> = {
  debugger: { id: 'report', label: 'Skip to report' }, lab: { id: 'lab-heading', label: 'Skip to migration report' },
}
const pages = VIEWS.filter(({ view }) => view !== 'home' && view !== 'debugger')
const tools = [...pages, ...VIEWS.filter(({ view }) => view === 'debugger')]

function Links({ items, view, onChoose }: { items: typeof VIEWS; view: View; onChoose?: (event: MouseEvent<HTMLAnchorElement>) => void }) {
  return items.map((item) => <a key={item.view} href={address(item.view)} onClick={onChoose}
    data-label={item.label} aria-current={view === item.view ? 'page' : undefined}>{item.label}</a>)
}

export function Header({ view }: { view: View }) {
  const skip = skips[view] ?? { id: 'view-heading', label: 'Skip to content' }
  return <header className="site-header">
    <div className="wrap header-inner">
      {/* The address names the view, so the skip link moves the focus itself and leaves the address alone. */}
      <a className="skip-link" href={`#${skip.id}`} onClick={(event) => {
        event.preventDefault()
        document.getElementById(skip.id)?.focus()
      }}>{skip.label}</a>
      <a className="brand" href={address('home')}>
        <svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true">
          <rect x="1" y="6" width="17" height="6" rx="3" fill="#2451d6" /><rect x="8" y="14" width="17" height="6" rx="3" fill="#d9480f" /></svg>
        <span>DevResolve</span></a>
      <nav className="header-nav" aria-label="Main"><Links items={pages} view={view} /></nav>
      <a className="header-cta" href={address('debugger')} aria-current={view === 'debugger' ? 'page' : undefined}>Open debugger</a>
      <Menu view={view} />
    </div>
  </header>
}

/** The links on a narrow screen. They lie over the page, so opening them moves nothing. */
function Menu({ view }: { view: View }) {
  const [open, setOpen] = useState(false)
  const area = useRef<HTMLDivElement>(null)
  const button = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return
    const close = () => setOpen(false)
    const press = (event: PointerEvent) => { if (!area.current?.contains(event.target as Node)) close() }
    const key = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      close()
      button.current?.focus()
    }
    const wide = window.matchMedia?.('(min-width: 861px)')
    document.addEventListener('pointerdown', press)
    document.addEventListener('keydown', key)
    window.addEventListener('hashchange', close)
    wide?.addEventListener('change', close)
    return () => {
      document.removeEventListener('pointerdown', press)
      document.removeEventListener('keydown', key)
      window.removeEventListener('hashchange', close)
      wide?.removeEventListener('change', close)
    }
  }, [open])

  const choose = (event: MouseEvent<HTMLAnchorElement>) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey) return
    setOpen(false)
    // A new page puts the focus on its heading. The page that is open already does nothing, so the button takes it.
    if (event.currentTarget.hash === window.location.hash) button.current?.focus()
  }

  return <div className="menu" ref={area} onBlur={({ relatedTarget }) => {
    if (relatedTarget && !area.current?.contains(relatedTarget)) setOpen(false)
  }}>
    <button type="button" ref={button} className="button menu-button" aria-expanded={open} aria-controls="site-menu"
      onClick={() => setOpen(!open)}>Menu</button>
    {open && <nav id="site-menu" aria-label="Menu"><Links items={tools} view={view} onChoose={choose} /></nav>}
  </div>
}
