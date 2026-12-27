import type { MouseEvent } from 'react'
import { address, VIEWS } from '../views'
import type { View } from '../views'

const groups: [string, View[]][] = [
  ['Tools', ['check', 'debugger', 'lab']], ['Evidence', ['changes', 'results']], ['Method', ['how']],
]

const CODE = 'https://github.com/het-lathiya/devresolve-check'

/** The link to the page that is open already changes no address, so it goes back to the top itself. */
function backToTop(event: MouseEvent<HTMLAnchorElement>) {
  if (event.currentTarget.hash !== window.location.hash) return
  window.scrollTo(0, 0)
  document.querySelector<HTMLElement>('main:not([hidden]) h1')?.focus({ preventScroll: true })
}

export function Footer() {
  return <footer className="site-footer dark">
    <div className="wrap footer-columns">
      <div>
        <strong className="footer-name">DevResolve</strong>
        <p>Finds scikit-learn calls that change their result after an upgrade.</p>
        <p>Built by Het Lathiya. <a href={CODE}>Code</a></p>
      </div>
      {groups.map(([name, views]) => <div key={name}>
        <p className="footer-title" id={`footer-${name}`}>{name}</p>
        <ul aria-labelledby={`footer-${name}`}>{views.map((view) => <li key={view}>
          <a href={address(view)} onClick={backToTop}>{VIEWS.find((item) => item.view === view)!.label}</a></li>)}</ul>
      </div>)}
    </div>
    <div className="wrap"><p className="footer-note">Not affiliated with scikit-learn. <a href={`${import.meta.env.BASE_URL}scikit-learn-license.txt`}>Licence of scikit-learn</a>. The list of changes is not complete, so test your own project after an upgrade.</p></div>
  </footer>
}
