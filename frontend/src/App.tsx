import { useEffect, useState } from 'react'
import { defaultApi } from './api/client'
import type { ApiClient } from './api/client'
import { DebuggerView } from './debugger/DebuggerView'
import { MigrationLab } from './migration/MigrationLab'
import { Footer } from './shell/Footer'
import { Header } from './shell/Header'
import { ChangesView } from './site/ChangesView'
import { CheckView } from './site/CheckView'
import { HomeView } from './site/HomeView'
import { HowView } from './site/HowView'
import { ResultsView } from './site/ResultsView'
import { usePlace, VIEWS } from './views'

const siteViews = { home: HomeView, check: CheckView, changes: ChangesView, results: ResultsView, how: HowView }

export default function App({ client = defaultApi }: { client?: ApiClient }) {
  const { view, item, moves } = usePlace()
  // Opened once, the lab keeps its review while the visitor looks at other views.
  const [labOpened, setLabOpened] = useState(view === 'lab')
  if (view === 'lab' && !labOpened) setLabOpened(true)

  useEffect(() => { document.title = VIEWS.find((known) => known.view === view)!.title }, [view])
  useEffect(() => {
    if (!moves || (view !== 'debugger' && view !== 'lab')) return
    window.scrollTo(0, 0)
    // A link in the header keeps the focus. Any other link is gone or far below, so the heading takes it.
    if (!document.activeElement?.closest('.site-header')) document.getElementById(`${view}-heading`)?.focus({ preventScroll: true })
  }, [view, moves])

  const SiteView = view === 'debugger' || view === 'lab' ? null : siteViews[view]
  return <>
    <Header view={view} />
    <DebuggerView client={client} hidden={view !== 'debugger'} />
    {SiteView && <SiteView visit={{ item, moves }} />}
    {labOpened && <MigrationLab hidden={view !== 'lab'} />}
    <Footer />
  </>
}
