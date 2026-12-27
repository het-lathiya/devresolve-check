import { useEffect, useRef, useState } from 'react'
import { ApiFailure } from '../api/client'
import type { ApiClient } from '../api/client'
import { emptyForm, validateReport } from '../examples'
import type { Example, FormValues } from '../examples'
import { InvestigationForm } from '../components/InvestigationForm'
import { Examples } from '../components/Examples'
import { ResultPanel } from '../components/ResultPanel'
import type { RunState } from '../components/ResultPanel'
import { ServerStrip } from './ServerStrip'
import { Hero } from '../site/Page'
import { useBackend } from '../useBackend'
import './debugger.css'

/** Always mounted, so that a written report and a waiting request survive a look at another page. */
export function DebuggerView({ client, hidden }: { client: ApiClient; hidden: boolean }) {
  const [values, setValues] = useState<FormValues>(emptyForm)
  const [validation, setValidation] = useState('')
  const [run, setRun] = useState<RunState>({ kind: 'empty' })
  const [retryAt, setRetryAt] = useState(0)
  const [now, setNow] = useState(Date.now)
  const active = useRef<AbortController | null>(null)
  const reportRef = useRef<HTMLTextAreaElement>(null)
  const targetRef = useRef<HTMLSelectElement>(null)
  const headingRef = useRef<HTMLHeadingElement>(null)
  const { state: service, refresh, canSend, whenReady, markFailure, markSuccess } = useBackend(client)
  const busy = run.kind === 'waiting' || run.kind === 'pending'
  const retrySeconds = Math.max(0, Math.ceil((retryAt - now) / 1000))

  useEffect(() => () => { active.current?.abort(); active.current = null }, [])
  useEffect(() => {
    if (retryAt <= Date.now()) return
    const timer = window.setInterval(() => {
      const current = Date.now()
      setNow(current)
      if (current >= retryAt) window.clearInterval(timer)
    }, 250)
    return () => window.clearInterval(timer)
  }, [retryAt])
  useEffect(() => {
    if (((run.kind === 'result' || run.kind === 'failure') && !run.quiet) || run.kind === 'cancelled') headingRef.current?.focus()
  }, [run])

  function invalidate() {
    active.current?.abort()
    active.current = null
    setRun({ kind: 'empty' })
    setValidation('')
  }

  function edit(field: 'report' | 'target' | 'prior', value: string) {
    invalidate()
    setValues((previous) => ({ ...previous, [field]: value }))
  }

  function choose(example: Example) {
    invalidate()
    setValues({ report: example.report, target: example.target, prior: example.prior, exampleId: example.id })
    reportRef.current?.focus()
  }

  function reset() {
    invalidate()
    setValues(emptyForm)
    reportRef.current?.focus()
  }

  function cancel() {
    active.current?.abort()
    active.current = null
    setRun({ kind: 'cancelled' })
  }

  function revise(target = false) {
    if (target) targetRef.current?.focus()
    else reportRef.current?.focus()
  }

  // One user action sends at most one request. Every exit from this function
  // is final, and any later edit or cancellation makes the controller obsolete.
  async function investigate() {
    if (active.current || Date.now() < retryAt) return
    const invalid = validateReport(values.report)
    if (invalid) {
      setValidation(invalid)
      reportRef.current?.focus()
      return
    }
    setValidation('')
    const controller = new AbortController()
    active.current = controller
    const focused = document.activeElement
    let waited = false
    const quiet = () => waited && (Boolean(headingRef.current?.closest('[hidden]')) ||
      ![focused, document.body, null].includes(document.activeElement))
    if (!canSend()) {
      waited = true
      setRun({ kind: 'waiting' })
      const failure = await whenReady(controller.signal)
      if (active.current !== controller) return
      if (failure) {
        active.current = null
        setRun({ kind: 'failure', error: failure, quiet: quiet() })
        return
      }
    }
    setRun({ kind: 'pending', slow: false })
    const timer = window.setTimeout(() => {
      if (active.current === controller) setRun({ kind: 'pending', slow: true })
    }, 1200)
    try {
      const investigation = await client.investigate({
        report: values.report, target: values.target || null, ...(values.prior ? { prior: values.prior } : {}),
      }, controller.signal)
      if (active.current !== controller) return
      setRun({ kind: 'result', investigation, quiet: quiet() })
      markSuccess()
    } catch (error) {
      if (active.current !== controller) return
      const failure = error instanceof ApiFailure ? error : new ApiFailure('invalid-response')
      if (failure.status === 429) {
        const time = Date.now()
        setNow(time)
        setRetryAt(time + (failure.retryAfter ?? 1) * 1000)
      }
      markFailure(failure)
      setRun(failure.kind === 'cancelled' ? { kind: 'cancelled' } : { kind: 'failure', error: failure, quiet: quiet() })
    } finally {
      window.clearTimeout(timer)
      if (active.current === controller) active.current = null
    }
  }

  return <>
    <p className="sr-only" role="status">{run.kind === 'result' && run.quiet ? 'Your investigation has finished.' : ''}</p>
    <main className="page-debugger" hidden={hidden}>
      <Hero id="debugger-heading" title="Debugger" text={<span className="break">Describe a call that fails or gives
        another result. You get the call to use and the documentation of that exact version. It covers
        mean_squared_error, OneHotEncoder and AgglomerativeClustering.</span>} />
      <div className="wrap debug-body">
        <ServerStrip service={service} onRefresh={() => void refresh()} />
        <div className="debug-card">
          <div className="input-column">
            <Examples activeId={values.exampleId} onSelect={choose} />
            <InvestigationForm values={values} versions={service.versions} versionsVerified={service.versionsVerified}
              reportRef={reportRef} targetRef={targetRef} validation={validation} busy={busy}
              waiting={run.kind === 'waiting'} retrySeconds={retrySeconds}
              onChange={edit} onSubmit={() => void investigate()} onReset={reset} onCancel={cancel} />
          </div>
          <ResultPanel run={run} headingRef={headingRef} retrySeconds={retrySeconds}
            onRetry={() => void investigate()} onRevise={revise} />
        </div>
        <p className="fine debug-note">For other calls, search the <a href="#changes">list of changes</a>.
          The <a href="#lab">Migration Lab</a> is a saved sample that works without the server. The suggestions come
          from the documentation, so test the result in your own environment.</p>
      </div>
    </main>
  </>
}
