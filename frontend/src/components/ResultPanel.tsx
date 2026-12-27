import type { ReactNode, RefObject } from 'react'
import type { ApiFailure, TimedInvestigation } from '../api/client'
import type { Mode } from '../api/types'
import { ActionView } from './ActionView'
import { Claims, Evidence, trustedDocumentation } from './Evidence'
import { CopyButton } from './CopyButton'

export type RunState =
  | { kind: 'empty' }
  | { kind: 'waiting' }
  | { kind: 'pending'; slow: boolean }
  // A quiet outcome arrived after the visitor moved on, so it must not take the focus.
  | { kind: 'result'; investigation: TimedInvestigation; quiet: boolean }
  | { kind: 'failure'; error: ApiFailure; quiet: boolean }
  | { kind: 'cancelled' }

const MODE_LABELS: Record<Mode, { name: string; detail: string }> = {
  local: { name: 'Local', detail: 'Answered by fixed rules, no language model.' },
  hosted: { name: 'Hosted', detail: 'A language model helped with this answer.' },
  fallback: { name: 'Fallback', detail: 'Fallback: No usable answer from the language model, so fixed rules answered.' },
}

function Diagnostics({ investigation }: { investigation: TimedInvestigation }) {
  const { result, durationMs } = investigation
  return <details className="details diagnostics">
    <summary>Investigation diagnostics</summary>
    <div className="details-body">
      <dl>
        <div><dt>Request ID</dt><dd><code>{result.request_id}</code>
          {' '}<CopyButton key={result.request_id} text={result.request_id} label="Copy ID" /></dd></div>
        <div><dt>Target version</dt><dd>{result.target ?? 'Unspecified'}</dd></div>
        <div><dt>Execution mode</dt><dd>{MODE_LABELS[result.mode].name}</dd></div>
        <div><dt>Additional tool calls</dt><dd>{result.tool_calls}</dd></div>
        <div><dt>Browser-observed duration</dt><dd>{durationMs} ms</dd></div>
      </dl>
      <h3>Returned evidence IDs</h3>
      {result.sources.length ? <ul>{result.sources.map((source) => <li key={source.id}>
        <code>{source.id}</code> <code className="muted">{trustedDocumentation(source)?.hash}</code></li>)}</ul>
        : <p className="muted">No evidence returned.</p>}
    </div>
  </details>
}

function failureContent(error: ApiFailure): { title: string; detail: string } {
  if (error.kind === 'configuration') return { title: 'Backend configuration needed', detail: 'Set VITE_API_BASE_URL to a valid HTTP or HTTPS backend origin and restart the frontend.' }
  if (error.kind === 'offline') return { title: 'You appear to be offline', detail: 'Reconnect to the network, then retry your investigation.' }
  if (error.kind === 'unreachable') return { title: 'The server is not responding', detail: 'Your report was not sent and is still here. Try again later.' }
  if (error.kind === 'network') return { title: 'Could not reach the backend', detail: 'The connection was lost. Your report is still here and is only sent again when you retry.' }
  if (error.kind === 'timeout') return { title: 'Request timed out', detail: 'The backend may be starting or taking longer than expected. Retry when you are ready.' }
  if (error.kind === 'invalid-response') return { title: 'Unexpected API response', detail: 'The response did not match what this page expects. Your report is still here. Try again later.' }
  if (error.kind === 'cancelled') return { title: 'Request cancelled', detail: 'Your report is still in the form.' }
  switch (error.status) {
    case 413: return { title: 'Request body too large', detail: 'Shorten the report and retry within the backend’s transport limit.' }
    case 422: return { title: 'Invalid investigation request', detail: 'Check the report and version fields, then submit again.' }
    case 429: return { title: 'Request limit reached', detail: 'The backend is limiting investigations. Wait until retry becomes available.' }
    case 503: return { title: 'Documentation service unavailable', detail: 'The backend is temporarily unready. Try again once documentation is available.' }
    case 500: return { title: 'Backend error', detail: 'The service could not complete the investigation. Your report is preserved.' }
    default: return { title: 'Investigation request failed', detail: 'The backend returned an unexpected HTTP status. Your report is still here. Try again later.' }
  }
}

const titles = {
  empty: 'Your answer appears here', waiting: 'Waiting for the server', pending: 'Working on your report',
  cancelled: 'Request cancelled',
}

function titleOf(run: RunState) {
  if (run.kind === 'failure') return failureContent(run.error).title
  if (run.kind !== 'result') return titles[run.kind]
  const { result } = run.investigation
  if (result.status === 'answer') return `Use this call on ${result.target}`
  return result.status === 'ask' ? 'One question first' : 'No answer for this one'
}

const elsewhere = <>The <a href="#changes">list of changes</a> and the <a href="#lab">Migration Lab</a> work without it.</>

/** What the panel says while there is no answer. The last three are announced, the first one is not. */
function message(run: RunState): ReactNode {
  if (run.kind === 'waiting') return <>Your report will be sent once, when the server is ready. {elsewhere}</>
  if (run.kind === 'pending') {
    return run.slow ? 'Still waiting for the answer. The server may be starting or processing your request.'
      : 'The server is looking for an answer for your version.'
  }
  return run.kind === 'cancelled' ? 'Your report and versions are still in the form.' : null
}

type Props = {
  run: RunState
  headingRef: RefObject<HTMLHeadingElement | null>
  retrySeconds: number
  onRetry: () => void
  onRevise: (target?: boolean) => void
}

function Outcome({ investigation, onRevise }: { investigation: TimedInvestigation; onRevise: Props['onRevise'] }) {
  const { result } = investigation
  return <>
    {result.status === 'answer' && <>
      <ActionView action={result.action} />
      <Claims result={result} />
      <Evidence sources={result.sources} target={result.target} />
      <section aria-labelledby="verify-heading">
        <h3 id="verify-heading">Test it yourself</h3><p>{result.check}</p></section>
    </>}
    {result.status === 'ask' && <>
      <p className="answer-text">{result.question}</p>
      <p className="muted">{result.target === null ? 'Pick the new version in the form and send it again.'
        : 'Update the relevant detail and submit the same report again.'}</p>
      <button type="button" className="button" onClick={() => onRevise(result.target === null)}>
        {result.target === null ? 'Choose the new version' : 'Revise report'}</button>
    </>}
    {result.status === 'abstain' && <>
      <p className="answer-text">{result.reason}</p>
      <p className="muted">It is better to say so than to guess. DevResolve covers RMSE, OneHotEncoder and
        AgglomerativeClustering migrations with reviewed documentation. Try the <a href="#changes">list of
        changes</a> for other scikit-learn calls.</p>
      <button type="button" className="button" onClick={() => onRevise()}>Revise report</button>
    </>}
    <p className="fine answer-mode">{MODE_LABELS[result.mode].detail}</p>
    <Diagnostics investigation={investigation} />
  </>
}

export function ResultPanel({ run, headingRef, retrySeconds, onRetry, onRevise }: Props) {
  const retry = <button type="button" className="button" onClick={onRetry} disabled={retrySeconds > 0}>
    {retrySeconds > 0 ? `Retry in ${retrySeconds}s` : 'Retry investigation'}</button>
  return <section className="result-panel" aria-labelledby="result-heading">
    <h2 id="result-heading" ref={headingRef} tabIndex={-1}>{titleOf(run)}</h2>
    {run.kind === 'empty' && <p className="muted">Press Investigate to see the call to use, where the documentation says
      so, and a small test you can run.</p>}
    <p className="muted" role="status">{message(run)}</p>
    {run.kind === 'result' && <Outcome investigation={run.investigation} onRevise={onRevise} />}
    {/* Only the text is an alert. The countdown of the button would be read out every second. */}
    {run.kind === 'failure' && <div className="error-result">
      <p role="alert">{failureContent(run.error).detail}</p>
      {run.error.status && <p className="error-code">HTTP {run.error.status}</p>}
      {run.error.requestId && <p className="fine">Request ID <code>{run.error.requestId}</code></p>}
      {retry}
    </div>}
    {run.kind === 'cancelled' && <div className="error-result">{retry}</div>}
  </section>
}
