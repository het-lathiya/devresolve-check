import { useEffect, useRef, useState } from 'react'
import { flushSync } from 'react-dom'
import { formatValue } from '../components/ActionView'
import type { Action } from '../api/types'
import { Hero, ignoreHeldEnter, Summary, useFreeFocus } from '../site/Page'
import type { Tone } from '../site/Page'
import { exportPayload, loadSample } from './report'
import type { CallFact, Decision, Decisions, Finding, MigrationReport } from './report'
import './lab.css'

const labels: Record<Finding['status'], string> = {
  compatible: 'Compatible', deprecated: 'Deprecated', migration_required: 'Needs migration',
  behavior_change: 'Changed', preserved: 'Preserved', unresolved: 'Unresolved',
  unsupported: 'Unsupported', insufficient_evidence: 'Insufficient evidence', added: 'Added',
  removed: 'Removed', ambiguous: 'Ambiguous',
}
const impacts: Record<Finding['impact'], string> = {
  none: 'No change', advisory: 'Advisory', migration: 'Migration', behavior: 'Behavior', review: 'Review',
}
const tones: Record<Finding['impact'], Tone> = {
  none: 'blue', advisory: 'peach', migration: 'peach', behavior: 'orange', review: 'amber',
}
const decisionLabels: Record<Decision, string> = { approved: 'Approved', rejected: 'Rejected', uncertain: 'Not sure' }
const priority: Record<Finding['impact'], number> = { behavior: 0, migration: 1, review: 2, advisory: 3, none: 4 }
const emptyFilters = { status: '', impact: '', module: '', file: '', uncertain: false }
type Load = { kind: 'loading' } | { kind: 'failed' } | { kind: 'ready'; report: MigrationReport }

const location = (finding: Finding) => (finding.before ?? finding.after)!
const moduleName = (finding: Finding) => location(finding).module?.replace('sklearn.', '') ?? 'unresolved'
const fileName = (call: CallFact) => call.path.slice(call.path.lastIndexOf('/') + 1)

/** The pressed button is gone or disabled after this change, so another place takes the focus. */
function changeAndFocus(change: () => void, place: string) {
  flushSync(change)
  document.querySelector<HTMLElement>(place)?.focus({ preventScroll: true })
}

function Status({ finding }: { finding: Finding }) {
  return <span className={`tone-${tones[finding.impact]} tone-ink`}>{labels[finding.status]}</span>
}

/** The call as the scan saw it: "…" for arguments that are not compared, "?" for a value that the code does not show. */
function callText(call: CallFact) {
  const args = Object.entries(call.arguments).map(([key, value]) =>
    `${key}=${value === null ? 'None' : formatValue(value)}`)
  const unknown = call.unknown_arguments.map((key) => `${key}=?`)
  if (call.dynamic_kwargs) unknown.push('**?')
  if (call.starred_args) unknown.push('*?')
  const others = call.positional_count || call.unsupported_keywords ? ['…'] : []
  const name = call.symbol?.slice(call.symbol.lastIndexOf('.') + 1) ?? 'Unresolved API'
  return `${name}(${[...others, ...args, ...unknown].join(', ')})`
}

function CallCard({ call, title, version }: { call: CallFact | null; title: string; version?: string }) {
  return <div className="lab-call">
    <p className={version ?? 'field-label'}>{title}</p>
    {call ? <>
      <code>{callText(call)}</code>
      <p className="fine">{call.symbol ?? 'Unresolved API'} at <code>{call.path}:{call.line}:{call.column}</code>,
        scope <code>{call.scope}</code>, context <code>{call.context.replace('assignment:', '')}</code></p>
    </> : <code>No confirmed match</code>}
  </div>
}

function recommendation(action: Action) {
  if (action.kind === 'rename_arg') {
    const keep = action.linkage ? ` and keep linkage=${formatValue(action.linkage)}` : ''
    return `Use ${action.new}=${formatValue(action.value)}${keep}.`
  }
  const use = action.kind === 'replace_function' ? action.new
    : `${action.symbol}(${Object.entries(action.arguments).map(([key, value]) => `${key}=${formatValue(value)}`).join(', ')})`
  return `Use ${use}${action.drop.length ? ` and remove ${action.drop.join(', ')}` : ''}.`
}

function FindingDetail({ finding, decision, onDecision, headingRef }: {
  finding: Finding; decision: Decision | undefined; onDecision: (decision?: Decision) => void
  headingRef: React.RefObject<HTMLHeadingElement | null>
}) {
  const original = finding.expected_behavior?.match(/\b(?:2\.828427|8)\b/)?.[0]
  const proposed = finding.observed_change?.match(/\b(?:2\.828427|8)\b/)?.[0]
  const reference = finding.status === 'behavior_change' && original && proposed && original !== proposed
  const measure = (text: string | null) => text?.includes('RMSE') ? 'RMSE' : 'MSE'
  return <article className="lab-detail" aria-labelledby="lab-detail-heading">
    <p className="lab-status"><Status finding={finding} />
      {' '}<span className="fine">{finding.certainty === 'verified' ? 'Evidence verified' : 'Needs clarification'}</span></p>
    <h2 id="lab-detail-heading" tabIndex={-1} ref={headingRef}>{finding.title}</h2>
    <p className="fine"><code>{location(finding).path}:{location(finding).line}</code></p>
    <section className="lab-calls" aria-label="Call comparison">
      <CallCard title="Original, 1.3.2" version="old-version" call={finding.before} />
      <CallCard title="Proposed, 1.8.0" version="new-version" call={finding.after} />
    </section>
    {finding.candidate_after.length > 0 && <section aria-labelledby="lab-candidates-heading">
      <h3 id="lab-candidates-heading">{finding.candidate_count} possible matches</h3>
      <div className="lab-calls">
        {finding.candidate_after.map((call) => <CallCard key={call.id} title="Candidate" call={call} />)}</div>
    </section>}
    {(finding.expected_behavior || finding.observed_change) && <div className="lab-behavior">
      <section aria-labelledby="lab-expected-heading"><h3 id="lab-expected-heading">What it should compute</h3>
        {reference && <p className="lab-measure old-version">
          <strong>{original}</strong> {measure(finding.expected_behavior)}</p>}
        <p>{finding.expected_behavior}</p></section>
      <section aria-labelledby="lab-observed-heading"><h3 id="lab-observed-heading">What it computes now</h3>
        {reference && <p className="lab-measure new-version">
          <strong>{proposed}</strong> {measure(finding.observed_change)}</p>}
        <p>{finding.observed_change}</p></section>
    </div>}
    {finding.action ? <section className="lab-box tone-blue" aria-labelledby="lab-recommendation-heading">
      <h3 id="lab-recommendation-heading">Recommended</h3>
      <p>{recommendation(finding.action)}</p>
      <p>{finding.verification}</p>
    </section> : <section className="lab-box tone-amber" aria-labelledby="lab-recommendation-heading">
      <h3 id="lab-recommendation-heading">Clarification required</h3>
      <p>The value or the match is not visible in the code, so there is no recommendation. Please look at it
        yourself.</p>
      <p>The command-line tool has an optional review for this. It is not part of this website.</p>
    </section>}
    {finding.sources.length > 0 && <section aria-labelledby="lab-evidence-heading">
      <h3 id="lab-evidence-heading">Documentation of {finding.target}</h3>
      <ul className="lab-claims">{finding.claims.map((claim, i) => <li key={i}>{claim.text}</li>)}</ul>
      <ul className="lab-evidence-list">{finding.sources.map((source) => <li key={source.id}>
        <a href={source.url} target="_blank" rel="noopener noreferrer">
          {source.id.replace(`sklearn-${source.version}-`, '')}</a>
      </li>)}</ul>
      <p className="fine">A link opens scikit-learn.org in a new tab.</p>
    </section>}
    <section aria-labelledby="lab-review-heading">
      <h3 id="lab-review-heading" tabIndex={-1}>Your decision</h3>
      <p className="lab-decision" role="status">{decision ? decisionLabels[decision] : 'Pending'}</p>
      <div className="lab-buttons">
        <button type="button" className="button" disabled={finding.certainty !== 'verified'}
          aria-pressed={decision === 'approved'} onClick={() => onDecision('approved')}>Approve</button>
        <button type="button" className="button" aria-pressed={decision === 'rejected'}
          onClick={() => onDecision('rejected')}>Reject</button>
        <button type="button" className="button" aria-pressed={decision === 'uncertain'}
          onClick={() => onDecision('uncertain')}>Not sure</button>
        {decision && <button type="button" className="text-button"
          onClick={() => changeAndFocus(onDecision, '#lab-review-heading')}>Clear decision</button>}
      </div>
      <p className="fine">Decisions stay in this browser session. No file is changed.</p>
    </section>
    <p className="fine">Why these calls were compared: {finding.rationale}</p>
  </article>
}

/** One filter. "" stands for everything. */
function Choice({ id, label, all, value, options, onChange }: {
  id: string; label: string; all: string; value: string; options: [string, string][]
  onChange: (value: string) => void
}) {
  return <div className="field"><label htmlFor={id}>{label}</label>
    <select id={id} className="input" value={value} onChange={(event) => onChange(event.target.value)}>
      <option value="">{all}</option>{options.map(([option, name]) => <option key={option} value={option}>{name}</option>)}
    </select></div>
}

function download(report: MigrationReport, decisions: Decisions) {
  const blob = new Blob([JSON.stringify(exportPayload(report, decisions), null, 2) + '\n'], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = 'devresolve-migration-review.json'
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function MigrationLab({ hidden = false, load = loadSample }: {
  hidden?: boolean; load?: (signal: AbortSignal) => Promise<MigrationReport>
}) {
  const [state, setState] = useState<Load>({ kind: 'loading' })
  const [retry, setRetry] = useState(0)
  const [filters, setFilters] = useState(emptyFilters)
  const [selection, setSelection] = useState('')
  const [decisions, setDecisions] = useState<Decisions>({})
  const [message, setMessage] = useState<'' | 'exported' | 'cleared'>('')
  const detailHeading = useRef<HTMLHeadingElement>(null)
  const heading = useRef<HTMLHeadingElement>(null)
  const retryButton = useRef<HTMLButtonElement>(null)
  const free = useFreeFocus()
  useEffect(() => {
    const controller = new AbortController()
    let current = true
    const timer = window.setTimeout(() => {
      controller.abort()
      if (current) setState({ kind: 'failed' })
    }, 10000)
    void load(controller.signal).then((report) => {
      if (!current || controller.signal.aborted) return
      setState({ kind: 'ready', report })
      setSelection(report.findings.find((row) => row.status === 'behavior_change' && moduleName(row) === 'metrics')?.id ?? '')
    }).catch(() => { if (current) setState({ kind: 'failed' }) }).finally(() => window.clearTimeout(timer))
    return () => { current = false; controller.abort(); window.clearTimeout(timer) }
  }, [load, retry])

  // "Retry sample" goes away when it is pressed. Then the heading gets the focus, or the new button after another failure.
  useEffect(() => {
    if (hidden) free.current = false
    if (state.kind === 'loading' || !free.current) return
    const place = state.kind === 'failed' ? retryButton : heading
    place.current?.focus({ preventScroll: true })
  }, [hidden, state.kind, free])

  function retryLoad() {
    free.current = true
    setState({ kind: 'loading' })
    setRetry((value) => value + 1)
  }

  const report = state.kind === 'ready' ? state.report : null
  const decided = report?.findings.filter((finding) => decisions[finding.id]).length ?? 0
  const findings = report?.findings ?? []
  const reviewed = `${decided} of ${findings.length} reviewed`
  const visible = findings.filter((finding) => (!filters.status || finding.status === filters.status)
    && (!filters.impact || finding.impact === filters.impact)
    && (!filters.module || moduleName(finding) === filters.module)
    && (!filters.file || location(finding).path === filters.file)
    && (!filters.uncertain || finding.certainty === 'uncertain'))
    .sort((a, b) => priority[a.impact] - priority[b.impact] || location(a).path.localeCompare(location(b).path) || location(a).line - location(b).line)
  const selected = visible.find((finding) => finding.id === selection) ?? visible[0]
  const distinct = <T extends string>(values: T[], name: (value: T) => string = (value) => value) =>
    Array.from(new Set(values)).sort().map((value): [string, string] => [value, name(value)])
  const filter = (change: Partial<typeof emptyFilters>) => setFilters({ ...filters, ...change })
  const count = (status: Finding['status']) => report && (report.summary.counts[status] ?? 0)

  // Two hidden digits hold the place of the count, so that the title of the card breaks as it will with the report.
  return <main className="page-lab" hidden={hidden} aria-labelledby="lab-heading">
    <Hero id="lab-heading" headingRef={heading} title="Migration Lab" text={<>A saved report about a small example
      project. Go through each scikit-learn call and record your decision. Nothing here needs the server.</>}
      side={<Summary title={<>{report ? findings.length : <span>00</span>} calls in the sample project</>} items={[
        { count: count('behavior_change'), label: 'changed', tone: 'orange' },
        { count: count('migration_required'), label: 'needs migration', tone: 'peach' },
        { count: report && report.summary.unresolved, label: 'need your judgment', tone: 'amber' },
        { count: count('preserved'), label: 'preserved', tone: 'blue' },
      ]} />} />
    {state.kind === 'loading' && <div className="wrap page-wait" role="status">Loading the validated sample report…</div>}
    {state.kind === 'failed' && <div className="wrap"><section className="page-problem" role="alert">
      <h2>Sample report unavailable</h2>
      <p>The sample could not be loaded or failed validation. Retry to load the verified report.</p>
      <button type="button" className="button" ref={retryButton} onClick={retryLoad}
        onKeyDown={ignoreHeldEnter}>Retry sample</button>
    </section></div>}
    {report && <div className="wrap lab-body">
      <div className="lab-filters">
        <Choice id="lab-status" label="Finding status" all="All statuses" value={filters.status}
          onChange={(status) => filter({ status })} options={distinct(findings.map((f) => f.status), (value) => labels[value])} />
        <Choice id="lab-impact" label="Impact" all="All impacts" value={filters.impact}
          onChange={(impact) => filter({ impact })} options={distinct(findings.map((f) => f.impact), (value) => impacts[value])} />
        <Choice id="lab-module" label="Module" all="All modules" value={filters.module}
          onChange={(module) => filter({ module })} options={distinct(findings.map(moduleName))} />
        <Choice id="lab-file" label="File" all="All files" value={filters.file} onChange={(file) => filter({ file })}
          options={distinct(findings.map((f) => location(f).path))} />
        <label className="lab-check"><input type="checkbox" checked={filters.uncertain}
          onChange={(event) => filter({ uncertain: event.target.checked })} /> Unresolved only</label>
        <button type="button" className="text-button" onClick={() => setFilters(emptyFilters)}>Reset filters</button>
      </div>
      <div className="lab-card">
        <section className="lab-list" aria-label="Findings">
          <div className="lab-counts">
            <span role="status">{reviewed}</span>
            <span className="fine" role="status">{visible.length} of {findings.length} findings</span>
          </div>
          {visible.map((finding) => <button type="button" key={finding.id} className="lab-row"
            aria-pressed={finding.id === selected?.id} onKeyDown={ignoreHeldEnter}
            onClick={() => { setSelection(finding.id); requestAnimationFrame(() => detailHeading.current?.focus()) }}>
            <span className="lab-row-text"><strong>{finding.title}</strong>
              {' '}<code>{fileName(location(finding))}:{location(finding).line}</code></span>
            <span className="lab-row-state"><Status finding={finding} />
              {decisions[finding.id] && <strong> {decisionLabels[decisions[finding.id]]}</strong>}</span>
          </button>)}
          {!visible.length && <div className="lab-none"><p>No findings match these filters.</p>
            <button type="button" className="button"
              onClick={() => changeAndFocus(() => setFilters(emptyFilters), '.lab-row')}>Show all findings</button></div>}
        </section>
        {selected ? <FindingDetail finding={selected} decision={decisions[selected.id]} headingRef={detailHeading}
          onDecision={(decision) => { setMessage(''); setDecisions((previous) => {
            const next = { ...previous }
            if (decision) next[selected.id] = decision
            else delete next[selected.id]
            return next
          }) }} /> : <section className="lab-detail">
          <h2>No finding selected</h2><p>Reset the filters to inspect another finding.</p></section>}
      </div>
      <div className="lab-buttons lab-actions">
        <button type="button" className="button" onClick={() => {
          download(report, decisions)
          setMessage('exported')
        }}>Export review JSON</button>
        <div className="lab-clear">
          <button type="button" className="text-button" disabled={!decided} onClick={() => changeAndFocus(() => {
            setDecisions({})
            setMessage('cleared')
          }, '#lab-message')}>Clear sample review decisions</button>
          <div className="fine"><span id="lab-message" role="status" tabIndex={-1}>
            {message === 'exported' && 'Review JSON downloaded.'}
            {message === 'cleared' && `Decisions cleared. ${reviewed}`}</span></div>
        </div>
      </div>
      <div className="lab-about">
        <section aria-labelledby="lab-about-heading">
          <h2 id="lab-about-heading">About this report</h2>
          <dl>
            <div><dt>Findings</dt><dd data-testid="lab-finding-count">{findings.length}</dd></div>
            <div><dt>Origin</dt><dd>Authored sample · Precomputed report</dd></div>
            <div><dt>Files</dt><dd>{report.before.coverage.files_inspected} original files ·
              {' '}{report.after.coverage.files_inspected} proposed files · {report.summary.skipped_files} skipped ·
              {' '}{report.summary.failed_files} failed</dd></div>
            <div><dt>Scan</dt><dd>{report.before.status === 'complete' && report.after.status === 'complete'
              ? 'Scans complete' : 'Incomplete scan'}</dd></div>
            <div><dt>Evidence</dt><dd>{report.summary.verified} evidence-verified findings ·
              {' '}{report.summary.unresolved} require clarification</dd></div>
          </dl>
          <p>It covers the same three cases as the debugger, not the whole <a href="#changes">list of changes</a>. The
            command-line tool can make such a report for other projects, for these three cases. It is not part of this
            website.</p>
          <p>In a call, “…” stands for arguments that are not compared, and “?” for a value that is not visible in the
            code.</p>
        </section>
        <section aria-labelledby="lab-limits-heading">
          <h2 id="lab-limits-heading">Analysis limitations</h2>
          <ul>{report.limitations.map((item) => <li key={item}>{item}</li>)}</ul>
        </section>
      </div>
    </div>}
  </main>
}
