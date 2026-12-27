import type { FormEvent, RefObject } from 'react'
import { Steady } from '../debugger/Steady'
import { examples, reportLength, REPORT_LIMIT } from '../examples'
import type { FormValues } from '../examples'

type Props = {
  values: FormValues
  versions: string[]
  versionsVerified: boolean
  reportRef: RefObject<HTMLTextAreaElement | null>
  targetRef: RefObject<HTMLSelectElement | null>
  validation: string
  busy: boolean
  waiting: boolean
  retrySeconds: number
  onChange: (field: 'report' | 'target' | 'prior', value: string) => void
  onSubmit: () => void
  onReset: () => void
  onCancel: () => void
}

const hints = {
  verified: 'Choose the installed version where the issue occurs.',
  old: 'Last loaded versions. Press “Check again” to refresh.',
  loading: 'Choose “I do not know” while the versions are still loading.',
}

function VersionOptions({ versions, selected }: { versions: string[]; selected: string }) {
  return <>
    {selected && !versions.includes(selected) && !versions.length && <option value={selected}>{selected}</option>}
    {selected && !versions.includes(selected) && versions.length > 0 && <option value={selected}>{selected} (unlisted)</option>}
    {versions.map((version) => <option key={version} value={version}>{version}</option>)}
  </>
}

export function InvestigationForm(props: Props) {
  const { values, versions, versionsVerified, reportRef, targetRef, busy, waiting, retrySeconds, onChange, onSubmit } = props
  const count = reportLength(values.report)
  const oversized = count > REPORT_LIMIT
  const error = props.validation || (oversized ? 'Shorten the report to 4,000 characters or fewer.' : '')
  const example = examples.find((item) => item.id === values.exampleId)
  const edited = example
    && (values.report !== example.report || values.target !== example.target || values.prior !== example.prior)
  const submit = (event: FormEvent<HTMLFormElement>) => { event.preventDefault(); onSubmit() }
  return <form onSubmit={submit} noValidate onKeyDown={(event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      event.preventDefault()
      onSubmit()
    }
  }}>
    <div className="field">
      <label htmlFor="report">What happened?</label>
      <textarea id="report" className="input mono" ref={reportRef} value={values.report}
        placeholder="Plain text or code, for example: mean_squared_error(y_true, y_pred, squared=False) now fails after an upgrade."
        spellCheck={false} autoCapitalize="off"
        aria-invalid={Boolean(error)} aria-describedby={`report-count${error ? ' report-error' : ''}`}
        onChange={(event) => onChange('report', event.target.value)} />
      <div className="report-line">
        <button className="text-button" type="button" onClick={props.onReset}>Clear</button>
        {example && <span>{edited ? 'Edited example' : example.title + ' example'}</span>}
        <span id="report-count" className={oversized ? 'over-limit' : undefined}>
          {count.toLocaleString('en-US')} / 4,000 characters</span>
      </div>
      {error && <p id="report-error" role="alert">{error}</p>}
    </div>
    <div className="version-fields">
      <div className="field">
        <label htmlFor="target">New version</label>
        <select id="target" className="input" ref={targetRef} value={values.target}
          onChange={(event) => onChange('target', event.target.value)}>
          <option value="">I do not know</option><VersionOptions versions={versions} selected={values.target} />
        </select>
      </div>
      <div className="field">
        <label htmlFor="prior">Old version</label>
        <select id="prior" className="input" value={values.prior}
          onChange={(event) => onChange('prior', event.target.value)}>
          <option value="">Not given</option><VersionOptions versions={versions} selected={values.prior} />
        </select>
      </div>
    </div>
    <div className="fine version-hint"><Steady texts={Object.values(hints)}>
      <span>{versionsVerified ? hints.verified : versions.length ? hints.old : hints.loading}</span>
    </Steady></div>
    <button type="submit" className="button button-blue button-large send-button" disabled={busy || retrySeconds > 0}>
      {busy ? waiting ? 'Waiting…' : 'Investigating…' : retrySeconds > 0 ? `Retry in ${retrySeconds}s` : 'Investigate'}
    </button>
    {/* Always one line high, so that the end of a request moves nothing. */}
    <div className="fine send-line">
      {busy ? <button type="button" className="text-button" onClick={props.onCancel}>Cancel</button>
        : retrySeconds === 0 && <span><kbd>Ctrl</kbd> / <kbd>⌘</kbd> + <kbd>Enter</kbd></span>}
    </div>
    <p className="fine">Your text is sent to the DevResolve server and not kept as history. Remove passwords and
      private data first.</p>
  </form>
}
