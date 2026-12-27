import { address } from '../views'
import { parts, readPart } from './data'
import type { Trace } from './data'
import './how.css'
import { Page } from './Page'
import type { Visit } from './Page'
import { useStatic } from './useStatic'
import { capital, inputText, isEqual, methods, plural, systemTypes, valueText, verdictText } from './words'

type Input = Record<string, unknown>
const check = (value: unknown) => readPart(parts.how, value)
const flat = ({ parameters, ...rest }: Input): Input => ({ ...rest, ...(parameters as Input | undefined) })

/** Names what sets one try apart: a later one from the first, and the first from the second. */
function tryTitle(tries: Input[], index: number) {
  const own = flat(tries[index]), other = flat(tries[index ? 0 : 1] ?? tries[0])
  const changed = Object.keys(own).filter((name) => valueText(own[name]) !== valueText(other[name]))
  if (!changed.length || changed.length > 3) return 'Try an input'
  return `Try ${changed.map((name) => `${name} = ${valueText(own[name])}`).join(', ')}`
}

/** The saved note of a try ends with a sentence about the two results. That sentence gets its own coloured line. */
function noteParts(note: string, verdict: string | null) {
  if (!verdict) return { text: note, found: '' }
  const cut = note.lastIndexOf('. ') + 1
  if (!cut) return { text: note, found: capital(verdictText(verdict)) }
  return { text: note.slice(0, cut), found: note.slice(cut + 1).replace(/\.$/, '') }
}

function Step({ step, tries }: { step: Trace['steps'][number]; tries: Input[] }) {
  const { text, found } = noteParts(step.note, step.verdict)
  const stop = step.action === 'stop'
  const title = step.action === 'look_up' ? 'Look it up' : stop ? 'Stop'
    : step.input ? tryTitle(tries, tries.indexOf(step.input)) : 'Try an input'
  return <li className={stop ? 'trace-end' : step.verdict && !isEqual(step.verdict) ? 'trace-differs' : undefined}>
    <strong>{title}</strong>
    <p>{text}{stop && ' The verifier is a separate program. It runs both calls on each input and compares them.'}</p>
    {found && <p className="trace-found">{found}</p>}
  </li>
}

export function TraceView({ trace }: { trace: Trace }) {
  const { steps, old_call: before, new_call: after } = trace
  const method = methods[trace.system]
  const tries = steps.flatMap((step) => step.input ? [step.input] : [])
  const same = before === after
  const name = /^\w+(?=\()/.exec(before)?.[0]
  const task = same ? `this ${name ? `${name} ` : ''}call gives` : 'these two calls give'
  return <>
    <div>
      <h2 className="h2" id="trace-heading">One real search, step by step</h2>
      <p>The task: find an input where {task} different results on the two versions. This is a saved
        run, not a live one.
        {trace.system_type === 'deterministic' && ' Fixed rules chose each step, not a language model.'}</p>
      <p>It used {trace.runs_used} of {plural(trace.budget, 'allowed run')}.</p>
    </div>
    <ol className="trace-steps">{steps.map((step) => <Step key={step.number} step={step} tries={tries} />)}</ol>
    <details className="details trace-details">
      <summary>Details of this run</summary>
      <dl className="details-body">
        <div><dt>Method</dt>
          <dd>{method && `${method.name}: `}<code>{trace.system}</code>. {systemTypes[trace.system_type]}.</dd></div>
        <div><dt>Old call, with 1.3.2</dt><dd><code>{before}</code></dd></div>
        <div><dt>New call, with 1.8.0</dt><dd><code>{after}</code></dd></div>
        {same && <div><dt>Difference</dt><dd>The call is the same on both sides. Only the version differs.</dd></div>}
        {steps.map((step) => step.input && <div key={step.number}>
          <dt>Input of step {step.number}</dt>
          <dd><code>{inputText(step.input)}</code>{step.verdict && <> gave: {verdictText(step.verdict)}</>}</dd>
        </div>)}
        <div><dt>Outcome</dt><dd>{trace.outcome}</dd></div>
        <div><dt>Command</dt><dd><code>{trace.command.join(' ')}</code></dd></div>
      </dl>
    </details>
  </>
}

export function HowView({ visit }: { visit: Visit }) {
  const { state, retry } = useStatic('site.json', check)
  return <Page name="how" visit={visit} state={state} retry={retry} title="How it works"
    intro="Three steps, and none of them runs your code.">
    {({ trace }) => <>
      <ol className="wrap how-steps">
        <li><h2>1. List the differences</h2><p>The list (called the catalog) comes from comparing both installed
          versions and their documentation, and from test runs. Each change names its
          evidence. <a href={address('changes')}>See the changes</a></p></li>
        <li><h2>2. Run both versions</h2><p>Small prepared tasks run with each version, and the results are compared.
          Only a change with such a saved run is called verified.</p></li>
        <li><h2>3. Compare your edit</h2><p>The command reads the code before and after, finds the calls and answers
          from the saved evidence. Without evidence it says undecided. No model
          decides, and this website uses none. <a href={address('check')}>See sample checks</a></p></li>
      </ol>
      <section className="dark" aria-labelledby="trace-heading">
        <div className="wrap section trace">{trace ? <TraceView trace={trace} /> : <div>
          <h2 className="h2" id="trace-heading">One real search, step by step</h2>
          <p>No search run has been saved for this page yet, so there is nothing to show here.</p>
        </div>}</div>
      </section>
      <section className="wrap section how-limits" aria-labelledby="limits-heading">
        <h2 className="h2" id="limits-heading">What this cannot tell you</h2>
        <p>The list, the rules and the test cases come from the same project. Nobody outside it has checked them. The list
          is not complete. The tasks are small and ran on one computer, so your data can behave differently. Test your
          own project after an upgrade.</p>
      </section>
    </>}
  </Page>
}
