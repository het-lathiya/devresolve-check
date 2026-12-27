import type { ReactNode } from 'react'
import { Background } from '../shell/Background'
import { address } from '../views'
import type { View } from '../views'
import { parts, readPart } from './data'
import type { Headline } from './data'
import './home.css'
import { CheckWindow } from './home/CheckWindow'
import { ModuleMap } from './home/ModuleMap'
import { RunChart } from './home/RunChart'
import { AnswerLabel, answers, useVisit, Waiting } from './Page'
import type { Tone, Visit } from './Page'
import { useStatic } from './useStatic'
import { capital, isEqual, numberWord, outcomeText } from './words'

const check = (value: unknown) => readPart(parts.home, value)
type Home = ReturnType<typeof check>
const statuses = ['preserved', 'changed', 'documented', 'undecided'] as const

export function HomeView({ visit }: { visit: Visit }) {
  const { state, retry } = useStatic('site.json', check)
  const { heading, again } = useVisit('home', visit, state.kind, retry)
  const data = state.kind === 'ready' ? state.data : null
  return <main className="page-home">
    <div className="hero home-hero">
      <Background moving />
      <div className="wrap hero-inner home-top">
        <div>
          <h1 id="view-heading" tabIndex={-1} ref={heading}><span>Your upgrade ran fine.</span> <span>Your results changed.</span></h1>
          <p className="hero-text">DevResolve finds the scikit-learn calls that still run after an upgrade but give a different answer. It covers the move from 1.3.2 to 1.8.0.</p>
          <p className="home-links">
            <a className="button button-large button-blue" href={address('check')}>See a sample check</a>
            <a className="button button-large home-browse" href={address('changes')}><span>{`Browse ${data ? `${data.changes.entries} ` : ''}changes`}</span></a>
          </p>
        </div>
        <CheckWindow check={data && data.start_check} failed={state.kind === 'failed'} />
      </div>
    </div>
    <Waiting state={state} again={again} />
    {data && <Evidence data={data} />}
  </main>
}

function Evidence({ data }: { data: Home }) {
  const { headline, comparisons, changes, start_check: sample } = data
  const figures = [[changes.entries, 'changes listed'], [changes.tested, 'tested by running both versions'],
    [changes.runs, 'saved runs behind them'], [sample.lines_executed, 'lines of your code executed']] as const
  return <>
    <section className="figures" aria-label="What stands behind it"><div className="wrap">{figures.map(([count, label]) =>
      <p className="figure" key={label}><strong>{count}</strong> {label}</p>)}</div></section>
    <RunChart headline={headline} comparisons={comparisons} />
    <PublicProjects data={data.public_code} />
    <ModuleMap modules={changes.modules} />
    <Steps headline={headline} runs={changes.seeds} />
    <Tools data={data} />
    <WrongFixes data={data.wrong_fixes} />
    <section className="wrap last-band"><div className="last-call">
      <div><h2>Have a call that broke or changed?</h2>
        <p>Describe it in the debugger. It covers mean_squared_error, OneHotEncoder and AgglomerativeClustering. The free server can take a few minutes to wake up.</p></div>
      <a className="button button-large button-dark" href={address('debugger')}>Open debugger</a>
    </div></section>
  </>
}

/** One count from the study of public projects. It says that a result can change, because nothing was run. */
function PublicProjects({ data: { id, rows } }: { data: Home['public_code'] }) {
  const { of_drawn: { numerator, denominator }, projects_in_other_code: other } = rows.find((row) => row.count === 'silent')!
  return <section className="wrap public-projects" aria-label="Public projects"><div>
    <p><strong>{numerator} of {denominator} public projects that we looked at have a call that meets the condition of a tested silent change.</strong></p>
    <p>In {numerator - other} of the {numerator} the call is only in tests, examples or documentation. The projects have a scikit-learn topic and are
      not typical code. We did not run them, so we do not know whether a result changes.</p>
    <a href={address('results', id)}>See how we counted</a>
  </div></section>
}

function Steps({ headline, runs }: { headline: Headline; runs: Home['changes']['seeds'] }) {
  const { signature, prior, target } = headline
  const random = runs.filter((item) => item.seeds)
  const sum = (items: typeof runs) => items.reduce((total, item) => total + item.runs, 0)
  const often = sum(random) * 2 > sum(runs) ? 'often' : 'sometimes'
  const some = [prior, target].map((side) => side.values.slice(0, 10))
  const low = Math.min(...some.flat())
  const width = Math.max(...some.flat()) - low || 1
  return <section className="dark home-dark"><div className="wrap section">
    <h2 className="h2">Evidence first. When there is none, it says undecided.</h2>
    <ol className="steps">
      <li><div className="step-picture"><code>{headline.symbol.split('.').pop()}</code>
        <code className="tone-blue">− {signature.parameter}={signature.prior.default}</code>
        <code className="tone-orange">+ {signature.parameter}={signature.target.default}</code></div>
        <h3>1. List the differences</h3><p>Both installed versions are compared: names, parameters, defaults and documentation.</p></li>
      <li><div className="step-picture">{[prior, target].map((side, index) => <div key={side.version} className={index ? 'tone-orange' : 'tone-blue'}>
        <code>{side.version}</code>
        <svg viewBox="0 0 280 16" aria-hidden="true"><line x2="280" y1="8" y2="8" />{some[index].map((value, start) =>
          <circle key={start} cx={18 + (value - low) / width * 252} cy="8" r="5" />)}</svg></div>)}</div>
        <h3>2. Run both versions</h3><p>Prepared tasks run on each version{random.length ? `, ${often} with ${random.map((item) => item.seeds).join(' or ')} random seeds` : ''}. Only then is a change called verified.</p></li>
      <li><div className="step-picture">{statuses.map((status) =>
        <p key={status} className={`tone-${answers[status].tone}`}>{answers[status].label}</p>)}</div>
        <h3>3. Read your edit</h3><p>Your code is read as text and never run. Each answer names the saved runs behind it or says that there are none.</p></li>
    </ol>
  </div></section>
}

function Tool({ title, text, view, link, children }: { title: string; text: string; view: View; link: string; children: ReactNode }) {
  return <div className="tool"><h3>{title}</h3><p>{text}</p><a href={address(view)}>{link}</a><div className="peek">{children}</div></div>
}
const PeekRow = ({ text, code, answer }: { text?: string; code?: string; answer: ReactNode }) =>
  <p className="peek-row"><span>{text} {code && <code>{code}</code>}</span>{answer}</p>
const Word = ({ tone, children }: { tone: Tone; children: string }) => <span className={`tone-${tone} tone-ink`}>{children}</span>

function Tools({ data: { examples, start_check: sample, changes, lab_samples: findings } }: { data: Home }) {
  const samples = (['changed', 'preserved', 'documented', 'undecided'] as const).flatMap((status) =>
    examples.find((item) => item.status === status) ?? [])
  const newCode = (line: number) => sample.after.split('\n')[line - 1].replace(/^\w+ = /, '')
  const kept = sample.calls.find((call) => call.status === 'preserved' && call.old_code !== newCode(call.line))
  return <section className="wrap section">
    <h2 className="h2">Four ways in</h2>
    <div className="tools">
      <Tool title="Sample checks" view="check" link="See the samples"
        text={`${capital(numberWord(examples.length))} small edits, and the answer each one gets.`}>
        {samples.map((item) => <PeekRow key={item.id} text={item.title} answer={<AnswerLabel status={item.status} />} />)}</Tool>
      <Tool title="Debugger" view="debugger" link="Open the debugger" text="Describe one call and get the replacement.">
        {kept && <><p className="peek-old"><code>− {kept.old_code}</code></p><p className="peek-new"><code>+ {newCode(kept.line)}</code></p></>}
        <p className="peek-row muted">With links to the documentation of that exact version.</p></Tool>
      <Tool title="Changes" view="changes" link="Search the list" text="Search the list by class, function or argument.">
        {changes.samples.map((item) => <PeekRow key={item.id} code={`${item.symbol.replace('sklearn.', '')} ${item.parameter ?? ''}`}
          answer={<Word tone={item.verdict === 'not_tested' ? 'grey' : isEqual(item.verdict) ? 'blue' : 'orange'}>{outcomeText(item.verdict)}</Word>} />)}</Tool>
      <Tool title="Migration Lab" view="lab" link="Open the Lab" text="Review a sample project call by call and record your decisions.">
        {findings.map((item) => <PeekRow key={`${item.file}:${item.line}`} text={item.title} code={`${item.file}:${item.line}`}
          answer={item.status === 'behavior_change' ? <Word tone="orange">Changed</Word>
            : <Word tone="amber">{capital(item.status.replaceAll('_', ' '))}</Word>} />)}</Tool>
    </div>
  </section>
}

function WrongFixes({ data: { rows, decided, cases } }: { data: Home['wrong_fixes'] }) {
  const open = decided.denominator - decided.numerator
  const total = rows[0].accepted.denominator
  return <section className="wrong-fixes"><div className="wrap section">
    <div>
      <h2 className="h2">Wrong fixes it let through</h2>
      <p>{rows.every(({ accepted }) => accepted.denominator === total) ? `Out of ${total} edits` : 'Out of the edits'} that change the result. Lower is better.</p>
      <p>{open ? `The price of caution: it decided ${decided.numerator} of ${decided.denominator} cases and left ${open} open.` : `It decided all ${decided.denominator} cases that can be decided.`}</p>
      <p className="home-note">These are {cases} development cases written inside the project. There is no independent score yet.</p>
    </div>
    <div>
      {rows.map(({ system, label, accepted: { numerator, denominator } }) => <div key={system}
        className={`wrong-fix${system === 'always-accept' ? '' : numerator ? ' tone-orange' : ' tone-blue'}`}>
        <p><span>{label}</span> <strong>{numerator} of {denominator}</strong></p>
        <div aria-hidden="true"><i style={{ width: `${numerator / denominator * 100}%` }} /></div>
      </div>)}
      <a href={address('results')}>See every result, including the losses</a>
    </div>
  </div></section>
}
