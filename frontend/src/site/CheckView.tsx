import { CopyButton } from '../components/CopyButton'
import { address } from '../views'
import { parts, readPart } from './data'
import type { Comparison, Example } from './data'
import { AnswerLabel, answers, Page, Summary } from './Page'
import type { Visit } from './Page'
import { useStatic } from './useStatic'
import { capital, inputText, numberWord, plural, seedText, verdictText } from './words'
import './check.css'

const check = (value: unknown) => readPart(parts.check, value)
const exits = ['nothing changed and nothing is open', 'at least one call changed', 'the check failed',
  'no change was found, but something is not proved by a run']
const order = ['changed', 'preserved', 'documented', 'undecided'] as const
const settings = (list: string[]) => list.length ? list.join(', ') : 'no such setting in the call'
const basis = (item: Example) => item.basis === 'verified' ? 'saved runs'
  : item.basis === 'documented_only' ? 'documentation only' : 'nothing that would decide it'

/** The style sheet puts a sign in front of the lines that the other side does not have, so the text stays pure code. */
function Code({ code, other, name, version }: {
  code: string; other: string; name: string; version: 'old' | 'new'
}) {
  const known = new Set(other.split('\n'))
  return <figure>
    <figcaption className={`${version}-version`}>{name}</figcaption>
    <pre tabIndex={0} aria-label={name}><code>{code.replace(/\n$/, '').split('\n').map((line, index) => {
      const edited = line !== '' && !known.has(line)
      return <span key={index} className={edited ? `check-${version}-line` : undefined}>{line}{'\n'}</span>
    })}</code></pre>
  </figure>
}

function Answer({ item, comparisons }: { item: Example; comparisons: Record<string, Comparison> }) {
  const { tone, limits } = answers[item.status]
  return <article className="check-answer">
    <header className={`tone-${tone}`}>
      <h2 id={`check-${item.id}`} tabIndex={-1}>
        <span className="check-title">{item.title}: </span><AnswerLabel status={item.status} /></h2>
      <p>{item.detail}</p>
    </header>
    <div className="check-code">
      <Code name="Before, 1.3.2" code={item.before} other={item.after} version="old" />
      <Code name="After, 1.8.0" code={item.after} other={item.before} version="new" />
    </div>
    <div className="check-numbers">
      <span>Saved runs behind it: <strong>{item.run_ids.length}</strong></span>
      <span>Exit code: <strong>{item.exit_code}</strong></span>
      {item.entry_ids.map((id) => <a key={id} href={address('changes', id)}>
        See the change it used{item.entry_ids.length > 1 && `: ${id}`}</a>)}
      {!item.entry_ids.length && <span>No listed change</span>}
    </div>
    <div className="check-more">
      {item.before === item.after && <p>The code is the same on both sides. Only the version is new.</p>}
      <dl>
        {item.settings_before.length + item.settings_after.length > 0 && <>
          <div><dt>Setting before</dt><dd>{settings(item.settings_before)}</dd></div>
          <div><dt>Setting after</dt><dd>{settings(item.settings_after)}</dd></div>
        </>}
        <div><dt>Based on</dt><dd>{basis(item)}</dd></div>
        <div><dt>Exit code {item.exit_code} means</dt><dd>{exits[item.exit_code]}</dd></div>
      </dl>
      {limits && <p>{limits}</p>}
      {item.run_ids.length ? <details className="details">
        <summary>{plural(item.run_ids.length, 'saved run')} with both versions</summary>
        <div className="details-body">
          <p>Each run did the same task with both versions and compared the results.</p>
          <ul className="run-list">{item.run_ids.map((id) => {
            const run = comparisons[id]
            return <li key={id}><a className="mono" href={address('changes', id)}>{id}</a>{' '}
              <strong>{verdictText(run.verdict)}</strong>, {seedText(run.seeds)}. Before:{' '}
              <code>{inputText(run.prior_inputs)}</code>. After: <code>{inputText(run.target_inputs)}</code>.</li>
          })}</ul>
        </div>
      </details> : <p>No saved run covers this edit, so the answer does not claim one.</p>}
    </div>
  </article>
}

export function CheckView({ visit }: { visit: Visit }) {
  const { state, retry } = useStatic('site.json', check)
  return <Page name="check" visit={visit} state={state} retry={retry} title="Sample checks"
    intro={'Small edits and the answer the check gives for each. ' +
      'Pick one to see what it read and why it answered that way.'}
    side={(data) => <Summary items={order.map((status) => ({
      count: data && data.examples.filter((item) => item.status === status).length,
      label: answers[status].label.toLowerCase(), tone: answers[status].tone,
    }))} title={data ? `${capital(numberWord(data.examples.length))} samples by answer` : 'Samples by answer'} />}>
    {({ examples, comparisons }) => {
      const named = examples.find((item) => item.id === visit.item)
      const shown = named ??
        examples.find((item) => item.status === 'changed' && item.before !== item.after) ?? examples[0]
      const command = shown.command.join(' ')
      return <>
        {visit.item && !named && <p className="wrap check-unknown">This link names a sample that is not on this page.</p>}
        <div className="wrap check-grid">
          <nav className="example-links" aria-label="Sample edits"><ul>{examples.map((item) => <li key={item.id}>
            <a href={address('check', item.id)} aria-current={item === shown ? 'true' : undefined}>
              <strong>{item.title}</strong> <AnswerLabel status={item.status} /></a>
          </li>)}</ul></nav>
          <Answer key={shown.id} item={shown} comparisons={comparisons} />
        </div>
        <section className="wrap check-command">
          <h2>The command behind these answers</h2>
          <p>These are saved samples, and this page checks no code. The check itself is a command that runs on your own
            computer. It reads the files and does not run them. Anyone can read its code. The link
            stands at the bottom of this page.</p>
          <pre className="code" tabIndex={0} aria-label="Command"><code>{command}</code></pre>
          <CopyButton text={command} label="Copy command" />
          <dl>{Object.values(answers).map(({ label, tone, meaning }) => <div key={label}>
            <dt className={`tone-${tone} tone-ink`}>{label}</dt><dd>{meaning}</dd></div>)}</dl>
        </section>
      </>
    }}
  </Page>
}
