import type { AgentExample as Example } from '../data'
import { inputText, plural } from '../words'

type Run = Example['runs'][number]
const headings: Record<Example['kind'], string> = {
  first: 'Saved example: the first question', first_with_program: 'Saved example: the first question that a program covers',
  first_wrong: 'The first question that the agent got wrong',
}
const agreement: Record<Run['agree'], { tone: string; text: string }> = {
  no: { tone: 'tone-orange', text: 'The two versions differ.' }, yes: { tone: 'tone-blue', text: 'The two versions agree.' },
  by_chance: { tone: 'tone-grey', text: 'The versions differ only as much as another random seed would.' },
  not_decided: { tone: 'tone-amber', text: 'This run decided nothing.' },
}

function Compared({ run }: { run: Run }) {
  const { tone, text } = agreement[run.agree]
  return <li>
    <strong>Run both versions</strong>
    <p>The reviewed program <code>{run.program}</code>{Object.keys(run.inputs).length > 0 && <> with <code>{inputText(run.inputs)}</code></>}
      {run.seeds > 0 && `, ${run.seeds} random seeds`}.</p>
    <div className="table-frame" tabIndex={0} role="region" aria-label={`Values of the program ${run.program}`}>
      <table><thead><tr><th scope="col">Number</th><th scope="col">1.3.2</th><th scope="col">1.8.0</th></tr></thead>
        <tbody>{run.rows.map((row) => <tr key={row.name}><th scope="row">{row.name.replaceAll('_', ' ')}</th>
          <td>{row.prior}</td><td>{row.target}</td></tr>)}</tbody></table>
    </div>
    <p className={`agent-found ${tone} tone-ink`}>{text}</p>
  </li>
}

function Steps({ example }: { example: Example }) {
  const { searches, runs, verdict } = example
  return <>
    <p>Saved during the test, not live. Searches stand first and runs after them, whatever their order was. The agent
      used {plural(example.requests, 'request')} to the model and {example.seconds} seconds.</p>
    <ol className="agent-steps">
      <li><strong>Question</strong>
        <pre tabIndex={0} role="region" aria-label="Code of the question"><code>{example.code}</code></pre>
        <p>{example.data}</p><p>What happens to this call from 1.3.2 to 1.8.0?</p></li>
      {searches.map((search, index) => <li key={index}><strong>Search the documentation of {search.version}</strong>
        <p><code>{search.query}</code> found {plural(search.passages, 'passage')}.</p>
        {search.quotes.map((quote) => <blockquote key={quote.passage + quote.text}>{quote.text}
          <small>{quote.passage}</small></blockquote>)}</li>)}
      {!searches.length && <li><strong>No search</strong><p>The agent did not look into the documentation.</p></li>}
      {runs.map((run) => <Compared key={run.id} run={run} />)}
      {!runs.length && <li><strong>No run</strong><p>No program ran for this question. A comparison that was refused, for example because of its inputs, is
        not listed here.</p></li>}
      <li><strong>Answer: {verdict ?? 'none that could be used'}</strong>
        {example.explanation && <p>{example.explanation}</p>}
        <p>{example.supported ? 'The check without a model found its evidence.' : 'The check without a model did not accept its evidence.'}</p>
        <p className={`agent-found ${example.right ? 'tone-blue' : 'tone-orange'} tone-ink`}>
          {example.right ? 'This is the right answer.' : `The right answer is: ${example.right_answer}.`}</p></li>
    </ol>
  </>
}

/** The steps of the agent for questions that were named before anybody knew an answer, and its first wrong answer. */
export function AgentExamples({ examples }: { examples: Example[] }) {
  return <div className="agent-examples">{examples.map((example) => example.kind === 'first_wrong'
    ? <details className="details" key={example.kind} id="agent-failure"><summary>{headings[example.kind]}</summary>
      <div className="details-body"><Steps example={example} /></div></details>
    : <section key={example.kind} aria-labelledby={`agent-${example.kind}`}>
      <h3 id={`agent-${example.kind}`}>{headings[example.kind]}</h3><Steps example={example} /></section>)}</div>
}
