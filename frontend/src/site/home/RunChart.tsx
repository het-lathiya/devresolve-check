import { useState } from 'react'
import { address } from '../../views'
import type { Comparison, Headline, Reading } from '../data'
import { capital, decimal, inputText, numberWord, plural, seedText, verdictText } from '../words'

/** The large drawing and the one for phones, whose text is as large but whose dots are smaller. */
const drawings = [
  { name: 'wide', width: 820, radius: 4.6, column: 9.3, rise: 5.4, every: 1 },
  { name: 'narrow', width: 330, radius: 2.5, column: 5.15, rise: 4.9, every: 2 },
]
const HEIGHT = 318
/** The base line of each version and the place of its name. */
const ROWS = { old: { base: 132, name: 16 }, new: { base: 286, name: 164 } }
const MARK = 50

/** From just below the lowest value to the next mark above the highest one. */
function axisOf(values: number[]) {
  const start = Math.floor(Math.min(...values) / 10) * 10
  const end = Math.ceil(Math.max(...values) / MARK) * MARK
  const first = Math.ceil(start / MARK) * MARK
  return { start, end, marks: Array.from({ length: (end - first) / MARK + 1 }, (_, index) => first + index * MARK) }
}

function Drawing({ drawing, before, after, headline, label }: {
  drawing: typeof drawings[number]; before: number[]; after: number[]; headline: Headline; label: string
}) {
  const { name, width, radius, column, rise, every } = drawing
  const { prior, target } = headline
  // The unedited runs set the axis, so it stays when the dots move.
  const { start, end, marks } = axisOf([...prior.values, ...target.values, ...after])
  const scale = (width - 40) / (end - start)
  const x = (value: number) => 12 + (value - start) * scale
  /** Equal values stand on top of each other. A very high column is pressed together, so that it stays in the drawing. */
  const dots = (values: number[], base: number) => {
    const columns = values.map((value) => Math.round((value - start) * scale / column))
    const tallest = Math.max(...columns.map((place) => columns.filter((other) => other === place).length))
    const step = Math.min(rise, 126 / tallest)
    return columns.map((place, index) => <circle key={index} cx={12 + place * column} r={radius}
      cy={base - 6 - columns.slice(0, index).filter((other) => other === place).length * step} />)
  }
  return <svg className={`runs-${name}`} viewBox={`0 0 ${width} ${HEIGHT}`} role="img" aria-label={label}>
    {([[prior, before, 'old'], [target, after, 'new']] as const).map(([side, values, age]) =>
      <g key={age} className={`runs-${age}`}>
        <text x={width} y={ROWS[age].name} textAnchor="end">scikit-learn {side.version}</text>
        <line x2={width} y1={ROWS[age].base} y2={ROWS[age].base} />
        {dots(values, ROWS[age].base)}
      </g>)}
    {marks.filter((_, index) => index % every === 0).map((mark) =>
      <text key={mark} className="runs-mark" x={x(mark)} y={HEIGHT - 10} textAnchor="middle">{mark}</text>)}
  </svg>
}

const range = ({ values }: Reading) => [Math.min(...values), Math.max(...values)].map((value) => Math.round(value))

export function RunChart({ headline, comparisons }: { headline: Headline; comparisons: Record<string, Comparison> }) {
  const [repaired, setRepaired] = useState(false)
  const { prior, target, repair, seeds, worse, better, signature } = headline
  const after = repaired ? headline.repaired : target
  // Every dot is another start, so the call stands here without the number of one start.
  const call = after.code.replace(`, random_state=${headline.random_state}`, '')
  const runs = [...new Set([prior, target, headline.repaired].map((side) => side.run_id))]
  const [low, high] = range(prior)
  const [newLow, newHigh] = range(after)
  const equal = headline.equal_after_repair
  const label = `Inertia of ${seeds} random starts. Version ${prior.version} stays between ${low} and ${high}. ` + (repaired
    ? `With ${repair}, ${equal} of ${seeds} results of version ${after.version} equal those of ${prior.version}.`
    : `Version ${after.version} spreads from ${newLow} to ${newHigh}: ${worse} starts got worse and ${better || 'none'} got better.`)
  // Each claim below follows the data, so that other runs cannot leave a wrong sentence behind.
  const restored = equal === seeds
  const unedited = prior.code === target.code
  const good = repaired ? restored : worse === 0
  const tries = [numberWord(signature.prior.tries), numberWord(signature.target.tries)]
  const messages = target.error ? 'stops with an error' : target.warnings.length ? `shows a ${target.warnings.join(' and a ')}` : 'shows no error and no warning'

  return <section className="wrap section" aria-labelledby="home-runs">
    <h2 className="h2" id="home-runs">One default changed. {worse + better ? `Watch ${seeds} runs move.` : `All ${seeds} runs stayed the same.`}</h2>
    <p className="lead">{unedited ? 'The same line of code' : 'The old line and the edited one'}, with the same data, on both versions. Add one argument
      and {restored ? 'the old result comes back' : `${equal} of ${seeds} starts give the old result again`}.</p>
    <div className="runs">
      <div className="runs-bar dark">
        <code>{call}</code>
        <div>
          <button type="button" aria-pressed={!repaired} onClick={() => setRepaired(false)}>{unedited ? 'Not edited' : 'Edited'}</button>
          <button type="button" aria-pressed={repaired} onClick={() => setRepaired(true)}>Add {repair}</button>
        </div>
      </div>
      <div className="runs-body">
        <div className="runs-drawing">
          {drawings.map((drawing) => <Drawing key={drawing.name} drawing={drawing} headline={headline} label={label}
            before={prior.values} after={after.values} />)}
          <p className="fine">Each dot is one random start. Further right means looser clusters (higher inertia), so left is better.</p>
        </div>
        <div className="runs-side">
          <div aria-live="polite">
            <p className={`runs-big${good ? ' runs-good' : ''}`}>{repaired ? equal : worse} of {seeds}</p>
            <p>{repaired ? 'starts give the old result again.'
              : `starts got worse after the upgrade. ${better ? `${capital(numberWord(better))} got better.` : 'None got better.'}`}</p>
          </div>
          <p className="runs-reason">{repaired ? (repair === `${signature.parameter}=${signature.prior.tries}`
            ? `One added argument brings back the ${tries[0]} tries that ${prior.version} used.` : `The call now has ${repair}.`)
            : <>Version {target.version} {messages}. The default went from {tries[0]} tries to {tries[1]}.
              {prior.warnings.length > 0 && ` Version ${prior.version} had announced it in a ${prior.warnings.join(' and a ')}.`}</>}</p>
          <p className="fine">{headline.points} generated points, {headline.clusters} clusters, {seeds} starts. {capital(numberWord(runs.length))} saved
            runs on one computer. Your data can behave differently.</p>
        </div>
      </div>
    </div>
    <details className="details runs-details">
      <summary>The numbers and the saved runs behind this chart</summary>
      <div className="details-body">
        <ul className="run-list">{[prior, target, headline.repaired].map((side, index) => <li key={index}>
          <strong>{side.version}</strong> <code>{side.code}</code>: inertia {decimal(side.value)} from this one start,
          {' '}{decimal(side.mean)} on average over all {seeds} starts.</li>)}</ul>
        <p>Inertia adds up how far each point is from the centre of its cluster (the squared distances). A lower number means tighter clusters.
          Data: {headline.data}. One example does not say how much your own results change.</p>
        <p>KMeans begins at random positions. <code>{signature.parameter}</code> says how many tries it makes before it keeps the best one. When you write
          neither <code>n_init</code> nor <code>init</code>, {prior.version} makes {tries[0]} and {target.version} makes {tries[1]}.
          {' '}<a href={address('changes', headline.entry_id)}>This change with its documentation</a>. <a href={address('changes', 'silent')}>All
          silent changes that were tested</a>.</p>
        <ul className="run-list">{runs.map((id) => <li key={id}>
          <code>{id}</code> {comparisons[id].question}: {verdictText(comparisons[id].verdict)}, {seedText(comparisons[id].seeds)}.
          Before: <code>{inputText(comparisons[id].prior_inputs)}</code>. After: <code>{inputText(comparisons[id].target_inputs)}</code>.</li>)}</ul>
        <p>{plural(runs.length, 'saved run')}. Everything on this page was saved before. No code runs here.</p>
      </div>
    </details>
  </section>
}
