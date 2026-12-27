import { address } from '../views'
import { parts, readPart } from './data'
import type { AgentExample, PublicCode as PublicData, RunSummary, Table } from './data'
import { Page, Summary } from './Page'
import type { Visit } from './Page'
import { AgentExamples } from './results/AgentExamples'
import { PublicCode } from './results/PublicCode'
import { Study } from './results/Study'
import './results.css'
import { useStatic } from './useStatic'
import { capital, numberWord } from './words'

type Results = { tables: Table[]; public_code: PublicData; agent: AgentExample[]; runs: Record<string, RunSummary> }
const check = (value: unknown) => readPart(parts.results, value)

/** What the best check did: it accepts the fewest changed calls and, of those with as few, leaves the least open. */
function bestCheck({ tables, runs }: Results) {
  const table = tables.find((item) => item.columns.some((column) => column.metric === 'false-acceptance'))
  const checks = (table?.rows ?? []).filter((row) => row.role === 'system').map((row) => {
    const part = (metric: string) => row.cells.find((cell) => cell.metric === metric) ??
      { numerator: 0, denominator: 0 }
    const answers = part('selective-accuracy'), decidable = part('coverage')
    return {
      cases: runs[row.run_id!].cases, wrong: part('false-acceptance').numerator,
      decided: answers.denominator, right: answers.numerator,
      open: decidable.denominator - decidable.numerator, rightlyOpen: part('correct-abstention').numerator,
    }
  })
  return checks.sort((one, other) => one.wrong - other.wrong || one.open - other.open)[0]
}

// Before the data is there, two signs as wide as two digits keep the lines as they will be.
const side = (data: Results | null) => {
  const best = data ? bestCheck(data) : undefined
  const all = !best || best.right === best.decided ? 'all ' : ''
  return <Summary title={`Our best check on ${best?.cases ?? '––'} test cases`} items={[
    { count: best?.decided ?? null, tone: 'blue', label: `decided, and ${all}${best?.right ?? '––'} were right` },
    { count: best?.open ?? null, tone: 'amber', label: 'left open although an answer exists' },
    { count: best?.rightlyOpen ?? null, tone: 'grey', label: 'rightly left open' },
  ]} />
}

// The count in the file. Only the room before the data arrives depends on it, and the browser suite compares both.
const EXPECTED = 'Fourteen'

export function ResultsView({ visit }: { visit: Visit }) {
  const { state, retry } = useStatic('site.json', check)
  const count = state.kind === 'ready' ? capital(numberWord(state.data.tables.length + 1)) : 'Our'
  return <Page name="results" visit={visit} state={state} retry={retry} side={side}
    title="Every result, including the losses"
    intro={<><span className="results-count" data-room={state.kind === 'ready' ? undefined : EXPECTED}>{count}</span> studies
      made inside this project. All test cases were written or chosen during development, so none of these is an independent score.</>}>
    {({ tables, public_code: projects, agent, runs }) => {
      // An address names a study or a run. A run that is part of several studies opens the first of them.
      const study = tables.find((table) => table.id === visit.item)
      const withRun = tables.find((table) => table.rows.some((row) => row.run_id && row.run_id === visit.item))
      const ofProjects = visit.item === projects.id ? projects : null
      const shown = study ?? withRun ?? tables[0]
      return <div className="wrap results">
        {visit.item && !ofProjects && !study && !withRun &&
          <p className="results-unknown">This link names a study or a run that is not on this page.</p>}
        <div className="results-grid">
          <nav aria-label="Studies"><ul className="study-links">{[...tables, projects].map((table) => <li key={table.id}>
            <a href={address('results', table.id)} aria-current={table === (ofProjects ?? shown) ? 'true' : undefined}>{table.title}</a>
          </li>)}</ul></nav>
          {ofProjects ? <PublicCode data={ofProjects} />
            : <Study key={shown.id} table={shown} runs={runs} wanted={withRun ? visit.item : null} moves={visit.moves}>
              {shown.id === 'agent-questions' && <AgentExamples examples={agent} />}
            </Study>}
        </div>
      </div>
    }}
  </Page>
}
