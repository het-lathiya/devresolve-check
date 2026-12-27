import { useLayoutEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { CopyButton } from '../../components/CopyButton'
import { address } from '../../views'
import type { Cell, Row, RunSummary, Table } from '../data'
import { against, cellText, methods, metricHelp, plural, rate, systemTypes } from '../words'

type Column = Table['columns'][number]
type Line = { key: string; name: string; more: string; row: Row; cells: Cell[] | null }

const comparisons = {
  better: { tone: 'tone-blue', text: 'better than the best baseline' },
  worse: { tone: 'tone-orange', text: 'worse than the best baseline' },
  same: { tone: 'tone-grey', text: 'same as the best baseline' },
}
const cellOf = (cells: Cell[], { metric }: Column) => cells.find((item) => item.metric === metric)

function Heads({ first, columns }: { first: string; columns: Column[] }) {
  return <thead><tr><th scope="col">{first}</th>{columns.map(({ metric, label, better }) =>
    <th scope="col" key={metric} className={better}>{label}
      <small>{better === 'lower' ? 'Lower' : 'Higher'} is better</small></th>)}</tr></thead>
}

/** One value as text and as a bar. A value that nobody measured has no bar. */
function BarCell({ row, column }: { row: Row; column: Column }) {
  const cell = cellOf(row.cells, column)
  const value = cell ? rate(cell) : null
  const text = !cell ? 'not measured' : value === null ? 'nothing to count'
    : cell.kind === 'share' ? `${cell.numerator} of ${cell.denominator}` : cellText(cell).main
  // Where less is better a long bar is bad, so it has the other colour.
  const tone = row.role === 'baseline' ? 'result-simple' : column.better === 'lower' ? 'tone-orange' : 'tone-blue'
  return <td><strong>{text}</strong>{value !== null &&
    <span className={`result-bar ${tone}`} aria-hidden="true"><span style={{ width: `${value * 100}%` }} /></span>}</td>
}

/** The first three columns with bars. "Details" has every column. */
function MainTable({ table }: { table: Table }) {
  const columns = table.columns.slice(0, 3)
  const shorterIsBetter = columns.some((column) => column.better === 'lower' &&
    table.rows.some((row) => row.role === 'system' && cellOf(row.cells, column)?.numerator))
  return <>
    <div className="table-frame" tabIndex={0} role="region" aria-label="Result table">
      <table className="result-table" aria-label={table.title}>
        <Heads first="Method" columns={columns} />
        <tbody>{table.rows.map((row, index) => <tr key={index}>
          <th scope="row">{row.label}</th>
          {columns.map((column) => <BarCell key={column.metric} row={row} column={column} />)}
        </tr>)}</tbody>
      </table>
    </div>
    <p className="result-legend">
      <span><span className="mark tone-blue" />tried here</span>
      {shorterIsBetter && <span><span className="mark tone-orange" />tried here, and a shorter bar is better</span>}
      {table.rows.some((row) => row.role === 'baseline') &&
        <span><span className="mark result-simple" />simple method to beat</span>}
    </p>
  </>
}

function Value({ table, row, cell }: { table: Table; row: Row; cell: Cell }) {
  const { main, more } = cellText(cell)
  const result = row.role === 'system' ? against(table, cell) : null
  return <>
    <a className="result-value" href={address('results', row.run_id!)}>
      <strong>{main}</strong>{more && ` ${more}`}<span className="sr-only">, open the run</span></a>
    {result && <small className={`${comparisons[result].tone} tone-ink`}>{comparisons[result].text}</small>}
  </>
}

function Numbers({ table, label, lines, first = 'Method' }: {
  table: Table; label: string; first?: string; lines: Line[]
}) {
  return <div className="table-frame" tabIndex={0} role="region" aria-label={`Table: ${label}`}>
    <table className="all-numbers" aria-label={label}>
      <Heads first={first} columns={table.columns} />
      <tbody>{lines.map(({ key, name, more, row, cells }) => <tr key={key}>
        <th scope="row">{name}<small>{more}</small></th>
        {cells ? table.columns.map((column) => {
          const cell = cellOf(cells, column)
          return <td key={column.metric}>{cell ? <Value table={table} row={row} cell={cell} /> : 'not counted'}</td>
        }) : <td colSpan={table.columns.length}>Not measured. There is no number to show.</td>}
      </tr>)}</tbody>
    </table>
  </div>
}

/** Up to a hundred rows, so they are drawn when a visitor opens the part and not before. */
function Families({ table }: { table: Table }) {
  const [opened, setOpened] = useState(false)
  const lines = table.rows.flatMap((row, index) => row.families.map((item) => ({
    key: `${index}-${item.family}`, name: item.family.replaceAll('-', ' '),
    more: methods[row.system]?.name ?? row.label, row, cells: item.cells,
    // One family stands together, so that the methods can be compared in it. The sort keeps their order.
  }))).sort((one, other) => one.name.localeCompare(other.name))
  if (!lines.length) return null
  return <details className="details" onToggle={(event) => { if (event.currentTarget.open) setOpened(true) }}>
    <summary>The same numbers by family of changes</summary>
    {/* No rows: the best baseline counts all cases, so the number of one family is not compared with it. */}
    {opened && <div className="details-body">
      <Numbers table={{ ...table, rows: [] }} label={`${table.title}, by family`} lines={lines}
        first="Family, method" />
    </div>}
  </details>
}

function Run({ id, run }: { id: string; run: RunSummary }) {
  const command = run.command.join(' ')
  const changed = run.tree === 'changed' ? 'with changes that were not committed yet' : 'nothing uncommitted'
  return <li className="run-card">
    <h3 id={`results-${id}`} tabIndex={-1}>Run <code>{id}</code></h3>
    <dl>
      <div><dt>System</dt><dd>{run.system}. {systemTypes[run.system_type]}.</dd></div>
      <div><dt>Cases</dt><dd>{run.cases ? <>{run.cases} from <code>{run.data_name}</code></>
        : <>Only totals of <code>{run.data_name}</code>. The labels are private, so nobody can count these numbers again
          without them.</>}</dd></div>
      <div><dt>Time</dt>
        <dd><time dateTime={run.time}>{run.time.replace('T', ' ').replace('Z', ' UTC')}</time></dd></div>
      <div><dt>Seed</dt><dd>{run.seed ?? 'none'}</dd></div>
      <div><dt>Code</dt><dd><code>{run.code_sha.slice(0, 12)}</code>, {changed}</dd></div>
      <div><dt>Data</dt><dd><code>{run.data_hash.slice(0, 12)}</code> (start of the SHA-256 value)</dd></div>
      <div><dt>Command</dt><dd><code>{command}</code></dd></div>
    </dl>
    <CopyButton text={command} label="Copy command" />
  </li>
}

function Details({ table, runs }: { table: Table; runs: Record<string, RunSummary> }) {
  const lines = table.rows.map((row, index) => {
    const method = methods[row.system]
    const more = [method && row.label, row.role === 'baseline' && 'Baseline',
      row.system_type ? systemTypes[row.system_type] : 'Not measured'].filter(Boolean).join('. ')
    const cells = row.run_id ? row.cells : null
    return { key: `${index}`, name: method?.name ?? row.label, more: `${more}.`, row, cells }
  })
  const explained = table.rows.filter((row, index) =>
    row.system in methods && table.rows.findIndex((other) => other.system === row.system) === index)
  const own = [...new Set(table.rows.flatMap((row) => row.run_id ?? []))]
  return <div className="details-body">
    <p>Most numbers show a count of cases, such as right / all. Each number links to its run.
      A <strong>baseline</strong> is a very simple method. A method is only useful where it is better than that. With so
      few cases a small difference can be chance.</p>
    <Numbers table={table} label={`${table.title}, all numbers`} lines={lines} />
    {!table.rows.some((row) => row.role === 'baseline') &&
      <p>No baseline was measured on these cases, so nothing here says better or worse.</p>}
    <Families table={table} />
    <h3>What each number means</h3>
    <ul>{table.columns.map(({ metric, label }) => metricHelp[metric] &&
      <li key={metric}><strong>{label}:</strong> {metricHelp[metric]}.</li>)}</ul>
    {explained.length > 0 && <>
      <h3>The methods in plain words</h3>
      <ul>{explained.map(({ system, label }) =>
        <li key={system}><strong>{methods[system].name}</strong> ({label}): {methods[system].help}.</li>)}</ul>
    </>}
    <h3>Where the cases come from</h3>
    <p>Cases: <code>{table.data_name}</code> ({table.basis}). There is no independent score yet. {own.some((id) => !runs[id].cases)
      ? 'The notes are those of scikit-learn. One person labelled them inside this project, and nobody else has checked the labels.'
      : 'The rules and the cases come from the same project, and nobody outside it has checked them, so on other code the numbers can be lower.'} All
      runs were made on one computer.</p>
    <h3>{plural(own.length, 'run')} behind the numbers</h3>
    <ul className="run-cards">{own.map((id) => <Run key={id} id={id} run={runs[id]} />)}</ul>
  </div>
}

/** One study. `wanted` is the run that the address names, `moves` counts the visits, `children` are saved examples. */
export function Study({ table, runs, wanted, moves, children }: {
  table: Table; runs: Record<string, RunSummary>; wanted: string | null; moves: number; children?: ReactNode
}) {
  const details = useRef<HTMLDetailsElement>(null)
  // Opened before the page gives the run the focus. What a visitor opened stays open on the way back.
  useLayoutEffect(() => { if (wanted && details.current) details.current.open = true }, [wanted, moves])
  return <section className="study" aria-labelledby={`results-${table.id}`}>
    <h2 className="h2" id={`results-${table.id}`} tabIndex={-1}>{table.short}</h2>
    <p className="study-question">{table.question}</p>
    <MainTable table={table} />
    <p className="study-note">{table.note}</p>
    {children}
    <details className="details study-details" ref={details}>
      <summary>Details</summary>
      <Details table={table} runs={runs} />
    </details>
  </section>
}
