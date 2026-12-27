import { address } from '../../views'
import type { PublicCode as Data } from '../data'
import { decimal, plural } from '../words'

type Rate = Data['rows'][number]['of_drawn']
const percent = (value: number) => `${decimal(value * 100, 0)}%`

/** A share as text, as a bar and with its interval. */
function RateCell({ rate, tone }: { rate: Rate; tone: string }) {
  return <td><strong>{rate.numerator} of {rate.denominator}</strong>
    <span className={`result-bar ${tone}`} aria-hidden="true"><span style={{ width: `${rate.numerator / rate.denominator * 100}%` }} /></span>
    <small>{percent(rate.low)} to {percent(rate.high)}</small></td>
}

function Changes({ rows }: { rows: Data['top_changes'] }) {
  return <div className="table-frame" tabIndex={0} role="region" aria-label="Table: the most frequent changes">
    <table className="all-numbers" aria-label="The most frequent changes">
      <thead><tr><th scope="col">Change</th><th scope="col">Projects</th><th scope="col">Outside tests and examples</th><th scope="col">Calls</th></tr></thead>
      <tbody>{rows.map((row) => <tr key={row.id}>
        <th scope="row"><a href={address('changes', row.id)}>{row.symbol.replace('sklearn.', '')}{row.parameter && `, ${row.parameter}`}</a>
          <small>{row.basis === 'documented_only' ? 'Documentation only' : row.silent ? 'Tested, silent' : 'Tested'}</small></th>
        <td>{row.projects}</td><td>{row.projects_in_other_code}</td><td>{row.calls}</td>
      </tr>)}</tbody>
    </table>
  </div>
}

/** The count in public projects. It compares no methods, so it has its own table. Its numbers come from one file of totals. */
export function PublicCode({ data }: { data: Data }) {
  const { versions, reading, undecided, checker_faults: faults } = data
  const silent = data.rows.find((row) => row.count === 'silent')!.of_drawn.numerator
  return <section className="study" aria-labelledby={`results-${data.id}`}>
    <h2 className="h2" id={`results-${data.id}`} tabIndex={-1}>{data.short}</h2>
    <p className="study-question">{data.question}</p>
    <div className="table-frame" tabIndex={0} role="region" aria-label="Result table">
      <table className="result-table" aria-label={data.title}>
        <thead><tr><th scope="col">Projects with a call that</th>
          <th scope="col">Of all drawn projects<small>95% interval below</small></th>
          <th scope="col">Of those that import scikit-learn<small>95% interval below</small></th>
          <th scope="col">Calls<small>In all projects together</small></th></tr></thead>
        <tbody>{data.rows.map((row) => {
          const tone = row.count === 'documentation_only' ? 'tone-amber' : row.count === 'any_finding' ? 'tone-grey' : 'tone-orange'
          return <tr key={row.count}><th scope="row">{row.label}</th>
            <RateCell rate={row.of_drawn} tone={tone} /><RateCell rate={row.of_scikit_learn} tone={tone} />
            <td><strong>{row.calls}</strong><small>{row.calls_in_tests_or_examples} in tests, examples or documentation</small></td></tr>
        })}</tbody>
      </table>
    </div>
    <p className="study-note">{data.note}</p>
    <details className="details study-details">
      <summary>Details</summary>
      <div className="details-body">
        <h3>The projects</h3>
        <p>{data.drawn} projects were drawn from a list of {data.candidates} with a fixed random seed, and none was replaced. {data.with_scikit_learn} could
          be read and import scikit-learn, {data.no_scikit_learn} never import it, {data.not_fetched} could not be fetched and {data.not_read} could
          not be read. One project can stand in several rows of the table.</p>
        <h3>The most frequent changes</h3>
        <Changes rows={data.top_changes} />
        <h3>Were the findings right?</h3>
        <p>{reading.drawn} findings of all kinds were drawn, at most one from each project, and the code around them was read: {reading.right} right, {reading.wrong} wrong
          and {reading.unclear} unclear. The 95% interval of the right ones is {percent(reading.low)} to {percent(reading.high)}. This reading was done
          inside this project, so it is no independent check.</p>
        <p>Right means that the code meets the stated condition. In at least {reading.no_effect_at_least} of the {reading.right} the reader saw that the change
          has no effect at that place, for example because the object is never fitted.</p>
        {faults.length > 0 && <>
          <p>The wrong ones show {plural(faults.length, 'fault')} of the check. The study counted them and did not repair them. The
            check was repaired later for most of these forms, but an argument that neither version knows, such as <code>n_jobs</code> of <code>KMeans</code>, is
            still not noticed. The numbers above were measured before the repair and still contain both faults.</p>
          <ul>{faults.map((fault) => <li key={fault.description}>{fault.description} {plural(fault.findings, 'finding')} in {plural(fault.projects, 'project')}.</li>)}</ul>
        </>}
        <h3>What the projects say about their version</h3>
        <p>{plural(versions.below_1_4, 'project')} only allow scikit-learn below 1.4, {versions.allows_1_4} allow 1.4 or
          newer, {versions.says_nothing} say nothing, and {versions.unclear} cannot be read clearly. Of the {silent} projects with a
          tested silent change, {data.versions_with_silent.allows_1_4} allow 1.4 or newer.</p>
        <h3>What the check could not decide or read</h3>
        <p>{plural(undecided.calls, 'call')} in {plural(undecided.projects, 'project')} stayed undecided, because the code does not show the
          setting that decides. {undecided.projects_without_a_finding} of these projects have no finding at all.</p>
        {data.not_analysed.length > 0 && <>
          <p>These places were not analysed. The word is the reason that the report of the check gives.</p>
          <ul>{data.not_analysed.map(({ reason, projects, calls_or_files }) =>
            <li key={reason}><code>{reason}</code>: {plural(calls_or_files, 'place')} in {plural(projects, 'project')}</li>)}</ul>
        </>}
        <h3>Where the numbers come from</h3>
        <div className="run-card"><dl>
          <div><dt>File</dt><dd><code>{data.file}</code></dd></div>
          <div><dt>Time</dt><dd><time dateTime={data.time}>{data.time.replace('T', ' ').replace('Z', ' UTC')}</time></dd></div>
          <div><dt>Code</dt><dd><code>{data.checker_commit.slice(0, 12)}</code></dd></div>
          <div><dt>Rules</dt><dd><code>{data.rules_hash.slice(0, 12)}</code> (start of the SHA-256 value)</dd></div>
          <div><dt>Sample</dt><dd><code>{data.sample_hash.slice(0, 12)}</code> (start of the SHA-256 value)</dd></div>
        </dl></div>
        <p>No project is named, here or in the file. The list of changes and the rules come from this project, and nobody outside it has checked them.</p>
      </div>
    </details>
  </section>
}
