import { useMemo, useState } from 'react'
import type { ReactNode } from 'react'
import { flushSync } from 'react-dom'
import { address } from '../views'
import { readCatalog } from './data'
import type { Catalog, Entry } from './data'
import { Page, Summary } from './Page'
import type { Tone, Visit } from './Page'
import { useStatic } from './useStatic'
import { isEqual, isSilent, outcomeText, plural, seedText, verdictText } from './words'
import './changes.css'

const FIRST_ROWS = 10
const MORE_ROWS = 20
/** The change that the start page explains is open at first, as an example of what a row holds. */
const FIRST_OPEN = 'kmeans-n-init-init-default'
const kinds: Record<Entry['kind'], string> = {
  removed: 'removed', renamed: 'renamed', default_changed: 'new default', added: 'added', deprecated: 'deprecated',
  behaviour: 'other behaviour',
}
const familyName = (family: string) => family.replaceAll('-', ' ')
const tone = ({ status, verdict }: Entry): Tone =>
  status !== 'verified' || verdict === 'unresolved' ? 'grey' : isEqual(verdict) ? 'blue' : 'orange'

type Group = { id: string; name: string; note: string; entries: Entry[] }

/** The tabs. Every number comes from the entries. */
function groupsOf({ entries, counts }: Catalog): Group[] {
  const tested = entries.filter((entry) => entry.status === 'verified')
  const equal = tested.filter((entry) => isEqual(entry.verdict)).length
  return [
    { id: 'silent', name: 'Silent', entries: entries.filter((entry) => isSilent(entry, entries)),
      note: 'Silent: the same code still runs on 1.8.0 with no error or warning, but a saved run gave ' +
        'another result. Untested changes are not counted.' },
    { id: 'breaks', name: 'Old call fails', entries: tested.filter((entry) => entry.verdict === 'breaks'),
      note: 'The call that worked on 1.3.2 raises an error on 1.8.0.' },
    { id: 'tested', name: 'Tested', entries: tested,
      note: `Of ${tested.length} tested changes, ${tested.length - equal} gave a difference and ${equal} gave none ` +
        `on the tested inputs or none beyond chance. There are ${counts.runs} saved runs behind them.` },
    { id: 'documented', name: 'Documentation only',
      entries: entries.filter((entry) => entry.status !== 'verified'),
      note: 'Taken from the documentation of both versions. No run here confirms them.' },
    { id: 'all', name: 'All', entries, note: 'Every change on the list. The list is not complete.' },
  ]
}

function Sources({ entry }: { entry: Entry }) {
  return <ul className="run-list">{entry.evidence.map((item, index) => <li key={index}>
    <span className={item.version === '1.3.2' ? 'old-version' : 'new-version'}>{item.version}</span>{' '}
    {item.summary}{' '}
    {item.url ? <a href={item.url} target="_blank" rel="noopener noreferrer">
      {item.object.split('.').at(-1)}, documentation of {item.version}
      <span className="sr-only"> (opens a new tab)</span></a>
      : 'No documentation page exists for this name.'}
  </li>)}</ul>
}

/** What a row shows when it is open. `linked`: an address named this change, so its evidence is open too. */
function Evidence({ entry, runs, silent, linked }: {
  entry: Entry; runs: Catalog['runs']; silent: boolean; linked: boolean
}) {
  return <div className="change-body">
    <dl>
      <div><dt className="old-version">1.3.2</dt><dd>{entry.old_behaviour}</dd></div>
      <div><dt className="new-version">1.8.0</dt><dd>{entry.new_behaviour}</dd></div>
    </dl>
    <p><strong>What to do:</strong> {entry.action ?? 'No advice is recorded.'}</p>
    <p className="fine">Kind of change: {kinds[entry.kind]}.{silent && ' Silent: 1.8.0 gives no error and no warning.'}
      {entry.status !== 'verified' && ' Not tested here. This is what the documentation says:'}
      {entry.status === 'verified' && !entry.evidence.length && ' No documentation names this change.'}</p>
    {entry.status !== 'verified' ? <Sources entry={entry} /> : <>
      <details className="details" open={linked}>
        <summary>{plural(entry.run_ids.length, 'saved run')} with both versions</summary>
        <ul className="details-body run-list">{entry.run_ids.map((id) => {
          const { question, verdict, seeds } = runs[id]
          return <li key={id} id={`changes-${id}`} tabIndex={-1}>
            <code>{id}</code> {question}: <strong>{verdictText(verdict)}</strong>, {seedText(seeds)}</li>
        })}</ul>
      </details>
      {entry.evidence.length > 0 && <details className="details" open={linked}>
        <summary>{plural(entry.evidence.length, 'documented fact')}</summary>
        <div className="details-body"><Sources entry={entry} /></div>
      </details>}
    </>}
  </div>
}

function List({ entries, runs, silent, first, linked = false, children }: {
  entries: Entry[]; runs: Catalog['runs']; silent: Set<string>; first: string; linked?: boolean; children?: ReactNode
}) {
  const [open, setOpen] = useState<Record<string, boolean>>({ [first]: true })
  const row = (entry: Entry) => {
    const { id, symbol, parameter, condition, verdict, run_ids } = entry
    const isOpen = Boolean(open[id])
    return <li key={id} className={isOpen ? 'change change-open' : 'change'}>
      <h3><button type="button" id={`changes-${id}`} aria-expanded={isOpen}
        onClick={() => setOpen((previous) => ({ ...previous, [id]: !previous[id] }))}>
        <span className="change-name">
          <span className="mono"><strong>{symbol.replace(/^sklearn\./, '')}</strong>{' '}
            {parameter && <span className="change-parameter">{parameter}</span>}</span>{' '}
          <span className="change-when fine">{condition ? `when ${condition}` : 'in every case listed'}</span>
        </span>{' '}
        <span className={`change-outcome tone-ink tone-${tone(entry)}`}>{outcomeText(verdict)}</span>{' '}
        <span className="change-proof fine">
          {run_ids.length ? plural(run_ids.length, 'saved run') : 'documentation'}</span>
      </button></h3>
      {isOpen && <Evidence entry={entry} runs={runs} silent={silent.has(id)} linked={linked} />}
    </li>
  }
  return <div className="change-list">
    {entries.length > 0 && <ul>{entries.map(row)}</ul>}
    {children}
  </div>
}

function Browser({ catalog, groups, silent }: { catalog: Catalog; groups: Group[]; silent: Set<string> }) {
  const start = { tab: groups[0].id, text: '', family: '', rows: FIRST_ROWS }
  const [{ tab, text, family, rows }, setView] = useState(start)
  const { families, texts } = useMemo(() => ({
    families: [...new Set(catalog.entries.map((entry) => entry.family))].sort(),
    texts: new Map(catalog.entries.map(({ id, symbol, aliases, parameter, family }) =>
      [id, [symbol, ...aliases, parameter ?? '', id, familyName(family)].join(' ').toLowerCase()])),
  }), [catalog])
  const words = text.toLowerCase().split(/\s+/).filter(Boolean)
  const matches = (entry: Entry) => (!family || entry.family === family) &&
    words.every((word) => texts.get(entry.id)!.includes(word))
  const group = groups.find((item) => item.id === tab)!
  const found = group.entries.filter(matches)
  const elsewhere = found.length ? 0 : catalog.entries.filter(matches).length

  const filter = (change: Partial<typeof start>) =>
    setView((previous) => ({ ...previous, rows: FIRST_ROWS, ...change }))
  /** The pressed button is gone or further down afterwards, so the first new row takes the focus. */
  function reveal(change: Partial<typeof start>, id: string) {
    flushSync(() => setView((previous) => ({ ...previous, ...change })))
    document.getElementById(`changes-${id}`)?.focus({ preventScroll: true })
  }

  return <>
    <h2 className="sr-only">List of changes</h2>
    <div className="change-tabs">{groups.map(({ id, name, entries }) => <button key={id} type="button"
      className="button change-tab" id={id === 'silent' ? 'changes-silent' : undefined} aria-pressed={id === tab}
      onClick={() => filter({ tab: id })}>{name} <span>{entries.length}</span></button>)}</div>
    <div className="change-filters">
      <div className="field"><label htmlFor="change-text">Class, function or argument</label>
        <input id="change-text" className="input" type="search" placeholder="KMeans" value={text} maxLength={120}
          autoComplete="off" spellCheck={false} onChange={(event) => filter({ text: event.target.value })} /></div>
      <div className="field"><label htmlFor="change-family">Family</label>
        <select id="change-family" className="input" value={family}
          onChange={(event) => filter({ family: event.target.value })}>
          <option value="">All families of related changes</option>
          {families.map((name) => <option key={name} value={name}>{familyName(name)}</option>)}
        </select></div>
      <button type="button" className="button" onClick={() => filter(start)}>Reset</button>
    </div>
    <div className="change-note"><p>{group.note}</p>
      <p className="change-count" role="status">{found.length} of {catalog.entries.length} changes</p></div>
    <List entries={found.slice(0, rows)} runs={catalog.runs} silent={silent} first={FIRST_OPEN}>
      {/* The words about the whole list are only true when no other tab has a hit. */}
      {!found.length && <div className="change-none">{elsewhere ? <>
        <p>Nothing under “{group.name}”, but the whole list has {plural(elsewhere, 'hit')}.</p>
        <button type="button" className="text-button"
          onClick={() => reveal({ tab: 'all', rows: FIRST_ROWS }, catalog.entries.find(matches)!.id)}>
          Search all changes</button>
      </> : <p>Nothing listed under that name. The list is not complete, so this does not mean that nothing
        changed.</p>}</div>}
    </List>
    {found.length > rows && <button type="button" className="button change-next"
      onClick={() => reveal({ rows: rows + MORE_ROWS }, found[rows].id)}>Show more</button>}
  </>
}

export function ChangesView({ visit }: { visit: Visit }) {
  const { state, retry } = useStatic('catalog.json', readCatalog)
  return <Page name="changes" visit={visit} state={state} retry={retry} title="What changed from 1.3.2 to 1.8.0"
    intro={'Tested means both versions ran the same task here and the results were compared. ' +
      'Documentation only means the text says so and nobody has run it here.'}
    side={(catalog) => {
      const equal = catalog && catalog.entries.filter((entry) => isEqual(entry.verdict)).length
      return <Summary title={catalog ? `${catalog.counts.entries} changes by evidence` : 'Changes by evidence'} items={[
        { count: catalog && catalog.counts.verified - equal!, tone: 'orange',
          label: 'tested, and the result differed or the call failed' },
        { count: equal, label: 'tested, no difference beyond chance', tone: 'blue' },
        { count: catalog && catalog.counts.documented_only, label: 'documentation only', tone: 'grey' },
      ]} />
    }}>
    {(catalog) => {
      const groups = groupsOf(catalog)
      const silent = new Set(groups[0].entries.map((entry) => entry.id))
      const { item } = visit
      if (!item || item === 'silent') return <div className="wrap change-page">
        <Browser key={item} catalog={catalog} groups={groups} silent={silent} /></div>
      // The address can also name a saved run. Then the change that it belongs to is shown.
      const entry = catalog.entries.find(({ id }) => id === item) ??
        catalog.entries.find(({ run_ids }) => run_ids.includes(item))
      return <div className="wrap change-page">
        <h2 className="sr-only">One change</h2>
        <a className="button" href={address('changes')}>Show all changes</a>
        {entry ? <List key={item} entries={[entry]} runs={catalog.runs} silent={silent} first={entry.id} linked />
          : <div className="change-list change-none"><p>This link names a change that is not in the list.</p></div>}
      </div>
    }}
  </Page>
}
