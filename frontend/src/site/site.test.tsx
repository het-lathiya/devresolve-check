import { webcrypto } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import App from '../App'
import { createApiClient } from '../api/client'
import { VIEWS, readPlace } from '../views'
import { parts, readCatalog, readPart } from './data'
import type { AgentExample, Catalog, Entry, PublicCode, Trace } from './data'
import { TraceView } from './HowView'
import { forgetFiles } from './useStatic'
import { against, cellText, decimal, isSilent, methods, numberWord, plural } from './words'

// The numbers of these files change with every rebuild, so every expectation is read from the file.
const read = (name: string) => JSON.parse(readFileSync(`public/data/${name}`, 'utf8'))
const site = read('site.json')
const catalog: Catalog = read('catalog.json')
// The first row with numbers, wherever a rebuild puts it.
const measured = (value: typeof site) => value.tables[0].rows.find((row: { run_id: string | null }) => row.run_id)
const copy = <T,>(value: T): T => structuredClone(value)

type Answer = unknown | (() => Promise<Response>)
/** Open one address while the API is unreachable. The files answer unless a test replaces them. */
function open(hash: string, files: Record<string, Answer> = {}) {
  const asked: string[] = []
  const known: Record<string, Answer> = { 'site.json': site, 'catalog.json': catalog, ...files }
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL) => {
    const name = String(input).split('/').at(-1)!
    asked.push(name)
    const answer = known[name]
    return typeof answer === 'function' ? answer() : new Response(JSON.stringify(answer), { headers: { 'content-type': 'application/json' } })
  }))
  window.history.replaceState(null, '', `/${hash}`)
  const down = vi.fn(async () => { throw new TypeError('Failed to fetch') })
  const view = render(<App client={createApiClient('http://api.test', { fetcher: down })} />)
  return { asked, down, view }
}
const main = () => document.querySelector<HTMLElement>('main:not([hidden])')!
const heading = (name: string | RegExp, level = 1) => screen.findByRole('heading', { name, level })
// Searching the menu alone, because a search by role over the large tables is slow.
const menu = () => within(screen.getByRole('navigation', { name: 'Main' }))
/** The start page has its data when it shows its figures. */
const figures = () => waitFor(() => expect(main().querySelectorAll('.figures .figure strong')).toHaveLength(4))
/** The outermost closed part of a page is opened as a visitor does it. */
const unfold = (details: HTMLDetailsElement) => { details.open = true; fireEvent(details, new Event('toggle')) }

beforeEach(() => { forgetFiles(); window.scrollTo = vi.fn() as typeof window.scrollTo; return () => vi.unstubAllGlobals() })

describe('Addresses', () => {
  it('knows every view, one item in a view, and leaves other fragments alone', () => {
    for (const { view } of VIEWS) expect(readPlace(`#${view}`)).toEqual({ view, item: null })
    expect(readPlace('#changes/some-change')).toEqual({ view: 'changes', item: 'some-change' })
    for (const other of ['', '#source-1', '#report', '#nothing', '#changes/', '#changes/<b>', '#results/a/b']) expect(readPlace(other)).toBeNull()
  })

  it('opens the first screen without a hash and gives each view its title', async () => {
    open('')
    await heading('Your upgrade ran fine. Your results changed.')
    expect(document.title).toBe(VIEWS[0].title)
    expect(new Set(VIEWS.map((item) => item.title)).size).toBe(VIEWS.length)
  })

  it('follows a link, moves the focus to the new heading and keeps a written report', async () => {
    open('#debugger')
    fireEvent.change(screen.getByLabelText('What happened?'), { target: { value: 'my report' } })
    fireEvent.click(menu().getByRole('link', { name: 'Results' }))
    await waitFor(() => expect(main().querySelector('h1')).toHaveFocus())
    expect(main().querySelector('h1')).toHaveAccessibleName('Every result, including the losses')
    expect(document.title).toBe('Results | DevResolve')
    expect(menu().getByRole('link', { name: 'Results' })).toHaveAttribute('aria-current', 'page')
    fireEvent.click(within(document.querySelector<HTMLElement>('.site-header')!).getByRole('link', { name: 'Open debugger' }))
    await waitFor(() => expect(screen.getByLabelText('What happened?')).toBeVisible())
    expect(screen.getByLabelText('What happened?')).toHaveValue('my report')
    expect(window.location.hash).toBe('#debugger')
  })

  it('stays in the debugger when a link inside a result changes the fragment', async () => {
    open('#debugger')
    window.location.hash = '#source-1'
    await new Promise((resolve) => { setTimeout(resolve, 30) })
    expect(screen.getByLabelText('What happened?')).toBeVisible()
  })

  it('has a skip link that reaches the content and keeps the address', async () => {
    open('#check')
    fireEvent.click(screen.getByRole('link', { name: 'Skip to content' }))
    expect(await heading('Sample checks')).toHaveFocus()
    expect(window.location.hash).toBe('#check')
  })
})

describe('Start page', () => {
  const press = (name: string) => fireEvent.click(screen.getByRole('button', { name }))

  it('shows the three calls, their means and the honest limits, all from the file', async () => {
    open('')
    await figures()
    const { prior, target, repaired, seeds, random_state, repair, data } = site.headline
    const details = screen.getByText('The numbers and the saved runs behind this chart').closest('details')!
    expect(details).not.toHaveAttribute('open')
    const rows = details.querySelectorAll('li')
    for (const [index, side] of [prior, target, repaired].entries()) {
      expect(rows[index]).toHaveTextContent(`${side.version} ${side.code}: inertia ${decimal(side.value)}`)
      expect(rows[index]).toHaveTextContent(`${decimal(side.mean)} on average over all ${seeds} starts`)
      expect(side.code).toContain(`random_state=${random_state}`)
    }
    expect(repaired.code).toContain(repair)
    expect(main()).toHaveTextContent(data)
    expect(main().textContent!.includes('Version 1.8.0 shows no error and no warning.')).toBe(!target.error && !target.warnings.length)
    for (const name of prior.warnings) expect(main()).toHaveTextContent(`Version 1.3.2 had announced it in a ${name}`)
    for (const id of new Set([prior.run_id, target.run_id, repaired.run_id])) expect(details).toHaveTextContent(id as string)
    expect(main()).toHaveTextContent('One example does not say how much your own results change')
    expect(main()).toHaveTextContent('Your data can behave differently')
    expect(main()).toHaveTextContent('development cases written inside the project. There is no independent score yet')
  })

  it('does not call the change worse or the repair complete when the data says otherwise', async () => {
    const other = copy(site)
    const { prior, target, repaired, seeds, repair } = other.headline
    target.values = prior.values.map((value: number) => value - 5)
    repaired.values = prior.values.map((value: number, index: number) => index ? value : value + 1)
    for (const side of [target, repaired]) side.value = side.values[0]
    Object.assign(other.headline, { worse: 0, better: seeds, equal_after_repair: seeds - 1 })
    open('', { 'site.json': other })
    await figures()
    const side = main().querySelector('.runs-side')!
    expect(side).toHaveTextContent(`0 of ${seeds}`)
    expect(side).toHaveTextContent(`${seeds} got better.`)
    expect(side).not.toHaveTextContent('None got better')
    for (const image of screen.getAllByRole('img')) expect(image).toHaveAccessibleName(new RegExp(`0 starts got worse and ${seeds} got better`))
    press(`Add ${repair}`)
    expect(side).toHaveTextContent(`${seeds - 1} of ${seeds}`)
    for (const image of screen.getAllByRole('img')) expect(image).toHaveAccessibleName(new RegExp(`${seeds - 1} of ${seeds} results`))
    expect(main()).not.toHaveTextContent(/old results? (?:comes? back|is back)/i)
  })

  it('says it when a call of the example gives an error or has no saved run', async () => {
    const other = copy(site)
    other.headline.target.error = true
    Object.assign(other.start_check.calls[0], { run_ids: [], status: 'documented' })
    open('', { 'site.json': other })
    await figures()
    expect(main()).toHaveTextContent('Version 1.8.0 stops with an error')
    expect(main()).not.toHaveTextContent('no error and no warning')
    expect(main().querySelector('.window-answer')).toHaveTextContent('Documented only')
    expect(main().querySelector('.window-answer')).toHaveTextContent('No saved run stands behind it')
  })

  it('says how many public projects have such a call, and that this is no measured change', async () => {
    const other = copy(site)
    for (const file of [site, other]) {
      const silent = file.public_code.rows.find((row: { count: string }) => row.count === 'silent')
      if (file === other) silent.projects_in_other_code -= 3
      forgetFiles()
      const { view } = open('', { 'site.json': file })
      await figures()
      const { numerator, denominator } = silent.of_drawn
      const part = main().querySelector('.public-projects')!
      expect(part).toHaveTextContent(`${numerator} of ${denominator} public projects that we looked at have a call that meets the condition of a tested silent change.`)
      expect(part).toHaveTextContent(`In ${numerator - silent.projects_in_other_code} of the ${numerator} the call is only in tests, examples or documentation. The projects have a scikit-learn topic and are not typical code. We did not run them, so we do not know whether a result changes.`)
      expect(part.querySelector('a')).toHaveAttribute('href', `#results/${file.public_code.id}`)
      view.unmount()
    }
  })

  it('asks for the small file only', async () => {
    const { asked } = open('')
    await figures()
    expect(asked).toEqual(['site.json'])
  })
})

describe('Sample checks', () => {
  it('shows every sample with its code, answer, command and evidence', async () => {
    open('#check')
    // One search by role for all links: a search for each sample takes most of the time limit on a slow computer.
    const links = within(await screen.findByRole('navigation', { name: 'Sample edits' })).getAllByRole('link')
    expect(links).toHaveLength(site.examples.length)
    // Without an address the page explains an edit that changed its result.
    const first = site.examples.findIndex((item: { status: string; before: string; after: string }) => item.status === 'changed' && item.before !== item.after)
    expect(links.findIndex((link) => link.getAttribute('aria-current') === 'true')).toBe(first)
    for (const [index, item] of site.examples.entries()) {
      expect(links[index]).toHaveTextContent(item.title)
      fireEvent.click(links[index])
      await waitFor(() => expect(document.getElementById(`check-${item.id}`)).toHaveFocus())
      const title = document.getElementById(`check-${item.id}`)!
      expect(title).toHaveTextContent(item.title)
      expect(links[index]).toHaveAttribute('aria-current', 'true')
      const detail = title.closest('article')!
      const code = (name: string) => within(detail).getByLabelText(name).textContent!.replace(/\n$/, '')
      expect(code('Before, 1.3.2')).toBe(item.before.replace(/\n$/, ''))
      expect(code('After, 1.8.0')).toBe(item.after.replace(/\n$/, ''))
      expect(detail).toHaveTextContent(item.detail)
      expect(screen.getByLabelText('Command').textContent).toBe(item.command.join(' '))
      expect(detail).toHaveTextContent(`Exit code: ${item.exit_code}`)
      expect(detail).toHaveTextContent(`Saved runs behind it: ${item.run_ids.length}`)
      expect(detail).not.toHaveTextContent('nothing recorded')
      // Without a setting on either side there is nothing to compare, so both lines are left out.
      const noted = item.settings_before.length + item.settings_after.length > 0
      expect(within(detail).queryAllByText(/^Setting (before|after)$/)).toHaveLength(noted ? 2 : 0)
      expect(main()).toHaveTextContent('These are saved samples, and this page checks no code')
      expect(main()).toHaveTextContent('Anyone can read its code. The link stands at the bottom of this page.')
      expect(within(screen.getByRole('contentinfo')).getByRole('link', { name: 'Code' })).toHaveAttribute('href', 'https://github.com/het-lathiya/devresolve-check')
      expect(/Two groupings count as equal/.test(detail.textContent!)).toBe(item.status === 'preserved')
      const saved = detail.querySelector('details')
      expect(saved?.querySelectorAll('li').length ?? 0).toBe(item.run_ids.length)
      if (saved) unfold(saved)
      for (const id of item.run_ids) expect(within(detail).getByText(id)).toBeVisible()
      const changes = [...detail.querySelectorAll('.check-numbers a')].map((link) => link.getAttribute('href'))
      expect(changes).toEqual(item.entry_ids.map((id: string) => `#changes/${id}`))
      if (!item.run_ids.length) expect(detail).toHaveTextContent('No saved run covers this edit')
    }
  })
})

describe('Changes', () => {
  const count = async (wanted: number) => {
    await waitFor(() => expect(main().querySelector('.change-count')).toHaveTextContent(new RegExp(`^${wanted} of ${catalog.entries.length} changes$`)))
    expect(main().querySelector('.change-count')).toHaveAttribute('role', 'status')
  }
  // Not by their role: such a search takes a second in a list this long, and a whole test has five.
  const button = (kind: string, name: string) => {
    const found = [...main().querySelectorAll<HTMLElement>(`button${kind}`)].filter((item) => item.textContent === name)
    expect(found).toHaveLength(1)
    return found[0]
  }
  const tab = (name: string, wanted: number) => button('.change-tab', `${name} ${wanted}`)
  const reset = () => fireEvent.click(button('.button', 'Reset'))
  const rows = () => [...main().querySelectorAll('li.change')]
  const toggle = (row: Element) => row.querySelector<HTMLElement>('h3 button')!
  /** All rows in one step, because each step draws the whole list again. */
  const unfoldRows = () => act(() => { for (const row of rows()) if (toggle(row).getAttribute('aria-expanded') === 'false') toggle(row).click() })
  /** The change that a row stands for. */
  const entryOf = (row: Element) => catalog.entries.find((entry) => toggle(row).id === `changes-${entry.id}`)!
  type Side = { outcome: string; warnings: unknown[] }
  type SavedRun = { verdict: string; prior_inputs: unknown; target_inputs: unknown; prior_result: Side; target_result: Side }
  /** The same call on both sides, both give a value, 1.8.0 prints nothing, and the results differ. */
  const provesSilence = (id: string) => {
    const run: SavedRun = JSON.parse(readFileSync(`../data/catalog/runs/${id}.json`, 'utf8'))
    return JSON.stringify(run.prior_inputs) === JSON.stringify(run.target_inputs) && run.prior_result.outcome === 'value' &&
      run.target_result.outcome === 'value' && !run.target_result.warnings.length && ['changed_default', 'behaviour_change'].includes(run.verdict)
  }
  const silent = catalog.entries.filter((entry) => isSilent(entry, catalog.entries))

  it('calls exactly those changes silent that a saved run proves', () => {
    expect(silent.length).toBeGreaterThan(0)
    expect(silent.map((entry) => entry.id)).toEqual(catalog.entries.filter((entry) => entry.run_ids.some(provesSilence)).map((entry) => entry.id))
    expect(silent.map((entry) => entry.id)).toContain(site.headline.entry_id)
  })

  it('does not call a change silent without a run, with an error or beside a warning', () => {
    const [entry] = silent
    const alone = (change: Partial<Entry>) => isSilent({ ...entry, ...change }, [{ ...entry, ...change }])
    expect(alone({})).toBe(true)
    expect(alone({ status: 'documented only', verdict: 'not_tested', run_ids: [] })).toBe(false)
    for (const verdict of ['breaks', 'warns', 'unresolved', 'same_on_tested_inputs', 'within_random_variation'] as const) expect(alone({ verdict })).toBe(false)
    expect(alone({ old_behaviour: 'Raises a ValueError.' })).toBe(false)
    expect(alone({ new_behaviour: 'Still accepted with a warning.' })).toBe(false)
    expect(isSilent(entry, [entry, { ...entry, id: 'other', new_behaviour: 'It also gives a warning.' }])).toBe(false)
  })

  it('opens on the silent changes, filters them, and has them under their own address', async () => {
    const { view } = open('#changes')
    await count(silent.length)
    expect(tab('Silent', silent.length)).toHaveAttribute('aria-pressed', 'true')
    expect(main()).toHaveTextContent(/still runs on 1\.8\.0 with no error or warning, but a saved run gave another result/)
    const more = main().querySelector('button.change-next')
    if (more) fireEvent.click(more)
    expect(rows().map(entryOf)).toEqual(silent)
    unfoldRows()
    for (const row of rows()) expect(row).toHaveTextContent('Silent: 1.8.0 gives no error and no warning.')
    fireEvent.change(screen.getByLabelText('Family'), { target: { value: silent[0].family } })
    await count(silent.filter((entry) => entry.family === silent[0].family).length)
    // A change that nobody has run here is never among them.
    const untested = catalog.entries.find((entry) => entry.status !== 'verified' && !silent.some((other) => other.symbol === entry.symbol))!
    fireEvent.change(screen.getByLabelText('Family'), { target: { value: '' } })
    fireEvent.change(screen.getByLabelText('Class, function or argument'), { target: { value: untested.id } })
    await count(0)
    expect(main()).not.toHaveTextContent('Nothing listed under that name')
    fireEvent.click(button('', 'Search all changes'))
    await waitFor(() => expect(rows().map(entryOf)).toContain(untested))
    reset()
    await count(silent.length)
    expect(screen.getByLabelText('Class, function or argument')).toHaveValue('')
    expect(tab('Silent', silent.length)).toHaveAttribute('aria-pressed', 'true')
    view.unmount()
    open('#changes/silent')
    await count(silent.length)
    await waitFor(() => expect(document.getElementById('changes-silent')).toHaveFocus())
    expect(document.getElementById('changes-silent')).toBe(tab('Silent', silent.length))
    expect(tab('Silent', silent.length)).toHaveAttribute('aria-pressed', 'true')
  })

  it('shows the counts of the file and filters by name, family and status', async () => {
    const { asked } = open('#changes')
    await count(silent.length)
    expect(asked).toEqual(['catalog.json'])
    const { entries, verified, documented_only, runs } = catalog.counts
    // A verified entry can also say that nothing changed, so the total must not read like a count of differences.
    const none = catalog.entries.filter((entry) => /^(same|within)_/.test(String(entry.verdict)) && entry.status === 'verified').length
    expect(none).toBeGreaterThan(0)
    const card = main().querySelector('.summary')!
    expect(card).toHaveTextContent(`${entries} changes`)
    expect([...card.querySelectorAll('li strong')].map((item) => Number(item.textContent))).toEqual([verified - none, none, documented_only])
    const groups = { 'Old call fails': catalog.entries.filter((entry) => entry.verdict === 'breaks').length, Tested: verified, 'Documentation only': documented_only, All: entries }
    for (const [name, wanted] of Object.entries(groups)) {
      fireEvent.click(tab(name, wanted))
      await count(wanted)
      expect(main().querySelectorAll('.change-tab[aria-pressed=true]')).toHaveLength(1)
    }
    fireEvent.click(tab('Tested', verified))
    expect(main()).toHaveTextContent(`Of ${verified} tested changes, ${verified - none} gave a difference and ${none} gave none`)
    expect(main()).toHaveTextContent(`${runs} saved runs`)
    const { family } = catalog.entries.find((entry) => entry.status === 'verified')!
    fireEvent.change(screen.getByLabelText('Family'), { target: { value: family } })
    await count(catalog.entries.filter((entry) => entry.family === family && entry.status === 'verified').length)
    reset()
    fireEvent.click(tab('All', entries))
    fireEvent.change(screen.getByLabelText('Class, function or argument'), { target: { value: 'KMEANS n_init' } })
    await waitFor(() => { for (const row of rows()) expect(row.querySelector('h3')!.textContent).toMatch(/k_?means.*n_init/i) })
    expect(rows().length).toBeGreaterThan(0)
    fireEvent.change(screen.getByLabelText('Class, function or argument'), { target: { value: 'no such name (.*' } })
    await count(0)
    expect(main()).toHaveTextContent('Nothing listed under that name. The list is not complete, so this does not mean that nothing changed.')
  })

  it('reaches every change with "Show more", each with its evidence', async () => {
    open('#changes')
    await count(silent.length)
    fireEvent.click(tab('All', catalog.entries.length))
    await count(catalog.entries.length)
    for (;;) {
      const shown = rows().length
      const more = main().querySelector('button.change-next')
      if (!more) break
      expect(more).toHaveTextContent(/^Show more$/)
      fireEvent.click(more)
      expect(toggle(rows()[shown])).toHaveFocus()
    }
    expect(rows().map((row) => entryOf(row).id)).toEqual(catalog.entries.map((entry) => entry.id))
    unfoldRows()
    for (const row of rows()) {
      const entry = entryOf(row)
      expect(row.querySelector('h3')).toHaveTextContent(entry.status === 'verified' ? plural(entry.run_ids.length, 'saved run') : 'documentation')
      expect(row).toHaveTextContent(entry.new_behaviour)
      expect(row.textContent!.includes('Not tested here')).toBe(entry.status !== 'verified')
      for (const id of entry.run_ids) expect(row).toHaveTextContent(id)
      expect([...row.querySelectorAll('a')].map((link) => link.getAttribute('href'))).toEqual(entry.evidence.flatMap((item) => item.url ?? []))
    }
  }, 60_000)

  it('opens one change from its address and says when it does not exist', async () => {
    const { view } = open(`#changes/${site.headline.entry_id}`)
    await waitFor(() => expect(document.getElementById(`changes-${site.headline.entry_id}`)).toHaveFocus())
    expect(rows()).toHaveLength(1)
    expect(toggle(rows()[0])).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByRole('link', { name: 'Show all changes' })).toHaveAttribute('href', '#changes')
    view.unmount()
    // The sample checks name their saved runs. Such an address leads to the change behind the run.
    const [run] = site.examples.flatMap((item: { run_ids: string[] }) => item.run_ids)
    const other = open(`#changes/${run}`)
    await waitFor(() => expect(document.getElementById(`changes-${run}`)).toHaveFocus())
    expect(entryOf(rows()[0]).run_ids).toContain(run)
    other.view.unmount()
    open('#changes/unknown-change')
    await screen.findByText('This link names a change that is not in the list.')
    expect(rows()).toHaveLength(0)
  })
})

describe('Results', () => {
  type Row = { system: string; label: string; role: string; run_id: string | null; cells: { metric: string; kind: string; numerator: number; denominator: number }[] }
  type Table = { id: string; title: string; short: string; question: string; note: string; columns: { metric: string }[]; rows: Row[] }
  const tables: Table[] = site.tables
  const runsOf = (table: Table) => [...new Set(table.rows.flatMap((row) => row.run_id ?? []))]
  /** Choose a study and get its section. Its details stay closed. */
  const study = async (table: Table) => {
    await heading('Every result, including the losses')
    fireEvent.click(within(await screen.findByRole('navigation', { name: 'Studies' })).getByRole('link', { name: table.title }))
    await waitFor(() => expect(document.getElementById(`results-${table.id}`)).toHaveFocus())
    expect(main().querySelectorAll('section.study')).toHaveLength(1)
    return main().querySelector<HTMLElement>('section.study')!
  }
  const linesOf = (section: HTMLElement, name: string) => [...section.querySelectorAll(`table[aria-label="${name}"] tbody tr`)]

  // One test for each study, so that more studies do not bring one test to its limit of time.
  it.each(tables.map((table) => [table.title, table] as const))('shows every number of the study "%s" with a link to its run', async (_, table) => {
    open('#results')
    const section = await study(table)
    expect(document.getElementById(`results-${table.id}`)).toHaveTextContent(table.short)
    expect(section).toHaveTextContent(table.question)
    expect(section).toHaveTextContent(table.note)
    expect(section).toHaveTextContent(`There is no independent score yet. ${runsOf(table).some((id) => !site.runs[id].cases)
      ? 'The notes are those of scikit-learn. One person labelled them inside this project, and nobody else has checked the labels'
      : 'The rules and the cases come from the same project, and nobody outside it has checked them'}`)
    expect(section).toHaveTextContent('development cases')
    const [rows, first] = [linesOf(section, `${table.title}, all numbers`), linesOf(section, table.title)]
    expect(rows).toHaveLength(table.rows.length)
    expect(first).toHaveLength(table.rows.length)
    for (const [index, row] of table.rows.entries()) {
      expect(rows[index]).toHaveTextContent(row.label)
      expect(first[index]).toHaveTextContent(row.label)
      if (row.role === 'not measured') {
        expect(rows[index]).toHaveTextContent('Not measured. There is no number to show.')
        expect(first[index].querySelectorAll('td')[0]).toHaveTextContent('not measured')
        continue
      }
      const links = rows[index].querySelectorAll('a')
      expect(links).toHaveLength(table.columns.length)
      for (const [position, column] of table.columns.entries()) {
        const cell = row.cells.find((value) => value.metric === column.metric)!
        expect(links[position].querySelector('strong')!.textContent).toBe(cell.kind === 'share' ? `${cell.numerator}/${cell.denominator}`
          : (cell.numerator / cell.denominator).toFixed(3))
        expect(links[position]).toHaveAttribute('href', `#results/${row.run_id}`)
      }
    }
    for (const id of runsOf(table)) {
      const run = site.runs[id]
      const card = document.getElementById(`results-${id}`)!.closest('li')!
      expect(card).toHaveClass('run-card')
      // A run on private labels saves totals only, and then the card says that nobody else can count them again.
      expect(card).toHaveTextContent(run.cases ? `Cases${run.cases} from ${run.data_name}` : `CasesOnly totals of ${run.data_name}. The labels are private`)
      expect(card).toHaveTextContent(run.command.join(' '))
    }
  })

  it('shows the saved questions of the agent step by step, the lost one closed', async () => {
    open('#results/agent-questions')
    const section = (await screen.findByRole('table', { name: 'Ask a model with documents and tools' })).closest('section')!
    const lists = [...section.querySelectorAll('.agent-steps')]
    expect(lists).toHaveLength(site.agent.length)
    for (const [index, example] of (site.agent as AgentExample[]).entries()) {
      const list = lists[index]
      expect(list.querySelector('pre')!.textContent).toBe(example.code)
      for (const { query, quotes } of example.searches) for (const part of [query, ...quotes.map((quote) => quote.text)]) expect(list).toHaveTextContent(part.replace(/\s+/g, ' '))
      for (const { rows } of example.runs) for (const row of rows) for (const part of [row.prior, row.target]) expect(list).toHaveTextContent(part)
      expect(list).toHaveTextContent(`Answer: ${example.verdict}`)
      expect(list).toHaveTextContent(example.right ? 'This is the right answer.' : `The right answer is: ${example.right_answer}.`)
      expect(list.parentElement).toHaveTextContent('Saved during the test, not live.')
    }
    expect(section.querySelector('#agent-failure')).not.toHaveAttribute('open')
  })

  it('has every run of the file in one of the studies', () => {
    expect([...new Set(tables.flatMap(runsOf))].sort()).toEqual(Object.keys(site.runs).sort())
  })

  it('shows the count in public projects with its interval and its source', async () => {
    const study: PublicCode = site.public_code
    open(`#results/${study.id}`)
    await waitFor(() => expect(document.getElementById(`results-${study.id}`)).toHaveFocus())
    expect(document.querySelector('.results-count')).toHaveTextContent(new RegExp(`^${numberWord(tables.length + 1)}$`, 'i'))
    expect(screen.getByRole('link', { name: study.title })).toHaveAttribute('aria-current', 'true')
    const section = main().querySelector<HTMLElement>('section.study')!
    for (const part of [study.short, study.question, study.note, study.file, 'not that it did', 'no independent check']) expect(section).toHaveTextContent(part)
    const lines = linesOf(section, study.title)
    expect(lines).toHaveLength(study.rows.length)
    const range = ({ numerator, denominator, low, high }: PublicCode['rows'][number]['of_drawn']) =>
      `${numerator} of ${denominator}${decimal(low * 100, 0)}% to ${decimal(high * 100, 0)}%`
    for (const [index, row] of study.rows.entries()) expect(lines[index]).toHaveTextContent(
      [row.label, range(row.of_drawn), range(row.of_scikit_learn), `${row.calls}${row.calls_in_tests_or_examples} in tests`].join(''))
    const changes = linesOf(section, 'The most frequent changes')
    expect(changes.map((line) => line.querySelector('a')!.getAttribute('href'))).toEqual(study.top_changes.map(({ id }) => `#changes/${id}`))
    // Every named change is in the list, and it is called silent exactly where the page Changes calls it silent.
    for (const change of study.top_changes) expect(change.silent).toBe(isSilent(catalog.entries.find((entry) => entry.id === change.id)!, catalog.entries))
    expect(section).toHaveTextContent(`${study.reading.right} right, ${study.reading.wrong} wrong and ${study.reading.unclear} unclear`)
    expect(section).toHaveTextContent('did not repair them')
    expect(section).toHaveTextContent(`right ones is ${decimal(study.reading.low * 100, 0)}% to ${decimal(study.reading.high * 100, 0)}%`)
    expect(section).toHaveTextContent(`In at least ${study.reading.no_effect_at_least} of the ${study.reading.right} the reader saw that the change has no effect at that place`)
    for (const fault of study.checker_faults) expect(section).toHaveTextContent(`${fault.description} ${plural(fault.findings, 'finding')} in`)
    expect(section).toHaveTextContent(`${study.undecided.calls} calls in ${study.undecided.projects} projects stayed undecided`)
  })

  it('takes a number to its run and keeps the way back', async () => {
    const id = Object.keys(site.runs).at(-1)!
    open(`#results/${id}`)
    await waitFor(() => expect(document.getElementById(`results-${id}`)).toHaveFocus())
    expect(document.getElementById(`results-${id}`)!.closest('details')).toHaveAttribute('open')
    const table = tables.find((item) => runsOf(item).includes(id))!
    expect(document.getElementById(`results-${table.id}`)).toBeVisible()
    expect(screen.getByRole('link', { name: table.title })).toHaveAttribute('aria-current', 'true')
  })

  it('says when an address names nothing on this page', async () => {
    open('#results/unknown-run')
    await screen.findByText('This link names a study or a run that is not on this page.')
  })

  it('keeps the runs closed behind their number until a visitor asks for them', async () => {
    open('#results')
    const section = await study(tables[0])
    const list = section.querySelector<HTMLDetailsElement>('details.study-details')!
    expect(list.querySelector('summary')).toHaveTextContent('Details')
    expect(list).not.toHaveAttribute('open')
    expect(list).toHaveTextContent(`${plural(runsOf(tables[0]).length, 'run')} behind the numbers`)
    const row = measured(site)
    fireEvent.click(document.querySelector(`a[href="#results/${row.run_id}"]`)!)
    await waitFor(() => expect(document.getElementById(`results-${row.run_id}`)).toHaveFocus())
    expect(document.getElementById(`results-${row.run_id}`)!.closest('details')).toHaveAttribute('open')
  })

  it('puts the plain name of a method first and explains each once in a study', async () => {
    open('#results')
    const used = new Set<string>()
    for (const table of tables) {
      const section = await study(table)
      const rows = linesOf(section, `${table.title}, all numbers`)
      for (const [index, row] of table.rows.entries()) {
        const plain = methods[row.system]
        used.add(row.system)
        if (!plain) continue
        expect(rows[index].textContent!.startsWith(`${plain.name}${row.label}.`)).toBe(true)
        expect(section.textContent!.split(plain.help)).toHaveLength(2)
      }
    }
    for (const system of Object.keys(methods)) expect(used).toContain(system)
  })

  it('names losses as clearly as wins and compares only with a baseline', () => {
    const table = { ...site.tables[0], columns: [{ metric: 'wrong', label: 'Wrong', better: 'lower' }], rows: [
      { role: 'baseline', cells: [{ metric: 'wrong', kind: 'share', numerator: 5, denominator: 10 }] },
      { role: 'baseline', cells: [{ metric: 'wrong', kind: 'share', numerator: 2, denominator: 10 }] }] }
    const own = (numerator: number, denominator = 10) => ({ metric: 'wrong', kind: 'share' as const, numerator, denominator })
    expect([own(1), own(2), own(3), own(0, 0)].map((cell) => against(table, cell))).toEqual(['better', 'same', 'worse', null])
    expect(against({ ...table, columns: [{ metric: 'wrong', label: 'Wrong', better: 'higher' }] }, own(4))).toBe('worse')
    expect(against({ ...table, rows: [] }, own(1))).toBeNull()
    // 119/130 and 12/13 are both shown as 92%, so neither is called worse.
    expect(against({ ...table, rows: [{ ...table.rows[0], cells: [own(12, 13)] }] }, own(119, 130))).toBe('same')
    // A baseline that answers everything without looking always has full coverage, so that column is not compared.
    const answered = { metric: 'coverage', kind: 'share' as const, numerator: 47, denominator: 47 }
    expect(against({ ...table, columns: [{ metric: 'coverage', label: 'Decided', better: 'higher' }],
      rows: [{ ...table.rows[0], cells: [answered] }] }, { ...answered, numerator: 35 })).toBeNull()
    expect(cellText(own(0, 0))).toEqual({ main: '0/0', more: 'nothing to count' })
  })

  it('shows the numbers by family when the file has them', async () => {
    const other = copy(site)
    const row = measured(other)
    row.families = [{ family: 'test-family', cells: [{ metric: other.tables[0].columns[0].metric, kind: 'share', numerator: 1, denominator: 3 }] }]
    open('#results', { 'site.json': other })
    const section = (await heading(other.tables[0].short, 2)).closest('section')!
    unfold(section.querySelector<HTMLDetailsElement>('details.study-details')!)
    const name = `${other.tables[0].title}, by family`
    // The rows are drawn when the section is opened, so that a long page stays quick.
    expect(screen.queryByRole('table', { name, hidden: true })).toBeNull()
    unfold(within(section).getByText('The same numbers by family of changes').closest('details')!)
    const table = await within(section).findByRole('table', { name, hidden: true })
    expect(table).toHaveTextContent('test family')
    expect(within(table).getAllByRole('columnheader', { hidden: true })[0]).toHaveTextContent(/^Family, method$/)
    const names = within(table).getAllByRole('rowheader', { hidden: true }).map((cell) => cell.firstChild!.textContent)
    expect(names).toEqual([...names].sort())
    expect(table).toHaveTextContent('1/3')
    expect(table).toHaveTextContent('not counted')
  })
})

describe('How it works', () => {
  // TEST FIXTURE. Not a saved run: it exists only here, to test the view.
  const fixture: Trace = {
    system: 'test-fixture', system_type: 'deterministic', pair: 'test-pair', old_call: 'old_call(x)', new_call: 'new_call(x)',
    budget: 5, runs_used: 1, outcome: 'Fixture outcome.', command: ['fixture', 'command'],
    steps: [{ number: 1, action: 'look_up', input: null, verdict: null, note: 'Fixture look-up.' },
      { number: 2, action: 'try_input', input: { rows: 3, flag: true, name: 'a', parameters: { size: 0.5, none: null } }, verdict: 'behaviour_change', note: 'Fixture input.' },
      { number: 3, action: 'stop', input: null, verdict: null, note: 'Fixture stop.' }],
  }

  it('says plainly that there is no trace, or shows the saved one', async () => {
    open('#how', { 'site.json': { ...site, trace: null } })
    await screen.findByText('No search run has been saved for this page yet, so there is nothing to show here.')
  })

  it('shows the trace of the file as it is', async () => {
    open('#how')
    await heading('One real search, step by step', 2)
    expect(document.querySelectorAll('.trace-steps > li')).toHaveLength(site.trace?.steps.length ?? 0)
  })

  it('shows each step, the system type and the used runs', () => {
    render(<TraceView trace={readPart(parts.how, { ...site, trace: fixture }).trace!} />)
    const steps = document.querySelectorAll('.trace-steps > li')
    expect(steps).toHaveLength(3)
    for (const [index, step] of fixture.steps.entries()) expect(steps[index]).toHaveTextContent(step.note.slice(0, -1))
    expect(steps[1]).toHaveTextContent(/another result/i)
    expect(screen.getByText(/Fixed rules chose each step, not a language model/)).toBeVisible()
    expect(screen.getByText(/It used 1 of 5 allowed runs/)).toBeVisible()
    const details = screen.getByText('Details of this run').closest('details')!
    unfold(details)
    expect(details).toHaveTextContent("rows=3, flag=True, name='a', parameters=(size=0.5, none=None) gave: another result")
    for (const text of ['Fixed rules, no model', fixture.outcome, fixture.old_call, fixture.new_call, fixture.command.join(' ')]) expect(details).toHaveTextContent(text)
  })

  it('does not call a model fixed rules', () => {
    render(<TraceView trace={readPart(parts.how, { ...site, trace: { ...fixture, system_type: 'hosted_model' } }).trace!} />)
    expect(document.body).not.toHaveTextContent(/fixed rules/i)
    expect(document.body).toHaveTextContent('Model of an online service')
  })
})

describe('What a visitor can use', () => {
  // Requests that only a person with the private code can follow. "Both installed versions" and "downloaded" stay allowed.
  const requests = [/\b(?:download|clone|install|check out) (?:this|the|it|a copy|devresolve)\b/i, /\b(?:pip|npm|docker|git) (?:install|ci|run|build|clone)\b/i]
  const privateFile = /\b(?:docs|evals|data|reports|integrations|backend)\/[\w.-]+/
  const promise = /\b(?:available|public|published|released|coming) soon\b|\bwill be (?:available|public|published|released)\b/i
  const usable = () => {
    const text = main().textContent!
    for (const wrong of [...requests, privateFile, promise]) expect(text).not.toMatch(wrong)
    for (const link of main().querySelectorAll('a')) expect(link.getAttribute('href')).toMatch(/^(?:#|https:\/\/scikit-learn\.org\/1\.[38]\/)/)
  }

  it.each(VIEWS.map(({ view }) => view))('asks for nothing private in the view %s', async (view) => {
    vi.stubGlobal('crypto', webcrypto)
    open(`#${view}`, { 'migration-sample.json': read('../migration-sample.json') })
    if (view === 'lab') await screen.findByTestId('lab-finding-count')
    else if (view !== 'debugger') await waitFor(() => expect(main().querySelector('h2')).not.toBeNull())
    usable()
    for (const row of main().querySelectorAll('.lab-row, .window-call, .example-links a, nav[aria-label="Studies"] a')) {
      fireEvent.click(row)
      await waitFor(() => expect(row).toHaveAttribute(row.matches('button') ? 'aria-pressed' : 'aria-current', 'true'))
      usable()
    }
  })

  it('lists no change with such a text on a later page', () => {
    for (const { condition, old_behaviour, new_behaviour, action, evidence } of catalog.entries) {
      const text = [condition, old_behaviour, new_behaviour, action, ...evidence.map((item) => item.summary)].join('\n')
      for (const wrong of [...requests, privateFile, promise]) expect(text).not.toMatch(wrong)
    }
  })

  it.each([['check', 'Anyone can read its code'], ['how', 'this website uses none'], ['lab', 'It is not part of this website']])(
    'says in the view %s what a visitor can get', async (view, words) => {
      vi.stubGlobal('crypto', webcrypto)
      open(`#${view}`, { 'migration-sample.json': read('../migration-sample.json') })
      await waitFor(() => expect(main()).toHaveTextContent(words))
      expect(main()).not.toHaveTextContent(/not (?:yet )?pub/)
    })
})

describe('Missing and damaged files', () => {
  const html = async () => new Response('<!doctype html>', { headers: { 'content-type': 'text/html' } })
  it.each([
    ['a missing file', async () => new Response('', { status: 404 }), 'The data of this page is missing'],
    ['the page of the host instead of the file', html, 'The data of this page is missing'],
    ['no connection', async () => { throw new TypeError('Failed to fetch') }, 'The data of this page did not arrive'],
    ['a server error', async () => new Response('', { status: 500 }), 'The data of this page did not arrive'],
    ['half a file', async () => new Response('{"site_version": 1,'), 'The data of this page is damaged'],
    ['another version', { ...site, site_version: site.site_version + 1 }, 'The data of this page is damaged'],
  ] as const)('explains %s and works after a retry', async (_, answer, title) => {
    let broken = true
    open('', { 'site.json': async () => {
      if (!broken) return new Response(JSON.stringify(site))
      return typeof answer === 'function' ? answer() : new Response(JSON.stringify(answer))
    } })
    expect(await heading(title, 2)).toBeVisible()
    expect(main().querySelector('.figures, .window-call:not([inert] *), svg[role=img]')).toBeNull()
    expect(screen.getByRole('link', { name: 'Browse changes' })).toHaveAttribute('href', '#changes')
    broken = false
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await figures()
  })

  it('keeps the other views when one part is damaged', async () => {
    const other = copy(site)
    measured(other).cells[0].numerator = -1
    open('', { 'site.json': other })
    await figures()
    fireEvent.click(menu().getByRole('link', { name: 'Results' }))
    await heading('The data of this page is damaged', 2)
    fireEvent.click(menu().getByRole('link', { name: 'Sample checks' }))
    await waitFor(() => expect(main().querySelectorAll('nav.example-links a')).toHaveLength(site.examples.length))
    expect(main().querySelector('article h2')).toBeVisible()
  })

  it('refuses a catalog that contradicts itself', () => {
    expect(readCatalog(catalog).entries).toHaveLength(catalog.counts.entries)
    const wrong: ((value: Catalog) => void)[] = [
      (value) => { value.counts.verified += 1 },
      (value) => { value.entries.find((entry) => entry.status === 'verified')!.run_ids = [] },
      (value) => { delete (value.runs as Record<string, unknown>)[Object.keys(value.runs)[0]] },
      (value) => { value.entries[0].evidence[0].url = 'https://example.org/1.3/modules/generated/a.html' },
    ]
    for (const change of wrong) {
      const other = copy(catalog)
      change(other)
      expect(() => readCatalog(other)).toThrow('damaged')
    }
  })

  it('refuses a number without its run', () => {
    const other = copy(site)
    delete other.runs[measured(other).run_id]
    expect(() => readPart(parts.results, other)).toThrow('damaged')
  })
})
