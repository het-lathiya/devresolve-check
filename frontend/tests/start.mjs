// The numbers of the start page: each one equals its field in the data file, and none is typed into the page.
import assert from 'node:assert/strict'
import { PAGES, arrived, expect, publicFile, visit } from './support.mjs'

const [START] = PAGES
// Written out here and not imported, so that a change of the product words is noticed.
const WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve', 'thirteen']
const word = (value) => WORDS[value] ?? String(value)
const total = (module) => module.different + module.same + module.documented
const plain = (text) => text.replace(/\s+/g, ' ').trim()
const SHOWN = { changed: 'Changed', preserved: 'Preserved', undecided: 'Undecided', documented: 'Documented only' }

/** The same file with other numbers. It still agrees with itself, so the page accepts it. */
function changed(site) {
  const other = structuredClone(site)
  const { headline, changes, start_check: sample, wrong_fixes: fixes } = other

  changes.modules.forEach((module, index) => { module.different += index % 3 + 1; module.same += 2; module.documented += 3 + index })
  for (const part of ['different', 'same', 'documented']) changes[part] = changes.modules.reduce((sum, module) => sum + module[part], 0)
  changes.tested = changes.different + changes.same
  changes.entries = changes.tested + changes.documented
  for (const part of changes.seeds) { part.runs += 7; if (part.seeds) part.seeds += 3 }
  changes.runs = changes.seeds.reduce((sum, part) => sum + part.runs, 0)

  // Fewer starts, other values, some better ones, and a repaired call that does not always give the old result.
  const starts = 47
  for (const [side, shift] of [[headline.prior, 31], [headline.target, 45], [headline.repaired, 31]]) {
    side.values = side.values.slice(0, starts).map((value) => value + shift)
    side.code = side.code.replace('n_clusters=15', 'n_clusters=17').replace('random_state=0', 'random_state=4')
      .replace('n_init=10', 'n_init=9')
  }
  headline.target.values[5] = headline.prior.values[5] - 3
  headline.target.values[6] = headline.prior.values[6] - 2
  headline.repaired.values[7] += 1
  headline.repaired.values[8] += 1
  for (const side of [headline.prior, headline.target, headline.repaired]) {
    side.value = side.values[0]
    side.mean = side.values.reduce((sum, value) => sum + value, 0) / starts
  }
  const pairs = (one, test) => one.values.filter((value, index) => test(value, headline.prior.values[index])).length
  Object.assign(headline, { seeds: starts, points: 713, clusters: 17, random_state: 4, repair: 'n_init=9',
    worse: pairs(headline.target, (now, before) => now > before), better: pairs(headline.target, (now, before) => now < before),
    equal_after_repair: pairs(headline.repaired, (now, before) => now === before),
    signature: { parameter: 'n_init', prior: { default: "'nine'", tries: 9 }, target: { default: "'three'", tries: 3 } } })

  sample.after = sample.after.replace('n_clusters=15', 'n_clusters=17').replace('\n\n', '\n\n\n')
  sample.calls.forEach((call, index) => {
    call.line += 1
    call.old_code = call.old_code.replace('15', '17')
    call.reason = `Another reason, number ${801 + index}.`
    call.run_ids = call.run_ids.concat(headline.prior.run_id)
  })
  sample.calls[2].status = 'undecided'

  Object.assign(fixes, { cases: 67, decided: { numerator: 28, denominator: 59 } })
  fixes.rows.forEach((row, index) => { row.accepted = { numerator: [23, 11, 5][index] ?? 6, denominator: 23 } })
  const silent = other.public_code.rows.find((row) => row.count === 'silent')
  silent.projects_in_other_code = silent.of_drawn.numerator - 9
  other.examples = other.examples.slice(0, 5)
  other.lab_samples.forEach((item) => { item.line += 70 })
  return other
}

/** Every number that a visitor can see or hear, except those on the scale of the drawing. */
const numbersOf = (page) => page.evaluate(() => {
  const main = document.querySelector('main:not([hidden])')
  const visible = (item) => item.checkVisibility({ visibilityProperty: true })
  const texts = [...main.querySelectorAll('[aria-label]')].filter(visible).map((item) => item.getAttribute('aria-label'))
  const walker = document.createTreeWalker(main, NodeFilter.SHOW_TEXT)
  for (let text = walker.nextNode(); text; text = walker.nextNode()) {
    const onScale = text.parentElement.closest('svg') && /^\s*[\d.,]+\s*$/.test(text.data)
    if (!onScale && visible(text.parentElement)) texts.push(text.data)
  }
  return texts.flatMap((text) => (text.match(/\d+(?:[.,]\d+)*/g) ?? []).map((number) => ({ number, text: text.trim().slice(0, 90) })))
})

async function compare(page, site) {
  const { headline, changes, start_check: sample, wrong_fixes: fixes } = site
  const { prior, target, repaired, seeds } = headline
  const main = page.locator('main:visible')
  const text = async (locator) => plain(await locator.innerText())
  const holds = async (locator, ...parts) => {
    const found = await text(locator)
    for (const part of parts) assert.ok(found.includes(String(part)), `"${part}" is missing in "${found}"`)
  }

  await expect(main.getByRole('link', { name: `Browse ${changes.entries} changes`, exact: true })).toHaveAttribute('href', '#changes')
  await expect(page.locator('.figures .figure strong')).toHaveText([changes.entries, changes.tested, changes.runs, sample.lines_executed].map(String))

  // The window: every line of the file, and the answer of every judged call.
  const lines = sample.after.trimEnd().split('\n')
  const calls = page.locator('.window .window-call')
  await expect(calls).toHaveCount(sample.calls.length)
  // A phone has room for the judged calls only, as in the design.
  await holds(page.locator('.window'), sample.file, ...page.viewportSize().width > 860 ? lines.map(plain).filter(Boolean) : [])
  for (const [index, call] of sample.calls.entries()) {
    const button = calls.nth(index)
    await holds(button, call.line, plain(lines[call.line - 1]), SHOWN[call.status])
    await button.click()
    await expect(button).toHaveAttribute('aria-pressed', 'true')
    await expect(page.locator('.window [aria-pressed=true]')).toHaveCount(1)
    await holds(page.locator('.window-answer'), SHOWN[call.status], call.reason, call.old_code, `Saved runs behind it: ${call.run_ids.length}`)
  }
  for (const status of ['changed', 'preserved', 'undecided']) {
    await holds(page.locator('.window'), `${sample.calls.filter((call) => call.status === status).length} ${status}`)
  }

  // The drawing: the words, the text for a screen reader and the place of every dot.
  await holds(main, `Watch ${seeds} runs move`, `${headline.points} generated points`, `${headline.clusters} clusters`, `${seeds} starts`)
  const range = (side) => [Math.min(...side.values), Math.max(...side.values)].map(Math.round)
  const drawing = page.locator('main:visible svg[role=img]').filter({ visible: true })
  for (const [name, big, after, tries] of [['Not edited', headline.worse, target, headline.signature.target.tries],
    [`Add ${headline.repair}`, headline.equal_after_repair, repaired, headline.signature.prior.tries]]) {
    const button = page.getByRole('button', { name, exact: true })
    await button.click()
    await expect(button).toHaveAttribute('aria-pressed', 'true')
    await expect(page.locator('.runs-big')).toHaveText(`${big} of ${seeds}`)
    await holds(main, `${word(tries)}`)
    await expect(drawing).toHaveCount(1)
    const label = await drawing.getAttribute('aria-label')
    for (const number of [seeds, big, ...range(prior), ...after === target ? range(target) : []]) {
      assert.match(label, new RegExp(`\\b${number}\\b`), `"${number}" is missing in "${label}"`)
    }
    const { marks, dots } = await drawing.evaluate((svg) => ({
      marks: [...svg.querySelectorAll('text')].filter((item) => /^\d+$/.test(item.textContent)).map((item) => [Number(item.getAttribute('x')), Number(item.textContent)]),
      dots: [...svg.querySelectorAll('circle')].map((dot) => Number(dot.getAttribute('cx'))),
    }))
    // Dots that lie side by side stand in columns, so a dot may be half a column away from its value.
    const [[x, value], [endX, endValue]] = [marks[0], marks.at(-1)]
    const read = (place) => value + (place - x) / (endX - x) * (endValue - value)
    const wanted = [...prior.values, ...after.values]
    assert.equal(dots.length, wanted.length, `${name}: not one dot for each start`)
    const range50 = (endValue - value) * .015
    for (const [index, dot] of dots.entries()) {
      assert.ok(Math.abs(read(dot) - wanted[index]) <= range50, `${name}: dot ${index} stands at ${read(dot)}, its value is ${wanted[index]}`)
    }
  }
  const { better } = headline
  await page.getByRole('button', { name: 'Not edited', exact: true }).click()
  await holds(main, better ? `${word(better).replace(/^./, (letter) => letter.toUpperCase())} got better.` : 'None got better.')

  // The modules.
  const modules = page.locator('.module-map button')
  await expect(modules).toHaveCount(changes.modules.length)
  for (const [index, module] of changes.modules.entries()) {
    const button = modules.nth(index)
    await holds(button, `${module.name} ${total(module)}`)
    await button.click()
    await expect(button).toHaveAttribute('aria-pressed', 'true')
    await expect(page.locator('.module-detail').getByRole('heading')).toHaveText(module.name)
    await expect(page.locator('.module-detail li strong')).toHaveText([module.different, module.same, module.documented].map(String))
  }

  // Steps, tools and the wrong fixes.
  const { parameter, prior: old, target: next } = headline.signature
  await expect(page.locator('.steps > li')).toHaveCount(3)
  await holds(page.locator('.steps'), `${parameter}=${old.default}`, `${parameter}=${next.default}`,
    changes.seeds.map((part) => part.seeds).filter(Boolean).join(' or '))
  await expect(page.locator('.tool')).toHaveCount(4)
  await holds(page.locator('.tool').first(), `${word(site.examples.length).replace(/^./, (letter) => letter.toUpperCase())} small edits`)
  if (page.viewportSize().width > 860) for (const item of site.lab_samples) await holds(page.locator('.tool').last(), item.title, `${item.file}:${item.line}`)
  const { decided, cases, rows } = fixes
  await expect(page.locator('.wrong-fix')).toHaveCount(rows.length)
  for (const [index, { label, accepted }] of rows.entries()) {
    await holds(page.locator('.wrong-fix').nth(index), label, `${accepted.numerator} of ${accepted.denominator}`)
    const [bar, frame] = await page.locator('.wrong-fix').nth(index).locator('[aria-hidden=true]').first().evaluate((item) =>
      [item.firstElementChild, item].map((part) => part.getBoundingClientRect().width))
    assert.ok(Math.abs(bar / frame - accepted.numerator / accepted.denominator) < .02, `${label}: the bar shows another share`)
  }
  await holds(page.locator('.wrong-fixes'), `Out of ${rows[0].accepted.denominator} edits`, `decided ${decided.numerator} of ${decided.denominator} cases`,
    `left ${decided.denominator - decided.numerator} open`, `${cases} development cases`)

  // The count in public projects, and the way to its study.
  const silent = site.public_code.rows.find((row) => row.count === 'silent')
  const { numerator: hit, denominator: drawn } = silent.of_drawn
  const elsewhere = hit - silent.projects_in_other_code
  await holds(page.locator('.public-projects'), `${hit} of ${drawn} public projects that we looked at have a call that meets the condition of a tested silent change.`,
    `In ${elsewhere} of the ${hit} the call is only in tests, examples or documentation. The projects have a scikit-learn topic and are not typical code. We did not run them, so we do not know whether a result changes.`)
  await expect(page.locator('.public-projects a')).toHaveAttribute('href', `#results/${site.public_code.id}`)

  // Whatever number is left on the page must have one of these sources.
  const module = changes.modules.at(-1)
  const codes = [sample.after, ...sample.calls.flatMap((call) => [call.reason, call.old_code]), headline.repair, target.code, repaired.code,
    old.default, next.default]
  const known = new Set(['1.3.2', '1.8.0', ...['1', '2', '3'], ...lines.map((_, index) => String(index + 1)),
    ...codes.flatMap((code) => code.match(/\d+(?:[.,]\d+)*/g) ?? []),
    ...[changes.entries, changes.tested, changes.runs, sample.lines_executed, seeds, headline.worse, better, headline.equal_after_repair, headline.points,
      headline.clusters, ...range(prior), ...range(target), ...changes.modules.map(total), module.different, module.same, module.documented,
      ...changes.seeds.map((part) => part.seeds), ...site.lab_samples.map((item) => item.line), decided.numerator, decided.denominator,
      hit, drawn, elsewhere, decided.denominator - decided.numerator, cases, ...rows.flatMap(({ accepted }) => [accepted.numerator, accepted.denominator]),
      ...sample.calls.map((call) => call.run_ids.length), ...['changed', 'preserved', 'undecided', 'documented'].map((status) =>
        sample.calls.filter((call) => call.status === status).length)].map(String)])
  assert.deepEqual((await numbersOf(page)).filter(({ number }) => !known.has(number)), [], 'Numbers on the start page without a field in the data')
}

export function startJobs(browser) {
  return [1360, 390].flatMap((width) => ['saved', 'other'].map((kind) => [`numbers of the start page at ${width}px, ${kind} data`, async () => {
    const saved = await publicFile('data/site.json')
    const site = kind === 'saved' ? saved : changed(saved)
    await visit(browser, '', { width, prepare: (page) => kind === 'saved' ? null
      : page.route('**/data/site.json', (route) => route.fulfill({ json: site })) }, async (page) => {
      await arrived(page, START)
      await compare(page, site)
    })
    return `${kind === 'saved' ? '' : 'CONTROLLED '}numbers of the start page at ${width}px ${kind === 'saved' ? 'equal the data file' : 'follow another data file, none is typed'}`
  }]))
}
