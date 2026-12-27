// The pages that need no server: complete while it sleeps, usable with the keyboard, still, readable and never too wide.
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { API, FONTS, FRONTEND, PAGES, ROOT, WIDTHS, accessible, arrived, controlServer, drawn, expect, fits, heading, nameOf, publicFile, serverSays, shown,
  still, tabThrough, visit } from './support.mjs'

const [START] = PAGES
const pageAt = (hash) => PAGES.find((item) => item.hash === hash)
const main = 'main:not([hidden])'
const count = (page, wanted, all) => page.locator('.change-count').filter({ hasText: new RegExp(`^${wanted} of ${all} changes$`) })

/** Open everything on a page that a visitor can open. */
async function openAll(page) {
  await page.locator(`${main} details`).evaluateAll((all) => { for (const item of all) item.open = true })
  for (const row of (await page.locator('li.change button[aria-expanded=false]').all()).slice(0, 3)) await row.click()
  await page.locator(`${main} details`).evaluateAll((all) => { for (const item of all) item.open = true })
  await drawn(page)
}

/** Every saved view must work while nothing answers on the port of the API. */
export async function savedViewJobs(browser) {
  const site = await publicFile('data/site.json')
  const catalog = await publicFile('data/catalog.json')
  const all = catalog.entries.length
  const [first] = site.tables
  const run = first.rows.find((row) => row.run_id).run_id
  const [preserved] = site.examples.filter((item) => item.status === 'preserved')
  const views = [
    ...PAGES.map((item) => [item.hash, item.title, item.content]),
    [`#check/${site.examples.at(-1).id}`, 'Sample checks', (page) => page.locator(`#check-${site.examples.at(-1).id}`)],
    [`#check/${preserved.id}`, 'Sample checks', (page) => page.locator(`#check-${preserved.id}`)],
    [`#changes/${site.headline.entry_id}`, pageAt('#changes').title, (page) => page.getByRole('link', { name: 'Show all changes' })],
    ['#changes/silent', pageAt('#changes').title, (page) => page.locator('#changes-silent[aria-pressed=true]')],
    [`#results/${site.tables.at(-1).id}`, pageAt('#results').title, (page) => page.locator(`#results-${site.tables.at(-1).id}`)],
    [`#results/${site.public_code.id}`, pageAt('#results').title, (page) => page.locator(`#results-${site.public_code.id}`)],
    [`#results/${run}`, pageAt('#results').title, (page) => page.locator(`#results-${run}`)],
  ]
  const jobs = [1280, 360].flatMap((width) => views.map(([hash, title, content]) => [`${nameOf(hash)} at ${width}px without a backend`, () => {
    const answered = []
    return visit(browser, hash, { width, prepare: async (page) => {
      page.on('response', (response) => { if (response.url().startsWith(API)) answered.push(response.url()) })
      // A slow file shows whether its arrival moves anything.
      await page.route('**/data/*.json', async (route) => { await delay(400); await route.continue() })
    } }, async (page, { label }) => {
      await shown(page, heading(page, title), label)
      await shown(page, content(page), label)
      await delay(300)
      const moved = await still(page, label)
      await fits(page, label)
      assert.equal(await page.locator('main:visible').count(), 1)
      assert.equal(await page.locator('main:visible h1').count(), 1)
      await accessible(page, label)
      assert.deepEqual(answered, [], 'The API must not answer in this check')
      return `${label} without a backend: complete, axe 0 findings, layout shift ${moved.toFixed(4)}`
    })
  }]))

  // The jump to the named part and the new content once came in one picture. The browser counts that as a movement, but in some loads only,
  // because React runs an effect before or after the next picture, as it happens. Here always before, which is the harder case.
  // So the order can be checked in every load: the picture with the content comes first, and the jump after it.
  // The check asks for a frame of its own when the content appears. It reads no clock, because the time of the page can stand still while a picture is drawn.
  const watchJumps = (id) => {
    window.MessageChannel = class {
      port1 = { onmessage: null }
      port2 = { postMessage: () => queueMicrotask(() => this.port1.onmessage?.()) }
    }
    window.jumps = []
    let inFrame = false
    let there = false
    let pictured = false
    const request = window.requestAnimationFrame.bind(window)
    window.requestAnimationFrame = (call) => request((time) => {
      inFrame = true
      try { call(time) } finally { inFrame = false }
    })
    new MutationObserver(() => {
      if (there || !document.getElementById(id)) return
      there = true
      request(() => { pictured = true })
    }).observe(document, { childList: true, subtree: true })
    const jump = Element.prototype.scrollIntoView
    Element.prototype.scrollIntoView = function (...options) {
      window.jumps.push({ to: this.id, afterPicture: pictured && !inFrame })
      return jump.apply(this, options)
    }
  }
  for (const [hash, width] of [[`#check/${preserved.id}`, 360], [`#check/${preserved.id}`, 1280], ['#changes/silent', 360], ['#changes/silent', 1280]]) {
    const [, , content] = views.find((view) => view[0] === hash)
    jobs.push([`five loads of ${hash} at ${width}px`, async () => {
      for (let load = 1; load <= 5; load++) await visit(browser, hash, { width, prepare: async (page) => {
        await page.addInitScript(watchJumps, hash.slice(1).replace('/', '-'))
        await page.route('**/data/*.json', async (route) => { await delay(200); await route.continue() })
      } }, async (page, { label }) => {
        await shown(page, content(page), label)
        await delay(300)
        assert.deepEqual(await page.evaluate(() => window.jumps), [{ to: hash.slice(1).replace('/', '-'), afterPicture: true }],
          `${label}, load ${load}: the jump must come after the picture with the content`)
        await still(page, `${label}, load ${load}`)
      })
      return `five loads of ${hash} at ${width}px: nothing moves`
    }])
  }
  // Texts for screen readers inside the wide table once made the whole page wide.
  jobs.push(['address of a run on narrow screens', () => visit(browser, `#results/${run}`, {}, async (page, { label }) => {
    await shown(page, page.locator(`#results-${run}`), label)
    for (const width of [300, 320, 345, 360, 390, 520, 768]) {
      await page.setViewportSize({ width, height: 800 })
      await page.evaluate((bar) => { document.documentElement.style.scrollbarWidth = bar ? '' : 'none' }, width !== 300)
      await fits(page, `${label}, then ${width}px`)
    }
    return 'address of a run from 300 to 768 pixels: no sideways scrolling'
  })])

  // Long names without a space once made the box of the code wider than its place.
  jobs.push(['code of a sample at four widths', () => visit(browser, '#check/encoder-from-settings', {}, async (page, { label }) => {
    await shown(page, page.locator('#check-encoder-from-settings'), label)
    for (const width of [300, 390, 861, 1360]) {
      await page.setViewportSize({ width, height: 800 })
      const boxes = await page.locator('.check-code pre').evaluateAll((all) => all.map((box) => [box.scrollWidth, box.clientWidth]))
      assert.equal(boxes.length, 2)
      for (const [content, box] of boxes) assert.equal(content, box, `${label}, then ${width}px: the code is ${content}px wide in a box of ${box}px`)
    }
    return 'code of a sample at 300, 390, 861 and 1360 pixels: never wider than its box'
  })])
  jobs.push(['address of an unknown sample', async () => {
    const note = (page) => page.getByText('This link names a sample that is not on this page.', { exact: true })
    const title = (page) => page.locator('.check-answer h2')
    const usual = await visit(browser, '#check', {}, async (page) => {
      await arrived(page, pageAt('#check'))
      await expect(note(page)).toHaveCount(0)
      return title(page).innerText()
    })
    await visit(browser, '#check/zzz', {}, async (page, { label }) => {
      await shown(page, note(page), label)
      await expect(title(page)).toHaveText(usual, { useInnerText: true })
      const [over, sample] = [await note(page).boundingBox(), await page.locator('.check-answer').boundingBox()]
      assert.ok(over.y + over.height <= sample.y, 'The note must be above the sample')
      await accessible(page, label)
      await page.locator(`.example-links a[href="#check/${preserved.id}"]`).click()
      await shown(page, page.locator(`#check-${preserved.id}`), `${label}, then a known one`)
      await expect(note(page)).toHaveCount(0)
    })
    return 'address of an unknown sample: a note above the usual sample, and none for a known address'
  }])
  // Here the system paints no grounds, so what is chosen and what a square means must show in another way.
  jobs.push(['colours of the system', async () => {
    const marked = (place) => place.evaluate((item) => {
      const { outlineStyle, outlineWidth, outlineColor } = getComputedStyle(item)
      return outlineStyle !== 'none' && parseFloat(outlineWidth) >= 2 && !/, 0\)$|transparent/.test(outlineColor)
    })
    const forced = (page) => page.emulateMedia({ forcedColors: 'active', reducedMotion: 'reduce' })
    await visit(browser, '', { prepare: forced }, async (page) => {
      await arrived(page, START)
      const buttons = page.locator(`${main} button:has(.squares)`)
      await buttons.nth(1).click()
      await expect(buttons.nth(1)).toHaveAttribute('aria-pressed', 'true')
      // The focus has an outline of its own.
      await page.evaluate(() => document.activeElement.blur())
      assert.ok(await marked(buttons.nth(1)), 'The chosen module has no outline')
      assert.ok(!await marked(buttons.nth(0)), 'A module that is not chosen has an outline')
      const ground = (kind) => page.locator(`${main} .square-${kind}`).first().evaluate((item) => getComputedStyle(item).backgroundColor)
      assert.notEqual(await ground('documented'), await ground('different'), 'Both kinds of squares look the same')
    })
    await visit(browser, `#results/${site.tables[1].id}`, { prepare: forced }, async (page, { label }) => {
      await shown(page, page.locator(`#results-${site.tables[1].id}`), label)
      const links = page.locator('nav[aria-label="Studies"] a')
      assert.ok(await marked(links.nth(1)), 'The chosen study has no outline')
      assert.ok(!await marked(links.nth(0)), 'A study that is not chosen has an outline')
    })
    return 'colours of the system: the chosen module and study have an outline, and the squares differ'
  }])

  jobs.push(['keyboard walk through the saved views', () => visit(browser, '', {}, async (page) => {
    await arrived(page, START)
    await page.keyboard.press('Tab')
    await expect(page.getByRole('link', { name: 'Skip to content' })).toBeFocused()
    await page.keyboard.press('Enter')
    await expect(page.locator('#view-heading')).toBeFocused()
    assert.equal(new URL(page.url()).hash, '')
    await page.keyboard.press('Tab')
    await expect(page.getByRole('link', { name: 'See a sample check' })).toBeFocused()
    await page.keyboard.press('Enter')
    await expect(heading(page, 'Sample checks')).toBeFocused()

    // The second sample, then the change behind it.
    const links = page.locator('nav.example-links a')
    await expect(links).toHaveCount(site.examples.length)
    await page.keyboard.press('Tab')
    await expect(links.first()).toBeFocused()
    await page.keyboard.press('Tab')
    await page.keyboard.press('Enter')
    await expect(page.locator(`#check-${site.examples[1].id}`)).toBeFocused()
    await expect(links.nth(1)).toHaveAttribute('aria-current', 'true')
    await links.filter({ hasText: site.examples[0].title }).press('Enter')
    // The focus moves one picture after the address. Until then the next key would go to the old place.
    await expect(page.locator(`#check-${site.examples[0].id}`)).toBeFocused()
    await page.locator(`article a[href="#changes/${site.examples[0].entry_ids[0]}"]`).first().press('Enter')
    await expect(page.locator(`#changes-${site.examples[0].entry_ids[0]}`)).toBeFocused()
    await expect(page.locator('li.change')).toHaveCount(1)

    // The studies: one at a time, its runs behind "Details", and the way back.
    await page.getByRole('link', { name: 'Results', exact: true }).first().press('Enter')
    await expect(heading(page, pageAt('#results').title)).toBeFocused()
    const studies = page.locator('nav[aria-label="Studies"] a')
    await expect(studies).toHaveCount(site.tables.length + 1)
    await expect(page.locator('.run-card').first()).toBeHidden()
    const second = site.tables[1]
    await studies.nth(1).press('Enter')
    await expect(page.locator(`#results-${second.id}`)).toBeFocused()
    await expect(page.locator(`#results-${second.id}`)).toHaveText(second.short)
    await expect(page.locator('section.study')).toHaveCount(1)
    const runs = [...new Set(second.rows.flatMap((row) => row.run_id ?? []))]
    await expect(page.locator('.run-card').first()).toBeHidden()
    await page.locator('.study-details > summary').press('Enter')
    await expect(page.locator('.run-card')).toHaveCount(runs.length)
    await expect(page.locator('.run-card').last()).toBeVisible()
    const link = page.locator(`.study a[href="#results/${runs[0]}"]`).first()
    await link.press('Enter')
    await expect(page.locator(`#results-${runs[0]}`)).toBeFocused()
    await page.goBack()
    await page.goBack()
    await expect(heading(page, pageAt('#results').title)).toBeFocused()
    assert.equal(new URL(page.url()).hash, '#results')
    await expect(page.locator('.run-card').first()).toBeHidden()

    // The list of changes.
    await page.getByRole('link', { name: 'Changes', exact: true }).first().press('Enter')
    await expect(heading(page, pageAt('#changes').title)).toBeFocused()
    const tabs = page.locator('button.change-tab')
    const silent = Number(/\d+$/.exec(await tabs.first().innerText())[0])
    assert.ok(silent > 0 && silent < catalog.counts.verified)
    await shown(page, count(page, silent, all), 'silent changes')
    // Every row says so when it is open, not only the tab.
    const closed = page.locator('li.change button[aria-expanded=false]')
    while (await closed.count()) await closed.first().press('Enter')
    for (const row of await page.locator('li.change').all()) await expect(row).toContainText('Silent: 1.8.0 gives no error and no warning.')
    await tabs.last().focus()
    await page.keyboard.press('Space')
    await shown(page, count(page, all, all), 'all changes')
    await page.getByLabel('Class, function or argument').focus()
    await page.keyboard.type('no such name')
    await expect(page.getByText('Nothing listed under that name. The list is not complete, so this does not mean that nothing changed.')).toBeVisible()
    await page.getByRole('button', { name: 'Reset', exact: true }).press('Enter')
    await shown(page, count(page, silent, all), 'silent changes again')
    return 'keyboard only: saved views, addresses, focus and the way back'
  })])

  // The same numbers as in the file, in the table that every visitor sees first.
  jobs.push(['numbers of the studies', () => visit(browser, '#results', {}, async (page) => {
    await arrived(page, pageAt('#results'))
    let cells = 0
    for (const table of site.tables) {
      await page.locator(`nav[aria-label="Studies"] a[href="#results/${table.id}"]`).click()
      await expect(page.locator(`#results-${table.id}`)).toHaveText(table.short)
      const { heads, rows } = await page.locator('.study .result-table').first().evaluate((item) => ({
        heads: [...item.querySelectorAll('thead th')].slice(1).map((cell) => cell.textContent),
        rows: [...item.querySelectorAll('tbody tr')].map((row) => [...row.children].map((cell) => cell.textContent)) }))
      assert.ok(heads.length >= 1 && heads.length <= 3, `${table.id}: ${heads.length} columns`)
      assert.equal(rows.length, table.rows.length)
      const columns = heads.map((head) => table.columns.find((column) => head.startsWith(column.label)))
      for (const [index, row] of table.rows.entries()) {
        for (const [place, column] of columns.entries()) {
          if (row.role === 'not measured') continue
          assert.ok(column, `${table.id}: the column "${heads[place]}" is not in the file`)
          const cell = row.cells.find((one) => one.metric === column.metric)
          const wanted = !cell.denominator ? 'nothing to count'
            : cell.kind === 'share' ? `${cell.numerator} of ${cell.denominator}` : (cell.numerator / cell.denominator).toFixed(3)
          assert.ok(rows[index][place + 1].includes(wanted), `${table.id}, ${row.label}, ${column.label}: "${rows[index][place + 1]}" is not ${wanted}`)
          cells++
        }
      }
    }
    // The public projects have a table of their own.
    const projects = site.public_code
    await page.locator(`nav[aria-label="Studies"] a[href="#results/${projects.id}"]`).click()
    await expect(page.locator(`#results-${projects.id}`)).toHaveText(projects.short)
    const shares = await page.locator('.study .result-table tbody tr').evaluateAll((rows) => rows.map((row) => [...row.querySelectorAll('strong')].map((item) => item.textContent)))
    assert.deepEqual(shares, projects.rows.map((row) => [...[row.of_drawn, row.of_scikit_learn].map((rate) => `${rate.numerator} of ${rate.denominator}`), `${row.calls}`]))
    return `numbers of the studies: ${cells} cells in ${site.tables.length} tables and ${shares.flat().length} of the public projects equal the file`
  })])

  jobs.push(['a missing file and the way to another page', () => visit(browser, '#changes', { prepare: (page) =>
    page.route('**/data/catalog.json', (route) => route.fulfill({ status: 404, body: '' })) }, async (page) => {
    await expect(heading(page, 'The data of this page is missing')).toBeVisible()
    await accessible(page, 'missing data file')
    await page.locator('.brand').click()
    await arrived(page, START)
    return 'CONTROLLED missing file: a message, and the other pages work'
  })])

  // A sleeping server takes minutes. What a visitor reads until then must be the whole page.
  jobs.push(['same page with a sleeping and with a ready server', async () => {
    for (const item of PAGES.filter(({ hash }) => hash !== '#debugger')) {
      const read = (prepare, state) => visit(browser, item.hash, { prepare }, async (page) => {
        await arrived(page, item)
        await serverSays(page, state)
        assert.equal(await page.evaluate(() => document.getAnimations().filter((one) => one.playState === 'running').length), 0)
        return page.evaluate((main) => [document.querySelector(main).innerText, document.documentElement.scrollHeight], main)
      })
      const ready = await read((page) => controlServer(page, 'ready'), 'ready')
      assert.ok(ready[0].length > 500, `${nameOf(item.hash)} is nearly empty`)
      // No request to the server is ever answered.
      assert.deepEqual(await read((page) => page.route(API + '/**', () => {}), 'checking'), ready, `${nameOf(item.hash)} differs while the server sleeps`)
    }
    return 'CONTROLLED sleeping server: six pages have the same text and height as with a ready server'
  }])
  return jobs
}

/** Every page at every width in three fonts, with and without a scroll bar that takes room, closed and opened. */
export async function widthJobs(browser) {
  const site = await publicFile('data/site.json')
  const jobs = []
  for (const item of PAGES) for (const font of Object.keys(FONTS)) {
    jobs.push([`widths of the ${nameOf(item.hash)} with a ${font} font`, () => visit(browser, item.hash, { font }, async (page) => {
      await arrived(page, item)
      let looked = 0
      const problems = []
      const look = async (state, bars = [true]) => {
        for (const visible of bars) {
          for (const width of WIDTHS) {
            // The body is never narrower than 300 pixels, and a scroll bar would take a part of them.
            const bar = visible && width > 300
            await page.evaluate((bar) => { document.documentElement.style.scrollbarWidth = bar ? '' : 'none' }, bar)
            await page.setViewportSize({ width, height: 800 })
            const where = `${nameOf(item.hash)} ${state} at ${width}px with a ${font} font${bar ? ' and a scroll bar' : ''}`
            // With letters this wide the name in the header may end in "…".
            await fits(page, where, { shortened: font === 'wide' }).catch((error) => problems.push(error.message))
            assert.equal(await page.locator('.site-header').evaluate((header) => header.getBoundingClientRect().height), 68, where)
            looked++
          }
        }
      }
      await look('as it opens', [true, false])
      await page.setViewportSize({ width: 1280, height: 800 })
      if (item.hash === '#results') for (const table of [...site.tables, site.public_code]) {
        await page.setViewportSize({ width: 1280, height: 800 })
        await page.locator(`nav[aria-label="Studies"] a[href="#results/${table.id}"]`).click()
        await openAll(page)
        await look(`with the details of ${table.id}`)
      } else if (item.hash === '#check') for (const example of site.examples) {
        await page.setViewportSize({ width: 1280, height: 800 })
        await page.locator(`.example-links a[href="#check/${example.id}"]`).click()
        await openAll(page)
        await look(`with ${example.id}`)
      } else {
        await openAll(page)
        await look('with everything open')
      }
      assert.deepEqual(problems, [], `${problems.length} of ${looked} views`)
      return `widths of the ${nameOf(item.hash)} with a ${font} font: ${looked} views without sideways scrolling or cut text`
    })])
  }
  return jobs
}

/** The accessibility check on all pages, with everything open and with the open menu, and the pages at 200 % zoom. */
export async function accessJobs(browser) {
  const site = await publicFile('data/site.json')
  const jobs = []
  for (const item of PAGES) {
    for (const width of [1360, 360]) jobs.push([`axe on the ${nameOf(item.hash)} at ${width}px`, () => visit(browser, item.hash, { width }, async (page, { label }) => {
      await arrived(page, item)
      await accessible(page, label)
      let states = 1
      if (width <= 860) {
        await page.getByRole('button', { name: 'Menu', exact: true }).click()
        await expect(page.locator('nav[aria-label="Menu"]')).toBeVisible()
        await accessible(page, `${label} with the open menu`)
        await page.keyboard.press('Escape')
        states++
      }
      await openAll(page)
      await accessible(page, `${label} with everything open`)
      states++
      const more = item.hash === '#results' ? [...site.tables, site.public_code].map(({ id }) => `nav[aria-label="Studies"] a[href="#results/${id}"]`)
        : item.hash === '#check' ? site.examples.map(({ id }) => `.example-links a[href="#check/${id}"]`)
          : item.hash === '#changes' ? ['button.change-tab:last-child', 'button.change-tab:nth-child(4)'] : []
      for (const place of more) {
        await page.locator(place).click()
        await openAll(page)
        await accessible(page, `${label} after ${place}`)
        states++
      }
      return `axe on the ${label}: 0 findings in ${states} states`
    })])
    // A window of 1360 x 900 or 1024 x 768 at 200 % has half as many CSS pixels, and each is drawn with twice as many points.
    for (const [width, height] of [[680, 450], [512, 384]]) jobs.push([`200 % zoom of the ${nameOf(item.hash)} in a window of ${width * 2}px`, () =>
      visit(browser, item.hash, { width, height, scale: 2 }, async (page, { label }) => {
        await arrived(page, item)
        const where = `${label} and 200 % zoom`
        await fits(page, where)
        await still(page, where)
        if (width === 680) await accessible(page, where)
        const stops = await tabThrough(page, where)
        await openAll(page)
        await fits(page, `${where} with everything open`)
        return `200 % zoom of the ${nameOf(item.hash)} in a window of ${width * 2}px: nothing cut, ${stops} controls reachable`
      })])
  }
  return jobs
}

/** CONTROLLED answers: a server that sleeps, and data files that are slow, missing or broken. */
export async function troubleJobs(browser) {
  const catalog = await publicFile('data/catalog.json')
  const size = { width: 360, height: 800 }
  const files = [
    ['#results', 'site.json', (page) => page.locator('.study .result-table')],
    ['#changes', 'catalog.json', (page) => page.locator('.change-count').filter({ hasText: `of ${catalog.entries.length} changes` })],
  ]
  const jobs = [['first screen while the server sleeps', () => {
    let wake
    const awake = new Promise((resolve) => { wake = resolve })
    return visit(browser, '', { ...size, prepare: (page) => page.route(API + '/**', async (route) => { await awake; await route.abort() }) }, async (page) => {
      await arrived(page, START)
      await serverSays(page, 'checking')
      assert.deepEqual(await page.evaluate(() => document.getAnimations().filter((item) => item.playState === 'running').length), 0)
      wake()
      await serverSays(page, 'starting')
      await drawn(page)
      await still(page, 'first screen while the server sleeps')
      return 'CONTROLLED sleeping server: the first screen is complete, nothing moves and nothing is animated'
    })
  }]]
  // The start page waits for a file as well. Its heading, its text and its links do not.
  jobs.push(...[1360, 860, 360].map((width) => [`start page before its file at ${width}px`, () => {
    let send
    const sent = new Promise((resolve) => { send = resolve })
    return visit(browser, '', { ...size, width, prepare: (page) => page.route('**/data/site.json', async (route) => { await sent; await route.continue() }) }, async (page) => {
      await expect(heading(page, START.title)).toBeVisible()
      await expect(page.getByRole('link', { name: 'See a sample check' })).toBeVisible()
      await expect(page.locator('.hero-text:visible')).toBeVisible()
      await page.evaluate(() => document.fonts.ready)
      await delay(1000)
      await accessible(page, `start page before its file at ${width}px`)
      const places = () => page.evaluate((main) => [`${main} h1`, `${main} .hero-text`, `${main} .hero`, `${main} .hero a:first-of-type`, `${main} .window`].map((name) =>
        JSON.stringify(document.querySelector(name).getBoundingClientRect())), main)
      // The empty window holds a hidden copy of the words of the file, which gives it its height.
      const words = () => page.evaluate((main) => ['.window-title', '.window-code', '.window-answer > p:nth-child(2)'].map((name) =>
        document.querySelector(`${main} ${name}`).textContent), main)
      const [before, copied] = [await places(), await words()]
      send()
      await arrived(page, START)
      assert.deepEqual(copied, await words(), 'The hidden copy in the empty window is not the text of the file')
      assert.deepEqual(await places(), before, 'The first screen has another shape after its file arrived')
      await still(page, `start page at ${width}px with a slow file`)
      return `CONTROLLED start page before its file at ${width}px: text and links there, nothing moves when the file arrives`
    })
  }]))

  // The count of the studies once took more room than was kept for it, so that it touched the next word.
  jobs.push(...[1280, 375].map((width) => [`count of the studies at ${width}px`, () => {
    let send
    const sent = new Promise((resolve) => { send = resolve })
    return visit(browser, '#results', { ...size, width, prepare: (page) => page.route('**/data/site.json', async (route) => { await sent; await route.continue() }) }, async (page) => {
      const label = `count of the studies at ${width}px`
      // The place of every word of the sentence.
      const words = () => page.evaluate((main) => {
        const walker = document.createTreeWalker(document.querySelector(`${main} .hero-text`), NodeFilter.SHOW_TEXT)
        const found = []
        for (let text = walker.nextNode(); text; text = walker.nextNode()) for (const match of text.data.matchAll(/\S+/g)) {
          const range = document.createRange()
          range.setStart(text, match.index)
          range.setEnd(text, match.index + match[0].length)
          const { left, right, top } = range.getBoundingClientRect()
          found.push({ word: match[0], left, right, top })
        }
        return found
      }, main)
      await expect(heading(page, pageAt('#results').title)).toBeVisible()
      await page.evaluate(() => document.fonts.ready)
      await drawn(page)
      const before = await words()
      assert.equal(before[0].word, 'Our')
      send()
      await arrived(page, pageAt('#results'))
      const after = await words()
      // Before other words are put in, because they do move the sentence.
      const moved = await still(page, label)
      const problems = []
      // No line may break anew. Half a pixel is room for the rounding of the browser.
      for (const [index, { word, left, top }] of after.entries()) {
        if (index && (Math.abs(left - before[index].left) > .5 || Math.abs(top - before[index].top) > .5)) {
          problems.push(`"${word}" moved from ${before[index].left}, ${before[index].top} to ${left}, ${top}`)
        }
      }
      // The space between the next two words is the measure. The shortest and the longest number words follow, put into the finished page.
      const measured = []
      for (const word of [after[0].word, 'Six', 'Three', 'Seventeen', 'Twenty-three', '15']) {
        await page.evaluate(([main, word]) => { document.querySelector(`${main} .results-count`).firstChild.data = word }, [main, word])
        const [count, next, third] = await words()
        assert.deepEqual([count.word, next.top, third.top], [word, count.top, count.top], `${label}: "${word}" and the next two words are not on one line`)
        const [space, normal] = [next.left - count.right, third.left - next.right]
        measured.push(`${word} ${space.toFixed(2)}`)
        if (Math.abs(space - normal) > .5) problems.push(`${space.toFixed(2)}px behind "${word}", but a normal space has ${normal.toFixed(2)}px`)
      }
      assert.deepEqual(problems, [], label)
      return `CONTROLLED ${label}: a normal space behind it (${measured.join(', ')}), layout shift ${moved.toFixed(4)}`
    })
  }]))

  for (const [hash, file, content] of files) {
    jobs.push([`${hash} with a slow file`, () => {
      let send
      const sent = new Promise((resolve) => { send = resolve })
      return visit(browser, hash, { ...size, prepare: (page) => page.route('**/data/' + file, async (route) => { await sent; await route.continue() }) }, async (slow) => {
        await expect(slow.getByText('Loading saved data…', { exact: true })).toBeVisible()
        await expect(slow.getByRole('status').filter({ hasText: 'Loading saved data.' })).toHaveCount(1)
        await delay(3000)
        await expect(slow.getByText('Loading saved data…', { exact: true })).toBeVisible()
        await expect(content(slow)).toHaveCount(0)
        send()
        await shown(slow, content(slow), `${hash} after a slow file`)
        await expect(slow.getByText('Loading saved data…', { exact: true })).toHaveCount(0)
        await drawn(slow)
        await still(slow, `${hash} with a slow file`)
        return `CONTROLLED ${hash} with a slow file: a message and no movement`
      })
    }])
    for (const [answer, title] of [
      [{ status: 404, body: '' }, 'The data of this page is missing'],
      [{ status: 200, contentType: 'application/json', body: '{"site_version": 1,' }, 'The data of this page is damaged'],
    ]) {
      jobs.push([`${hash}: ${title}`, () => visit(browser, hash, { ...size, prepare: (page) => page.route('**/data/' + file, (route) => route.fulfill(answer)) }, async (broken) => {
        await shown(broken, heading(broken, title), `${hash}: ${title}`)
        await accessible(broken, `${hash}: ${title}`)
        await broken.unroute('**/data/' + file)
        await broken.getByRole('button', { name: 'Try again' }).focus()
        await broken.keyboard.press('Enter')
        await shown(broken, content(broken), `${hash} after a retry`)
        return `CONTROLLED ${hash}: "${title}", and a retry with the keyboard`
      })])
    }
  }

  for (const item of PAGES) jobs.push([`keyboard on the ${nameOf(item.hash)} at 360px`, () => visit(browser, item.hash, size, async (page) => {
    await arrived(page, item)
    await expect(page.locator('.page-wait')).toHaveCount(0)
    const controls = await tabThrough(page, `${nameOf(item.hash)} at 360px`)
    return `keyboard only at 360px: ${controls} controls on the ${nameOf(item.hash)}, each reachable, in view and with a visible focus`
  })])

  // Every request of every page is watched in each check of this suite. Here the page also names every address that it could ask.
  const LICENCE = '/scikit-learn-license.txt'
  const CODE = 'https://github.com/het-lathiya/devresolve-check'
  const licence = (await readFile(path.join(ROOT, 'data', 'changelog', 'LICENSE-scikit-learn'), 'utf8')).replaceAll('\r\n', '\n')
  jobs.push(['addresses that a page can ask', async () => {
    for (const item of PAGES) {
      await visit(browser, item.hash, {}, async (page, { requests }) => {
        await arrived(page, item)
        await openAll(page)
        await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight))
        await drawn(page)
        const named = await page.evaluate(() => [
          ...[...document.querySelectorAll('link[href], script[src], img[src], iframe[src], source[src], use[href], form[action]')].map((one) =>
            one.getAttribute('href') ?? one.getAttribute('src') ?? one.getAttribute('action')),
          ...[...document.styleSheets].flatMap((sheet) => [...sheet.cssRules].flatMap((rule) => [...rule.cssText.matchAll(/url\("?([^")]+)/g)].map((match) => match[1]))),
        ].map((address) => new URL(address, document.baseURI)).filter((address) => address.protocol !== 'data:').map((address) => address.origin))
        assert.ok(named.length > 1)
        assert.deepEqual(named.filter((origin) => origin !== FRONTEND), [], `${nameOf(item.hash)} names another host`)
        const data = requests.filter((request) => ['fetch', 'xhr'].includes(request.resourceType()) && !request.url().startsWith(API))
          .map((request) => new URL(request.url()).pathname)
        assert.ok(data.every((name) => /^\/(data\/(site|catalog)|migration-sample)\.json$/.test(name)), `${nameOf(item.hash)} asked for ${data}`)
        // Nothing is sent without a click.
        assert.deepEqual(requests.filter((request) => !['GET', 'OPTIONS'].includes(request.method())).map((request) => request.url()), [])
        const links = await page.locator('a[href]').evaluateAll((all) => all.map((link) => link.getAttribute('href')))
        // The footer names the public code and one file of this site: the licence. That arrives as text and word for word.
        assert.deepEqual(links.filter((link) => !/^(?:#|https:\/\/scikit-learn\.org\/1\.[38]\/)/.test(link)), [CODE, LICENCE])
        const served = await page.request.get(FRONTEND + LICENCE)
        assert.match(served.headers()['content-type'], /^text\/plain/)
        assert.equal((await served.text()).replaceAll('\r\n', '\n'), licence)
      })
    }
    return `no request leaves the site: ${PAGES.length} pages, also with everything open`
  }])
  return jobs
}
