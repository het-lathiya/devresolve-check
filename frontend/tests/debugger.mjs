// The debugger with the real server, and with answers that a check controls.
import assert from 'node:assert/strict'
import { setTimeout as delay } from 'node:timers/promises'
import { API, DEBUGGER, FRONTEND, INVESTIGATE, WIDTHS, accessible, arrived, capture, check, drawn, expect, fits, heading, PAGES, production, SERVER,
  serverSays, startBackend, still, stopBackend, visit, watchShifts } from './support.mjs'

const report = (page) => page.getByLabel('What happened?', { exact: true })
const newVersion = (page) => page.getByLabel('New version', { exact: true })
const investigate = (page) => page.getByRole('button', { name: 'Investigate', exact: true })
const documentation = (page) => page.locator('.source-list a')
const TITLES = { answer: (target) => `Use this call on ${target}`, ask: () => 'One question first', abstain: () => 'No answer for this one' }

async function layout(page, width, height = 900) {
  await page.setViewportSize({ width, height })
  const measured = await page.evaluate(() => {
    const input = document.querySelector('.input-column').getBoundingClientRect()
    const result = document.querySelector('.result-panel').getBoundingClientRect()
    return { scroll: document.documentElement.scrollWidth, inner: document.documentElement.clientWidth,
      stacked: result.top >= input.bottom - 1, inputRight: input.right, resultLeft: result.left }
  })
  assert.ok(measured.scroll <= measured.inner, 'Horizontal page overflow at ' + width)
  if (width <= 860) assert.equal(measured.stacked, true)
  else assert.ok(measured.resultLeft >= measured.inputRight)
  check(`responsive ${width}px (${measured.stacked ? 'stacked' : 'two-column'}, no page overflow)`)
}

const choose = (page, name) => page.getByRole('button', { name }).click()

export async function realSubmit(page, buttonName = 'Investigate', status = 'answer') {
  const responsePromise = page.waitForResponse((r) => r.url() === INVESTIGATE && r.request().method() === 'POST')
  await page.getByRole('button', { name: buttonName, exact: buttonName === 'Investigate' }).click()
  const response = await responsePromise
  assert.equal(response.status(), 200)
  assert.equal(await response.headerValue('access-control-allow-origin'), FRONTEND)
  assert.equal(await response.request().headerValue('origin'), FRONTEND)
  const result = await response.json()
  assert.equal(result.status, status)
  assert.equal(await response.headerValue('x-request-id'), result.request_id)
  await expect(heading(page, TITLES[status](result.target))).toBeFocused()
  console.log('REAL HTTP POST', response.status(), result.status, result.target, result.request_id, result.sources.length, 'passages')
  return result
}

async function keyboardWorkspace(page) {
  await page.reload()
  await serverSays(page, 'ready')
  await page.keyboard.press('Tab')
  await expect(page.getByRole('link', { name: 'Skip to report' })).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(report(page)).toBeFocused()
  await page.keyboard.type('mean_squared_error(squared=False) needs RMSE')
  // The button "Clear" and the versions follow the report.
  for (let i = 0; i < 3 && !await newVersion(page).evaluate((el) => el === document.activeElement); i++) await page.keyboard.press('Tab')
  await expect(newVersion(page)).toBeFocused()
  await page.keyboard.press('End')
  await expect(newVersion(page)).toHaveValue('1.8.0')
  const pending = page.waitForResponse((r) => r.url() === INVESTIGATE && r.request().method() === 'POST')
  await page.keyboard.press('Control+Enter')
  assert.equal((await pending).status(), 200)
  await expect(heading(page, TITLES.answer('1.8.0'))).toBeFocused()
  for (let i = 0; i < 12; i++) {
    if (await documentation(page).first().evaluate((el) => el === document.activeElement)) break
    await page.keyboard.press('Tab')
  }
  await expect(documentation(page).first()).toBeFocused()
  const clear = page.getByRole('button', { name: 'Clear', exact: true })
  for (let i = 0; i < 60; i++) {
    if (await clear.evaluate((el) => el === document.activeElement)) break
    await page.keyboard.press('Tab')
  }
  await expect(clear).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(report(page)).toHaveValue('')
  await expect(report(page)).toBeFocused()
  check('keyboard-only report, target selection, investigation, citation focus and reset')
}

/** The whole visit with the real server, which also stops and comes back. */
export async function debuggerChecks(context) {
  const page = await context.newPage()
  const pageErrors = []
  const consoleErrors = []
  const destinations = []
  page.on('pageerror', (error) => pageErrors.push(error.message))
  page.on('console', (message) => { if (message.type() === 'error') consoleErrors.push(message.text()) })
  page.on('request', (request) => {
    if (request.resourceType() === 'fetch' || request.resourceType() === 'xhr') destinations.push(request.url())
  })
  await page.goto(DEBUGGER)
  await serverSays(page, 'ready')
  await expect(newVersion(page).locator('option')).toHaveText(['I do not know', '1.3.2', '1.8.0'])
  await expect(page.getByLabel('Old version', { exact: true }).locator('option')).toHaveText(['Not given', '1.3.2', '1.8.0'])
  await expect(heading(page, 'Your answer appears here')).toBeVisible()
  await layout(page, 1440)
  await accessible(page, 'desktop initial')
  await capture(page, '01-initial-desktop.png')
  await choose(page, /RMSE migration/)
  const answer = await realSubmit(page)
  assert.equal(answer.action.new, 'root_mean_squared_error')
  assert.equal(answer.sources.length, 2)
  await expect(documentation(page)).toHaveCount(2)
  assert.deepEqual(await documentation(page).evaluateAll((links) => links.map((link) => link.href)), answer.sources.map((source) => source.url))
  await accessible(page, 'desktop answer')
  await capture(page, '02-rmse-desktop.png')
  await page.getByRole('button', { name: 'Copy function' }).click()
  assert.equal(await page.evaluate(() => navigator.clipboard.readText()), 'root_mean_squared_error')
  check('real browser clipboard')
  await page.getByText('Investigation diagnostics', { exact: true }).click()
  await expect(page.getByText(answer.request_id, { exact: true })).toBeVisible()
  await expect(page.getByText('Browser-observed duration')).toBeVisible()
  check('real request diagnostics')
  await page.getByText('Investigation diagnostics', { exact: true }).click()

  if (!production) {
    await newVersion(page).selectOption('1.3.2')
    const older = await realSubmit(page)
    assert.equal(older.action.arguments.squared, false)
    await choose(page, /Dense encoding/)
    const encoder = await realSubmit(page)
    assert.equal(encoder.action.value, false)
    await capture(page, '03-encoder-desktop.png')
    await choose(page, /Manhattan clustering/)
    const cluster = await realSubmit(page)
    assert.equal(cluster.action.value, 'manhattan')
    assert.equal(cluster.action.linkage, 'average')
    await choose(page, 'Unknown target')
    await realSubmit(page, 'Investigate', 'ask')
    await capture(page, '04-clarification.png')
    await choose(page, 'Outside coverage')
    await realSubmit(page, 'Investigate', 'abstain')
    await capture(page, '05-abstention.png')
    const unsupported = await page.evaluate(async (url) => {
      const response = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ report: 'OneHotEncoder(sparse=False)', target: '1.3.1' }) })
      return { http: response.status, body: await response.json() }
    }, INVESTIGATE)
    assert.equal(unsupported.http, 200)
    assert.equal(unsupported.body.status, 'abstain')
    assert.equal(unsupported.body.sources.length, 0)
    check('real browser unsupported-patch API integration')
    await keyboardWorkspace(page)

    await choose(page, /Dense encoding/)
    const original = await report(page).inputValue()
    await stopBackend()
    await investigate(page).click()
    await expect(heading(page, 'Could not reach the backend')).toBeVisible()
    await expect(report(page)).toHaveValue(original)
    await capture(page, '06-backend-unavailable.png')
    await layout(page, 360, 800)
    await layout(page, 1440)
    check('real backend shutdown and report preservation')
    await startBackend()
    await realSubmit(page, 'Retry investigation')
    await serverSays(page, 'ready')
    check('real backend recovery')

    for (const width of [1280, 861, 860, 768, 390, 360]) await layout(page, width, 844)
    await choose(page, /RMSE migration/)
    await realSubmit(page)
    await layout(page, 360, 844)
    await layout(page, 390, 844)
    await accessible(page, 'mobile answer')
    await capture(page, '08-mobile-result.png', page.locator('.result-panel'))
    await page.getByRole('button', { name: 'Clear', exact: true }).click()
    await capture(page, '07-mobile-workspace.png')
    await accessible(page, 'mobile empty')
  }
  assert.deepEqual(pageErrors, [])
  const unexpected = consoleErrors.filter((message) => !/ERR_CONNECTION_REFUSED|Failed to load resource: net::ERR_CONNECTION_REFUSED/.test(message))
  assert.deepEqual(unexpected, [], 'Unexpected browser console errors')
  assert.ok(destinations.length > 0)
  assert.ok(destinations.every((url) => new URL(url).origin === API), 'Unexpected API destination')
  assert.ok(destinations.every((url) => !new URL(url).search), 'Report data or unexpected query in API URL')
  check('actual API destination, CORS and no unexpected console errors')
  await page.close()
  return answer
}

/** Slow, late, missing and refused answers. */
export async function controlledChecks(context, realAnswer) {
  const page = await context.newPage()
  const controlledErrors = []
  page.on('pageerror', (error) => controlledErrors.push(error.message))
  await page.goto(DEBUGGER)
  await serverSays(page, 'ready')
  const answer = { ...realAnswer, request_id: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' }
  const headers = { 'Access-Control-Allow-Origin': FRONTEND, 'Access-Control-Expose-Headers': 'X-Request-ID, Retry-After',
    'X-Request-ID': answer.request_id }
  await page.route(INVESTIGATE, async (route) => {
    if (route.request().method() !== 'POST') return route.continue()
    await delay(1600)
    await route.fulfill({ status: 200, contentType: 'application/json', headers, body: JSON.stringify(answer) })
  })
  await choose(page, /RMSE migration/)
  await investigate(page).click()
  await expect(page.getByRole('button', { name: /Investigating/ })).toBeDisabled()
  await expect(heading(page, 'Working on your report')).toBeVisible()
  await expect(page.getByText(/^Still waiting for the/)).toBeVisible()
  await expect(heading(page, TITLES.answer('1.8.0'))).toBeVisible()
  check('CONTROLLED mock delayed response and loading state')
  await page.unrouteAll()

  await page.clock.install()
  let notifyRoute
  const reached = new Promise((resolve) => { notifyRoute = resolve })
  await page.route(INVESTIGATE, async (route) => {
    if (route.request().method() !== 'POST') return route.continue()
    notifyRoute()
    await delay(1000)
    await route.abort().catch(() => {})
  })
  await choose(page, /RMSE migration/)
  await investigate(page).click()
  await reached
  await page.clock.fastForward(16000)
  await expect(heading(page, 'Request timed out')).toBeVisible()
  check('CONTROLLED mock browser deadline timeout')
  await page.unrouteAll({ behavior: 'wait' })
  await page.close()

  const offline = await context.newPage()
  offline.on('pageerror', (error) => controlledErrors.push(error.message))
  await offline.goto(DEBUGGER)
  await serverSays(offline, 'ready')
  await choose(offline, /RMSE migration/)
  const text = await report(offline).inputValue()
  try {
    await context.setOffline(true)
    await investigate(offline).click()
    await expect(heading(offline, 'You appear to be offline')).toBeVisible()
    await expect(report(offline)).toHaveValue(text)
    await serverSays(offline, 'offline')
  } finally {
    await context.setOffline(false)
  }
  await realSubmit(offline, 'Retry investigation')
  check('CONTROLLED browser offline state followed by real retry')
  await offline.close()

  const rate = await context.newPage()
  rate.on('pageerror', (error) => controlledErrors.push(error.message))
  await rate.goto(DEBUGGER)
  await serverSays(rate, 'ready')
  let requests = 0
  await rate.route(INVESTIGATE, async (route) => {
    if (route.request().method() !== 'POST') return route.continue()
    requests++
    if (requests !== 1) return route.continue()
    await route.fulfill({ status: 429, contentType: 'application/json', headers: { ...headers, 'Retry-After': '2' },
      body: JSON.stringify({ request_id: answer.request_id, code: 'rate_limited', message: 'Rate limited' }) })
  })
  await choose(rate, /RMSE migration/)
  await investigate(rate).click()
  await expect(heading(rate, 'Request limit reached')).toBeVisible()
  await expect(rate.locator('.error-result button')).toBeDisabled()
  const retry = rate.getByRole('button', { name: 'Retry investigation' })
  await expect(retry).toBeEnabled()
  await realSubmit(rate, 'Retry investigation')
  assert.equal(requests, 2)
  check('CONTROLLED mock 429/Retry-After followed by real retry')
  await rate.unrouteAll()
  await rate.close()
  assert.deepEqual(controlledErrors, [], 'Unexpected controlled-browser page errors')
}

/** Take the debugger through everything that the panel can show, with real answers wherever the server gives one. */
async function everyAnswer(page, look) {
  let next = null
  await page.route(INVESTIGATE, async (route) => {
    if (route.request().method() !== 'POST' || !next) return route.continue()
    await next(route)
  })
  const headers = { 'Access-Control-Allow-Origin': FRONTEND, 'Access-Control-Expose-Headers': 'X-Request-ID, Retry-After', 'X-Request-ID': 'b'.repeat(32) }
  const refuse = (status, code, more = {}) => (route) => route.fulfill({ status, headers: { ...headers, ...more },
    json: { request_id: 'b'.repeat(32), code, message: 'Refused' } })
  const send = async (title) => {
    await investigate(page).click()
    await expect(heading(page, title)).toBeVisible()
  }
  await look('empty')
  await investigate(page).click()
  await expect(page.locator('#report-error')).toBeVisible()
  await look('no report')
  await report(page).fill('word '.repeat(801))
  await expect(page.locator('#report-error')).toBeVisible()
  await look('a report that is too long')

  await choose(page, /RMSE migration/)
  await look('an example')
  let release
  next = async (route) => { await new Promise((resolve) => { release = resolve }); await route.continue().catch(() => {}) }
  await send('Working on your report')
  await look('work in progress')
  await expect(page.getByText(/^Still waiting for the/)).toBeVisible()
  await look('slow work')
  await page.getByRole('button', { name: 'Cancel', exact: true }).click()
  release()
  await expect(heading(page, 'Request cancelled')).toBeVisible()
  await look('a cancelled request')
  next = null
  for (const [name, title, target] of [[/RMSE migration/, TITLES.answer('1.8.0')], [/RMSE migration/, TITLES.answer('1.3.2'), '1.3.2'], [/Dense encoding/, TITLES.answer('1.8.0')],
    [/Manhattan clustering/, TITLES.answer('1.8.0')], ['Unknown target', TITLES.ask()], ['Outside coverage', TITLES.abstain()]]) {
    await choose(page, name)
    if (target) await newVersion(page).selectOption(target)
    await send(title)
    await page.locator('.result-panel details').evaluateAll((all) => { for (const item of all) item.open = true })
    await look(`the answer to ${name}, ${target ?? 'as given'}`)
  }
  await choose(page, /Dense encoding/)
  for (const [title, answer] of [['Backend error', refuse(500, 'internal_error')], ['Request limit reached', refuse(429, 'rate_limited', { 'Retry-After': '1' })]]) {
    next = answer
    await send(title)
    await look(title)
  }
  await expect(page.getByRole('button', { name: 'Retry investigation' })).toBeEnabled()
}

export function answerJobs(browser) {
  const item = PAGES.find(({ hash }) => hash === '#debugger')
  return [[1360, 'normal'], [360, 'normal'], [1360, 'wide']].map(([width, font], place) => [`every answer at ${width}px with a ${font} font`, () =>
    visit(browser, '#debugger', { width, font }, async (page) => {
      await arrived(page, item)
      await serverSays(page, 'ready')
      let states = 0
      await everyAnswer(page, async (state) => {
        states++
        const where = `debugger with ${state}`
        if (place < 2) {
          await fits(page, `${where} at ${width}px`)
          return accessible(page, `${where} at ${width}px`)
        }
        for (const next of WIDTHS) {
          await page.setViewportSize({ width: next, height: 800 })
          // Without a scroll bar that takes a part of the 300 pixels that the body always has.
          await page.evaluate((bar) => { document.documentElement.style.scrollbarWidth = bar ? '' : 'none' }, next > 300)
          await fits(page, `${where} at ${next}px with a ${font} font`, { shortened: font === 'wide' })
        }
        await page.setViewportSize({ width, height: 800 })
      })
      return place < 2 ? `axe on the debugger at ${width}px: 0 findings in ${states} states of the form and the answer`
        : `debugger with a ${font} font: ${states} states at ${WIDTHS.length} widths without sideways scrolling or cut text`
    })])
}

/** A server that starts only now, a report that waits for it, and no further click. */
export async function startupRecoveryChecks(context) {
  await stopBackend()
  const page = await context.newPage()
  const errors = []
  let posts = 0
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('request', (request) => { if (request.url() === INVESTIGATE && request.method() === 'POST') posts++ })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await watchShifts(page)
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto(DEBUGGER)
  await expect(page.getByText(SERVER.starting, { exact: true })).toBeVisible()
  await serverSays(page, 'starting')
  assert.equal(await page.evaluate(() => document.getAnimations().filter((item) => item.playState === 'running').length), 0)
  await drawn(page)
  await still(page, 'debugger while the server starts')
  await accessible(page, 'server starting')
  await capture(page, '09-server-starting.png')
  await page.locator('nav[aria-label="Main"]').getByRole('link', { name: 'Migration Lab' }).press('Enter')
  await expect(page.getByTestId('lab-finding-count')).toHaveText('14')
  await page.locator('.header-cta').click()
  await choose(page, /RMSE migration/)
  await expect(page.getByText(/unlisted/)).toHaveCount(0)
  await investigate(page).click()
  await expect(heading(page, 'Waiting for the server')).toBeVisible()
  await expect(page.getByText(/Your report will be sent once, when the server is ready\./)).toBeVisible()
  await expect(page.getByRole('button', { name: 'Cancel', exact: true })).toBeVisible()
  await accessible(page, 'waiting report')

  // The way to a page that needs no server. The report goes on waiting.
  await page.locator('.result-panel').getByRole('link', { name: 'Migration Lab' }).focus()
  await page.keyboard.press('Enter')
  await expect(page.getByTestId('lab-finding-count')).toBeVisible()
  await expect(page.locator('#lab-heading')).toBeFocused()
  await page.locator('.header-cta').click()
  await expect(heading(page, 'Waiting for the server')).toBeVisible()
  await layout(page, 360, 844)
  await accessible(page, 'waiting report at 360px')
  await capture(page, '10-waiting-mobile.png')
  assert.equal(posts, 0)
  await startBackend()
  // No click, reload or other input after this point.
  await expect(heading(page, TITLES.answer('1.8.0'))).toBeVisible({ timeout: 20000 })
  await serverSays(page, 'ready')
  await delay(1500)
  assert.equal(posts, 1, 'A waiting report must be sent exactly once')
  assert.deepEqual(errors, [], 'Unexpected page errors during start-up')
  await page.close()
  check('real backend start-up recovery with one waiting report, one POST and no click')
}
