// What every part of the browser suite shares: addresses, the real server, the built copy, pages and measures.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { cp, mkdir, mkdtemp, readdir, readFile, rm, stat } from 'node:fs/promises'
import net from 'node:net'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { setTimeout as delay } from 'node:timers/promises'
import { expect as standard } from '@playwright/test'
import { AxeBuilder } from '@axe-core/playwright'

export const FRONTEND_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
export const ROOT = path.resolve(FRONTEND_DIR, '..')
const NOTES = process.env.DEVRESOLVE_REVIEW_DIR || path.join(ROOT, '.local')
export const REVIEW = path.join(NOTES, 't07-review')
export const LAB_REVIEW = path.join(NOTES, 't08h-review')
// Other ports let several suites run at the same time. The defaults are the addresses of the product.
export const WEB_PORT = Number(process.env.DEVRESOLVE_WEB_PORT || 5173)
const API_PORT = Number(process.env.DEVRESOLVE_API_PORT || 8000)
export const DIST = path.resolve(FRONTEND_DIR, process.env.DEVRESOLVE_DIST_DIR || 'dist')
export const FRONTEND = `http://localhost:${WEB_PORT}`
export const DEBUGGER = FRONTEND + '/#debugger'
export const API = `http://127.0.0.1:${API_PORT}`
export const INVESTIGATE = API + '/v1/investigations'
export const production = process.argv.includes('--preview')
export const python = process.env.DEVRESOLVE_PYTHON || path.join(ROOT, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python')
export const check = (label) => console.log('PASS', label)
// Several pages load at the same time, so an answer may need longer than the usual five seconds.
export const expect = standard.configure({ timeout: 10_000 })
export const publicFile = async (name) => JSON.parse(await readFile(path.join(FRONTEND_DIR, 'public', name), 'utf8'))

/** The words of the strip above the debugger form, by the state that it carries in `data-state`. */
export const SERVER = {
  checking: 'Checking the server. You can already write your report.',
  starting: 'The server is waking up. This can take a few minutes. The page connects by itself.',
  ready: 'Server ready',
  unavailable: 'The server answers, but its documentation is not ready yet.',
  unreachable: 'The server is not responding. Your report is still here. Try again later.',
  offline: 'You appear to be offline. The page checks again when the connection returns.',
  configuration: 'No server address is set. Configure VITE_API_BASE_URL and restart the frontend.',
}
export const serverSays = (page, state) => expect(page.locator(`.server-strip[data-state=${state}] [role=status]`)).toHaveText(SERVER[state])

/** Every page with its heading and with something that is there only after its data arrived. */
export const PAGES = [
  { hash: '', title: 'Your upgrade ran fine. Your results changed.', content: (page) => page.locator('.runs-big') },
  { hash: '#check', title: 'Sample checks', content: (page) => page.getByLabel('Command', { exact: true }) },
  { hash: '#changes', title: 'What changed from 1.3.2 to 1.8.0', content: (page) => page.locator('li.change').first() },
  { hash: '#results', title: 'Every result, including the losses', content: (page) => page.locator('.study .result-table') },
  { hash: '#how', title: 'How it works', content: (page) => page.locator('.trace-steps > li').first() },
  { hash: '#debugger', title: 'Debugger', content: (page) => page.locator('.server-strip') },
  { hash: '#lab', title: 'Migration Lab', content: (page) => page.getByTestId('lab-finding-count') },
]
export const nameOf = (hash) => hash || 'start page'
export const heading = (page, name) => page.getByRole('heading', { name, exact: true })
/** Every width of the order, and one pixel on both sides of the only breakpoint. */
export const WIDTHS = [300, 320, 345, 360, 390, 520, 521, 768, 860, 861, 900, 901, 1024, 1280, 1360, 1920]
export const FONTS = {
  normal: '',
  // Between the two others: a line can hold until the longest text comes.
  spaced: '*, ::before, ::after { letter-spacing: .02em !important; }',
  // The space between the letters keeps the text wider where the normal font is already one of these.
  wide: '*, ::before, ::after { font-family: Verdana, "DejaVu Sans", sans-serif !important; letter-spacing: .06em !important; }',
}

async function ensurePortFree(port, host) {
  const listener = net.createServer()
  await new Promise((resolve, reject) => {
    listener.once('error', reject)
    listener.listen(port, host, resolve)
  })
  await new Promise((resolve) => listener.close(resolve))
}
export const webPortFree = () => ensurePortFree(WEB_PORT, 'localhost')

// The stdin control signal requests Uvicorn's normal graceful shutdown on
// Windows as well as POSIX, using the same app and options as the CLI.
const backendCode = `
import sys, threading, uvicorn
sys.path.insert(0, "src")
server = uvicorn.Server(uvicorn.Config("devresolve_server.main:app", host="127.0.0.1", port=int(sys.argv[1]),
    access_log=False, proxy_headers=False, lifespan="on", timeout_graceful_shutdown=3))
def stop():
    sys.stdin.readline()
    server.should_exit = True
threading.Thread(target=stop, daemon=True).start()
server.run()
`

let backend = null
let backendLog = ''
export let backendStops = 0

export async function startBackend() {
  if (backend) return
  await ensurePortFree(API_PORT, '127.0.0.1')
  const allowed = new Set(['SYSTEMROOT', 'WINDIR', 'PATH', 'TEMP', 'TMP', 'COMSPEC', 'PATHEXT', 'SYSTEMDRIVE',
    'PROCESSOR_IDENTIFIER', 'NUMBER_OF_PROCESSORS', 'LOCALAPPDATA', 'APPDATA', 'USERPROFILE', 'HOME', 'LANG'])
  const env = Object.fromEntries(Object.entries(process.env).filter(([key]) => allowed.has(key.toUpperCase())))
  Object.assign(env, { DEVRESOLVE_LOAD_ENV: 'false', MODEL_MODE: 'local', MODEL_ENABLED: 'false', ALLOWED_ORIGINS: FRONTEND,
    RATE_LIMIT_REQUESTS: '100', BUILD_ID: 't07-browser', PYTHONNOUSERSITE: '1' })
  const proc = spawn(python, ['-u', '-c', backendCode, String(API_PORT)], { cwd: ROOT, env, stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true })
  backend = proc
  backendLog = ''
  proc.stdout.on('data', (data) => { backendLog += data.toString() })
  proc.stderr.on('data', (data) => { backendLog += data.toString() })
  const deadline = Date.now() + 15000
  while (Date.now() < deadline) {
    assert.equal(proc.exitCode, null, 'Backend stopped at startup')
    try {
      const response = await fetch(API + '/readyz')
      if (response.ok) { check('real Uvicorn backend ready'); return }
    } catch { /* wait for local startup */ }
    await delay(100)
  }
  throw new Error('Backend did not become ready')
}

export async function stopBackend() {
  if (!backend) return
  const proc = backend
  backend = null
  if (proc.exitCode === null) {
    const exited = once(proc, 'exit')
    proc.stdin.end('stop\n')
    let timer
    try {
      await Promise.race([exited, new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('Backend shutdown timeout')), 10000) })])
    } catch (error) {
      proc.kill()
      throw error
    } finally { clearTimeout(timer) }
  }
  assert.equal(proc.exitCode, 0)
  assert.ok(backendLog.includes('Application shutdown complete'))
  backendStops++
  check('Uvicorn graceful shutdown')
}

/**
 * A private copy of the built site. A build that starts meanwhile empties its folder, and an open page would then
 * miss its data file. An unfinished or old build is refused, because it would test something else than the source.
 */
export async function builtCopy() {
  const copy = await mkdtemp(path.join(tmpdir(), 'devresolve-preview-'))
  try {
    await cp(DIST, copy, { recursive: true })
    const built = (await stat(path.join(DIST, 'index.html'))).mtimeMs
    const html = await readFile(path.join(copy, 'index.html'), 'utf8')
    const assets = await Promise.all([...html.matchAll(/(?:src|href)="\/(assets\/[^"]+)"/g)].map((match) => readFile(path.join(copy, match[1]), 'utf8')))
    assert.ok(assets.some((text) => text.includes(API)), `The build does not call ${API}. Build with VITE_API_BASE_URL=${API}.`)
    const listed = async (folder) => (await readdir(folder, { recursive: true, withFileTypes: true }))
      .filter((item) => item.isFile()).map((item) => path.join(item.parentPath, item.name))
    const publicFolder = path.join(FRONTEND_DIR, 'public')
    for (const file of await listed(publicFolder)) {
      const name = path.relative(publicFolder, file)
      assert.ok((await readFile(path.join(copy, name))).equals(await readFile(file)), `The build holds another ${name} than the source.`)
    }
    for (const file of [path.join(FRONTEND_DIR, 'index.html'), ...await listed(path.join(FRONTEND_DIR, 'src'))]) {
      const name = path.relative(FRONTEND_DIR, file)
      if (/\.test\.tsx?$|^src.test\b/.test(name)) continue
      assert.ok((await stat(file)).mtimeMs <= built, `${name} is newer than the build.`)
    }
    for (const file of await listed(copy)) {
      assert.ok(!file.endsWith('.map') && !/sourceMappingURL=|[A-Za-z]:[\\/]+Users[\\/]|\/(?:home|Users)\/\w/.test(await readFile(file, 'utf8')),
        `${path.relative(copy, file)} is a source map or holds a local path.`)
    }
    return copy
  } catch (error) {
    await rm(copy, { recursive: true, force: true })
    throw new Error(`The build is missing, unfinished or old. Run "npm run build" and wait for its end. ${error.message}`, { cause: error })
  }
}

/** The page usually says why something is missing, so a failure repeats its words. */
export async function shown(page, locator, label) {
  try { await expect(locator).toBeVisible() } catch (error) {
    const text = await page.locator('main:visible').innerText({ timeout: 1000 }).catch(() => 'nothing')
    throw new Error(`${label}: ${error.message}\nThe page showed: ${text.slice(0, 600)}`, { cause: error })
  }
}

export async function capture(page, name, locator, folder = REVIEW) {
  if (production) return
  await mkdir(folder, { recursive: true })
  const filename = path.join(folder, name)
  if (locator) await locator.screenshot({ path: filename, animations: 'disabled' })
  else {
    await page.evaluate(() => window.scrollTo(0, 0))
    await page.screenshot({ path: filename, fullPage: true, animations: 'disabled' })
  }
  console.log('SCREENSHOT', name)
}

export async function accessible(page, label) {
  const result = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze()
  assert.deepEqual(result.violations.map((item) => ({ id: item.id,
    nodes: item.nodes.map((node) => `${node.target} ${node.any[0]?.message ?? node.failureSummary}`) })), [], label)
}

/** Record every movement of visible content that no key or click caused. */
export async function watchShifts(page) {
  await page.addInitScript(() => {
    window.shifts = []
    new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        if (!entry.hadRecentInput) window.shifts.push({ value: entry.value, parts: entry.sources.map((item) => ({
          text: item.node?.textContent?.slice(0, 80), from: item.previousRect.toJSON(), to: item.currentRect.toJSON() })) })
      }
    }).observe({ type: 'layout-shift', buffered: true })
  })
}

export async function still(page, label) {
  const shifts = await page.evaluate(() => window.shifts)
  const total = shifts.reduce((sum, item) => sum + item.value, 0)
  assert.ok(total < .001, `${label} moved by ${total}: ${JSON.stringify(shifts)}`)
  return total
}

/** A movement is reported with the next frame. */
export const drawn = (page) => page.evaluate(() => new Promise((resolve) => { requestAnimationFrame(() => setTimeout(resolve, 50)) }))

/** The page is as wide as its window, and no text is cut at the edge of the screen or of a box that hides the rest. */
export async function fits(page, label, { shortened = false } = {}) {
  const found = await page.evaluate((shortened) => {
    const { scrollWidth, clientWidth } = document.documentElement
    const cut = []
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
    for (let text = walker.nextNode(); text; text = walker.nextNode()) {
      const holder = text.parentElement
      if (!text.data.trim() || !holder.checkVisibility({ visibilityProperty: true }) || holder.closest('.sr-only, .skip-link')) continue
      // Hidden on purpose at this width, but still read aloud.
      if (getComputedStyle(holder).clipPath === 'inset(50%)') continue
      const range = document.createRange()
      range.selectNodeContents(text)
      let { left, right } = range.getBoundingClientRect()
      let [from, to] = [0, clientWidth]
      for (let box = holder; box !== document.body; box = box.parentElement) {
        const style = getComputedStyle(box)
        // A frame that scrolls shows the rest on request.
        if (/auto|scroll/.test(style.overflowX) || shortened && style.textOverflow === 'ellipsis') { left = from; right = to; break }
        if (/hidden|clip/.test(style.overflowX)) {
          const edge = box.getBoundingClientRect()
          from = Math.max(from, edge.left)
          to = Math.min(to, edge.right)
        }
      }
      if (left < from - 1 || right > to + 1) cut.push(`${text.data.trim().slice(0, 60)} (${Math.round(left)} to ${Math.round(right)} in ${from} to ${to})`)
    }
    return { over: scrollWidth - clientWidth, cut }
  }, shortened)
  assert.ok(found.over <= 0, `${label}: horizontal page overflow of ${found.over}px`)
  assert.deepEqual(found.cut, [], `${label}: text is cut`)
}

/** Walk through a page with the Tab key: every control gets the focus once, in view and with a visible mark. */
export async function tabThrough(page, label) {
  const wanted = await page.evaluate(() => {
    const controls = [...document.querySelectorAll('a[href], button, input, select, textarea, summary, [tabindex="0"]')]
      .filter((item) => !item.disabled && item.checkVisibility({ visibilityProperty: true }))
    controls.forEach((item, index) => { item.dataset.stop = index })
    return controls.length
  })
  const seen = new Set()
  await page.evaluate(() => { document.activeElement?.blur(); window.scrollTo(0, 0) })
  for (let press = 0; press < wanted; press++) {
    await page.keyboard.press('Tab')
    const stop = await page.evaluate(() => {
      const item = document.activeElement
      const style = getComputedStyle(item)
      const box = item.getBoundingClientRect()
      return { stop: item.dataset.stop, name: item.outerHTML.slice(0, 120),
        marked: (style.outlineStyle !== 'none' && parseFloat(style.outlineWidth) >= 1) || style.boxShadow !== 'none',
        inView: box.bottom > 0 && box.top < window.innerHeight && box.right > 0 && box.left < window.innerWidth }
    })
    assert.ok(stop.stop !== undefined, `${label}: the focus left the page after ${press} of ${wanted} controls`)
    assert.ok(stop.marked, `${label}: no visible focus on ${stop.name}`)
    assert.ok(stop.inView, `${label}: the focus is outside the screen on ${stop.name}`)
    seen.add(stop.stop)
  }
  assert.equal(seen.size, wanted, `${label}: some controls cannot be reached with the keyboard`)
  return wanted
}

/** Answers of a server in a chosen condition, without a server. `gate` holds every answer back until it opens. */
const versions = ['1.3.2', '1.8.0']
const answers = { '/healthz': { status: 'ok', build_id: 'controlled' }, '/v1/versions': { versions },
  '/readyz': { status: 'ready', build_id: 'controlled', index_version: 'controlled', versions } }
export async function controlServer(page, mode) {
  const server = { mode, gate: null, open: () => {}, hold: () => { server.gate = new Promise((resolve) => { server.open = resolve }) } }
  await page.route(API + '/**', async (route) => {
    await server.gate
    if (server.mode === 'starting') return route.abort()
    const headers = { 'Access-Control-Allow-Origin': FRONTEND }
    if (server.mode === 'unavailable') return route.fulfill({ status: 503, headers, json: {
      request_id: 'a'.repeat(32), code: 'index_unavailable', message: 'No index' } })
    return route.fulfill({ headers, json: answers[new URL(route.request().url()).pathname] })
  })
  return server
}

/** Requests that a page may make: its own files and the four addresses of the API. */
const API_PATHS = ['/healthz', '/readyz', '/v1/versions', '/v1/investigations']
function allowed(url) {
  const { origin, protocol, pathname, search } = new URL(url)
  return origin === FRONTEND || ['data:', 'blob:'].includes(protocol) || (origin === API && API_PATHS.includes(pathname) && !search)
}

/**
 * One page in a context of its own, so that many can run beside each other. Whatever a check looks at, the page must
 * have no error and must ask no other host.
 */
export async function visit(browser, hash, { width = 1280, height = 800, scale = 1, font = 'normal', reducedMotion = 'reduce', prepare } = {}, run) {
  const label = `${nameOf(hash)} at ${width}px`
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: scale, reducedMotion })
  try {
    if (FONTS[font]) await context.addInitScript((css) => {
      const sheet = new CSSStyleSheet()
      sheet.replaceSync(css)
      document.adoptedStyleSheets = [sheet]
    }, FONTS[font])
    const page = await context.newPage()
    const errors = []
    const foreign = []
    const requests = []
    page.on('pageerror', (error) => errors.push(error.message))
    page.on('request', (request) => {
      requests.push(request)
      if (!allowed(request.url())) foreign.push(request.url())
    })
    await watchShifts(page)
    const prepared = await prepare?.(page, context)
    // Not until everything is loaded, because some checks hold a file back.
    await page.goto(FRONTEND + '/' + hash, { waitUntil: 'domcontentloaded' })
    const result = await run(page, { context, requests, prepared, label })
    assert.deepEqual(errors, [], `${label}: page errors`)
    assert.deepEqual(foreign, [], `${label}: requests to another address`)
    return result
  } finally { await context.close() }
}

/** The heading and the data of a page are there. */
export async function arrived(page, { hash, title, content }, label = nameOf(hash)) {
  await shown(page, heading(page, title), label)
  await shown(page, content(page), label)
  await page.evaluate(() => document.fonts.ready)
  await drawn(page)
}

/** Run checks beside each other, all of them, and then report every failure. */
export async function together(jobs, limit) {
  const waiting = [...jobs]
  const failures = []
  await Promise.all(Array.from({ length: limit }, async () => {
    while (waiting.length) {
      const [name, job] = waiting.shift()
      const began = performance.now()
      try { check(`${await job() || name} (${((performance.now() - began) / 1000).toFixed(1)} s)`) } catch (error) {
        failures.push(new Error(`${name}: ${error.message}`, { cause: error }))
        console.log('FAIL', name, '\n', error.message)
      }
    }
  }))
  if (failures.length) throw new Error(`${failures.length} failed: ${failures.map((error) => error.message.split('\n')[0]).join(' | ')}`)
}
