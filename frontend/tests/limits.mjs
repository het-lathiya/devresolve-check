// Fonts, sizes and speed.
import assert from 'node:assert/strict'
import { readdir, readFile } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { gzipSync } from 'node:zlib'
import { PAGES, arrived, check, drawn, fits, nameOf, still, visit } from './support.mjs'

const [START] = PAGES
const main = 'main:not([hidden])'
const isFont = (url) => url.pathname.endsWith('.woff2')

/** The fonts that the browser really used for the letters of one element, and whether the site delivered them. */
async function fontsOf(page, context, place) {
  const session = await context.newCDPSession(page)
  try {
    await session.send('DOM.enable')
    await session.send('CSS.enable')
    const { root } = await session.send('DOM.getDocument')
    const { nodeId } = await session.send('DOM.querySelector', { nodeId: root.nodeId, selector: place })
    const { fonts } = await session.send('CSS.getPlatformFontsForNode', { nodeId })
    return fonts.map((font) => `${font.familyName}${font.isCustomFont ? '' : ' of the computer'}`)
  } finally { await session.detach() }
}
/** Place and size of everything on the page. */
const shape = (page) => page.evaluate((main) => [...document.querySelectorAll(`.site-header *, ${main}, ${main} *, .site-footer *`)].map((item) => {
  const { x, y, width, height } = item.getBoundingClientRect()
  return { name: `${item.tagName} ${item.className.baseVal ?? item.className}`, box: [x, y, width, height] }
}), main)

export function fontJobs(browser) {
  const jobs = [['fonts of a normal visit', () => visit(browser, '', {}, async (page, { context, requests }) => {
    await arrived(page, START)
    // A font that needs longer than a tenth of a second is used from the next visit on, so that no text changes in view.
    await page.reload()
    await arrived(page, START)
    assert.deepEqual(await fontsOf(page, context, `${main} h1 span`), ['Instrument Sans'])
    assert.deepEqual(await fontsOf(page, context, `${main} .hero-text`), ['Instrument Sans'])
    assert.deepEqual(await fontsOf(page, context, `${main} .window-answer code`), ['Geist Mono'])
    const files = requests.filter((request) => isFont(new URL(request.url()))).map((request) => new URL(request.url()).pathname.split('/').at(-1))
    assert.equal(new Set(files).size, 2, `Font files: ${files}`)
    return `fonts of a normal visit: both from this site, ${files.length} files`
  })]]
  for (const width of [1280, 360]) for (const item of PAGES) {
    jobs.push([`slow fonts on the ${nameOf(item.hash)} at ${width}px`, () => {
      let send
      const sent = new Promise((resolve) => { send = resolve })
      let asked = 0
      return visit(browser, item.hash, { width, prepare: (page) => page.route(isFont, async (route) => { asked++; await sent; await route.continue() }) }, async (page, { label }) => {
        // Not `arrived`, which waits for the fonts.
        await item.content(page).waitFor({ timeout: 10_000 })
        await delay(500)
        const before = await shape(page)
        assert.ok(asked > 0 && before.length > 30)
        send()
        await page.evaluate(() => document.fonts.ready)
        await delay(300)
        const after = await shape(page)
        assert.equal(after.length, before.length)
        // The letters of the two fonts are equally wide but for a tiny rest, so a part may differ by less than one pixel.
        const moved = after.map(({ name, box }, index) => ({ name, box, by: Math.max(...box.map((value, side) => Math.abs(value - before[index].box[side]))) }))
        assert.deepEqual(moved.filter(({ by }) => by >= 1), [], `${label}: parts that moved when the fonts arrived`)
        await still(page, `${label} with slow fonts`)
        return `CONTROLLED slow fonts on the ${label}: ${before.length} parts keep their place, the largest difference is ${Math.max(...moved.map(({ by }) => by)).toFixed(2)}px`
      })
    }], [`missing fonts on the ${nameOf(item.hash)} at ${width}px`, () => visit(browser, item.hash, { width, prepare: (page) => page.route(isFont, (route) => route.abort()) }, async (page, { label }) => {
      await item.content(page).waitFor({ timeout: 10_000 })
      await page.evaluate(() => document.fonts.ready)
      await drawn(page)
      await fits(page, `${label} without fonts`)
      await still(page, `${label} without fonts`)
      return `CONTROLLED missing fonts on the ${label}: complete, nothing moves or is cut`
    })])
  }
  return jobs
}

/** What a visitor downloads. 1 KB is 1000 bytes here, the smaller of the two usual meanings. */
export async function sizeCheck(folder) {
  const files = (await readdir(folder, { recursive: true, withFileTypes: true })).filter((item) => item.isFile()).map((item) => path.join(item.parentPath, item.name))
  const sum = async (ending, pack) => {
    const found = await Promise.all(files.filter((file) => file.endsWith(ending)).map(async (file) => pack(await readFile(file)).length))
    assert.ok(found.length, `No ${ending} file in the build`)
    return found.reduce((all, size) => all + size, 0) / 1000
  }
  for (const [ending, limit, pack] of [['.js', 140, gzipSync], ['.css', 14, gzipSync], ['.woff2', 60, (content) => content]]) {
    const size = await sum(ending, pack)
    assert.ok(size <= limit, `${ending} files: ${size.toFixed(1)} KB, allowed are ${limit} KB`)
    check(`size of all ${ending} files ${size.toFixed(1)} KB of ${limit} KB${pack === gzipSync ? ', compressed' : ''}`)
  }
}

/** The start page on a processor that is four times slower. Nothing else may run at the same time. */
export async function speedCheck(browser) {
  await visit(browser, '', { width: 1360, reducedMotion: 'no-preference', prepare: async (page, context) => {
    await page.addInitScript(() => {
      window.frames = []
      window.tasks = []
      const request = window.requestAnimationFrame.bind(window)
      window.requestAnimationFrame = (call) => request((now) => {
        // The layout that the page still has to do belongs to the page. Without this line the first frame that reads a size pays for it.
        void document.documentElement.clientWidth
        const began = performance.now()
        call(now)
        window.frames.push({ began, took: performance.now() - began })
      })
      new PerformanceObserver((list) => { for (const { startTime, duration } of list.getEntries()) window.tasks.push({ began: startTime, took: duration }) })
        .observe({ type: 'longtask', buffered: true })
    })
    const session = await context.newCDPSession(page)
    await session.send('Emulation.setCPUThrottlingRate', { rate: 4 })
  } }, async (page) => {
    await arrived(page, START)
    await delay(2000)
    const marks = [await page.evaluate(() => performance.now())]
    for (let part = 0; part < 3; part++) {
      await delay(6000)
      marks.push(await page.evaluate(() => performance.now()))
    }
    // The browser reports a task a moment after its end.
    await drawn(page)
    const { frames, tasks } = await page.evaluate(() => ({ frames: window.frames, tasks: window.tasks }))
    const within = (list, from, to = Infinity) => list.filter((one) => one.began > from && one.began <= to)
    const longest = (list) => Math.max(0, ...list.map((one) => one.took))
    const windows = marks.slice(1).map((to, part) => ({ frames: within(frames, marks[part], to), tasks: within(tasks, marks[part], to) }))
    for (const [part, { frames }] of windows.entries()) {
      // Only frames in which the background draws take noticeable time.
      assert.ok(frames.length > 20, `Only ${frames.length} frames in window ${part + 1} of six seconds`)
      assert.ok(longest(frames) < 50, `A frame of the background took ${longest(frames).toFixed(1)} ms`)
    }
    // A shared computer now and then stops a page for a moment, and the cause of such a single task is unknown. A page that
    // is slow itself is slow in most windows.
    const found = windows.map(({ tasks }, part) => `window ${part + 1}: ${tasks.map((task) => Math.round(task.took)).join(', ') || 'none'}`).join('; ')
    assert.ok(windows.filter(({ tasks }) => tasks.length).length < 2, `Tasks of more than 50 ms in two of three windows, in ms. ${found}`)
    assert.ok(windows.every(({ tasks }) => longest(tasks) <= 200), `A task of more than 200 ms, in ms. ${found}`)
    const early = (list) => list.filter((one) => one.began <= marks[0])
    check(`start page with a four times slower processor: ${windows.map(({ frames }) => frames.length).join(', ')} frames in three windows of 6 s, the longest ${longest(windows.flatMap(({ frames }) => frames)).toFixed(1)} ms (while loading ${longest(early(frames)).toFixed(1)} ms, no limit), tasks over 50 ms: ${found} (while loading: ${early(tasks).map((task) => Math.round(task.took)).join(', ') || 'none'} ms)`)
  })
}
