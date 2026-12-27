// The keyboard focus after a button that goes away or cannot be used for a while when it is pressed.
import assert from 'node:assert/strict'
import { setTimeout as delay } from 'node:timers/promises'
import { API, PAGES, arrived, controlServer, drawn, expect, nameOf, publicFile, serverSays, still, visit } from './support.mjs'

const main = 'main:not([hidden])'
const lab = PAGES.find((item) => item.hash === '#lab')
const title = (page) => page.locator(`${main} h1`)
const button = (page, name) => page.getByRole('button', { name, exact: true })
const LARGE = { width: 1360, height: 1200 }
// Here the button is only in view after some scrolling.
const SMALL = { width: 360, height: 500 }

/** Every place that got the focus, and every scroll of the window. */
const watchFocus = (page) => page.addInitScript(() => {
  window.focused = []
  window.scrolls = 0
  document.addEventListener('focusin', ({ target }) => window.focused.push(target.id || target.textContent), true)
  window.addEventListener('scroll', () => { window.scrolls++ })
})

/** A file that arrives or fails when the check says so. */
async function heldFile(page, file) {
  await watchFocus(page)
  const asked = []
  await page.route('**/' + file, (route) => { asked.push(route) })
  return async (arrives) => {
    await expect.poll(() => asked.length).toBe(1)
    const route = asked.pop()
    await (arrives ? route.continue() : route.fulfill({ status: 404, body: '' }))
  }
}

/** From now on the window must not scroll, and no part may move by itself. */
async function watchWindow(page) {
  await drawn(page)
  const position = () => page.evaluate(() => [window.scrollX, window.scrollY, window.scrolls])
  await page.evaluate(() => { window.scrolls = 0; window.shifts = [] })
  const before = await position()
  return { top: before[1], unmoved: async (label) => {
    await drawn(page)
    assert.deepEqual(await position(), before, `${label}: the window has scrolled`)
  } }
}

async function press(page, place, key = 'Enter', { held = false } = {}) {
  await place.focus()
  await expect(place).toBeFocused()
  const view = await watchWindow(page)
  await (held ? page.keyboard.down(key) : page.keyboard.press(key))
  return view
}

/** A key that is held down repeats, now on the place that has the new focus. It must press nothing there. */
async function repeat(page, place, label) {
  for (let times = 0; times < 3; times++) await page.keyboard.down('Enter')
  await delay(100)
  await page.keyboard.up('Enter')
  await expect(place, `${label}, with the key held down`).toBeFocused()
}

/** The place has the focus, and its mark is there and not cut by a box around it. `inView`: all of the mark is on the screen. */
async function marked(page, place, label, inView) {
  await expect(place, label).toBeFocused()
  const { visible, cut, onScreen } = await place.evaluate((item) => {
    const { outlineStyle, outlineWidth, outlineOffset, outlineColor } = getComputedStyle(item)
    const room = parseFloat(outlineWidth) + parseFloat(outlineOffset)
    const box = item.getBoundingClientRect()
    const mark = { left: box.left - room, right: box.right + room, top: box.top - room, bottom: box.bottom + room }
    const inside = (edge) => mark.left >= edge.left && mark.right <= edge.right && mark.top >= edge.top && mark.bottom <= edge.bottom
    const cut = []
    for (let holder = item.parentElement; holder !== document.body; holder = holder.parentElement) {
      if (getComputedStyle(holder).overflow !== 'visible' && !inside(holder.getBoundingClientRect())) cut.push(holder.className)
    }
    const { clientWidth, clientHeight } = document.documentElement
    return { cut, visible: outlineStyle !== 'none' && parseFloat(outlineWidth) >= 2 && !/, 0\)$|transparent/.test(outlineColor),
      onScreen: inside({ left: 0, right: clientWidth, top: 0, bottom: clientHeight }) }
  })
  assert.ok(visible, `${label}: no visible focus`)
  assert.deepEqual(cut, [], `${label}: the mark of the focus is cut`)
  if (inView) assert.ok(onScreen, `${label}: the mark of the focus is outside the screen`)
}

const nowhere = (page, label) => page.evaluate(() => document.activeElement === document.body)
  .then((free) => assert.ok(free, `${label}: the focus must stay where the visitor left it`))

const boxOf = (place) => place.evaluate((item) => JSON.stringify(item.getBoundingClientRect()))

export async function focusJobs(browser) {
  const site = await publicFile('data/site.json')
  const named = `#results/${site.tables[1].id}`
  // Address, file, name of the button, title of the message and what has the focus after a success.
  const lost = 'The data of this page is missing'
  const inLab = { hash: '#lab', file: 'migration-sample.json', name: 'Retry sample', problem: 'Sample report unavailable', goal: title, content: lab.content }
  const onPage = (hash, file, goal = title) => ({ hash, file, goal, name: 'Try again', problem: lost,
    content: PAGES.find((item) => item.hash === hash.split('/')[0]).content })
  const pages = [onPage('', 'data/site.json'), onPage('#changes', 'data/catalog.json'), onPage('#results', 'data/site.json'),
    onPage(named, 'data/site.json', (page) => page.locator(named.replace('/', '-')))]

  /** The first load has failed. An address with a part then goes to the heading, one moment later. */
  const failed = async (page, { hash, problem }) => {
    await expect(page.getByRole('heading', { name: problem, exact: true })).toBeVisible()
    if (hash === named) await expect(title(page)).toBeFocused()
  }

  const inLoadedLab = async (run) => {
    for (const size of [{ width: 1360, height: 2200 }, SMALL]) {
      const large = size.width === 1360
      await visit(browser, '#lab', { ...size, prepare: watchFocus }, async (page, { label }) => {
        await arrived(page, lab)
        await run(page, { label, large, key: large ? 'Enter' : 'Space' })
        await still(page, label)
      })
    }
  }

  /** Its row in the list is as high with a decision as without one, so the list above the button keeps its height. */
  const approve = async (page) => {
    await page.getByRole('button', { name: /Clustering semantics changed/ }).press('Enter')
    await expect(page.locator('#lab-detail-heading')).toBeFocused()
    await button(page, 'Approve').press('Enter')
    await expect(page.locator('.lab-decision')).toHaveText('Approved')
  }

  const retried = async (item) => {
    const { hash, file, name, problem, content, goal } = item
    for (const size of [LARGE, SMALL]) {
      const large = size === LARGE
      await visit(browser, hash, { ...size, prepare: (page) => heldFile(page, file) }, async (page, { label, prepared: answer }) => {
        const message = page.getByRole('heading', { name: problem, exact: true })
        const wait = page.locator(`${main} .page-wait`)
        const again = button(page, name)
        await answer(false)
        await failed(page, item)
        for (const round of ['first', 'second']) {
          const held = round === 'first'
          const { top, unmoved } = await press(page, again, held ? 'Enter' : 'Space', { held })
          if (!large) assert.ok(top > 0, `${label}: nothing to scroll`)
          await expect(wait).toBeVisible()
          await answer(false)
          await expect(message).toBeVisible()
          await marked(page, again, `${label}, after the ${round} failed retry`, true)
          if (held) {
            await repeat(page, again, label)
            await expect(message).toBeVisible()
          }
          await unmoved(`${label}, after the ${round} failed retry`)
        }
        const { unmoved } = await press(page, again)
        await expect(wait).toBeVisible()
        // The browser forgives a movement in the first half second after a key. This answer comes later.
        await delay(600)
        await answer(true)
        await expect(content(page)).toBeVisible()
        // The address of a part asks for a jump to it, as in a first load.
        await marked(page, goal(page), `${label}, after a retry that worked`, large || goal !== title)
        if (goal === title) await unmoved(`${label}, after a retry that worked`)
        // In a scrolled window the footer is in view, and the new content above it moves it down.
        if (large && goal === title) await still(page, label)
        if (hash !== '#results') return
        // A link after the retry works as always.
        const [{ id }] = site.tables
        await page.locator(`nav[aria-label="Studies"] a[href="#results/${id}"]`).press('Enter')
        await expect(page.locator(`#results-${id}`)).toBeFocused()
      })
    }
  }

  /** While the file is on the way the visitor gives the focus to something else, or takes it away again. */
  const movedOn = async (item) => {
    const { hash, file, name, problem, content, goal } = item
    for (const arrives of [false, true]) for (const stays of [true, false]) {
      await visit(browser, hash, { ...LARGE, prepare: (page) => heldFile(page, file) }, async (page, { label, prepared: answer }) => {
        const where = `${label}, the retry ${arrives ? 'worked' : 'failed'}, the visitor ${stays ? 'went elsewhere' : 'went elsewhere and left'}`
        const message = page.getByRole('heading', { name: problem, exact: true })
        await answer(false)
        await failed(page, item)
        await press(page, button(page, name))
        await expect(page.locator(`${main} .page-wait`)).toBeVisible()
        await page.keyboard.press('Shift+Tab')
        const chosen = await page.evaluateHandle(() => document.activeElement)
        assert.notEqual(await chosen.evaluate((item) => item.tagName), 'BODY', where)
        if (!stays) await page.evaluate(() => document.activeElement.blur())
        const { unmoved } = await watchWindow(page)
        await answer(arrives)
        await expect(arrives ? content(page) : message).toBeVisible()
        await delay(300)
        if (stays) assert.ok(await chosen.evaluate((item) => item === document.activeElement), `${where}: the focus was taken away`)
        else await nowhere(page, where)
        await unmoved(where)
        if (arrives) return
        // The next press counts again.
        await press(page, button(page, name))
        await answer(true)
        await expect(goal(page), where).toBeFocused()
      })
    }
  }
  const firstLoad = async ({ hash, file, problem, content }) => {
    for (const arrives of [false, true]) await visit(browser, hash, { ...LARGE, prepare: (page) => heldFile(page, file) }, async (page, { label, prepared: answer }) => {
      await answer(arrives)
      await expect(arrives ? content(page) : page.getByRole('heading', { name: problem, exact: true })).toBeVisible()
      await delay(300)
      await nowhere(page, `${label}, first load`)
      assert.deepEqual(await page.evaluate(() => window.focused), [], `${label}, first load`)
    })
  }
  /** The visitor leaves the page while the file is on the way, and comes back after the answer. */
  const leftPage = async ({ hash, file, name, problem, content }) => {
    for (const arrives of [false, true]) await visit(browser, hash, { ...LARGE, prepare: (page) => heldFile(page, file) }, async (page, { label, prepared: answer }) => {
      const message = page.getByRole('heading', { name: problem, exact: true })
      const how = page.getByRole('heading', { name: 'How it works', exact: true })
      await answer(false)
      await expect(message).toBeVisible()
      await press(page, button(page, name))
      await page.evaluate(() => { window.focused = []; window.location.hash = '#how' })
      await expect(how).toBeFocused()
      await answer(arrives)
      await delay(300)
      await expect(how).toBeFocused()
      await page.goBack()
      // The lab has its answer already. Another page asks again when it opens after a failure.
      if (!arrives && hash !== '#lab') await answer(false)
      await expect(arrives ? content(page) : message).toBeVisible()
      await delay(300)
      await expect(title(page)).toBeFocused()
      assert.equal(await page.evaluate(() => window.focused.length), 2, `${label}, after another page: only the two headings get the focus`)
    })
  }
  /** The address of a part waits for its file, so nothing else takes the focus before the visitor is back in the lab. */
  const leftLab = () => visit(browser, inLab.hash, { ...LARGE, prepare: async (page) => {
    await page.route('**/data/site.json', () => {})
    return heldFile(page, inLab.file)
  } }, async (page, { prepared: answer }) => {
    await answer(false)
    await failed(page, inLab)
    await press(page, button(page, inLab.name))
    await page.evaluate((hash) => { window.focused = []; window.location.hash = hash }, named)
    await expect(page.locator('main.page-results')).toBeVisible()
    await answer(false)
    await expect(page.locator('main.page-lab .page-problem')).toHaveCount(1)
    await page.goBack()
    await expect(title(page)).toBeFocused()
    assert.deepEqual(await page.evaluate(() => window.focused), ['lab-heading'], 'Back in the lab, the old press took the focus')
  })

  return [
    ['focus after "Clear decision"', async () => {
      await inLoadedLab(async (page, { label, large, key }) => {
        const target = page.locator('#lab-review-heading')
        await approve(page)
        const box = await boxOf(target)
        const { top, unmoved } = await press(page, button(page, 'Clear decision'), key)
        assert.equal(top > 0, !large)
        await marked(page, target, label, true)
        await unmoved(label)
        await expect(target).toHaveText('Your decision')
        await expect(page.locator('.lab-decision')).toHaveText('Pending')
        await expect(button(page, 'Clear decision')).toHaveCount(0)
        assert.equal(await boxOf(target), box, `${label}: the heading has moved`)
        // The walk goes on from there.
        await page.keyboard.press('Tab')
        await expect(button(page, 'Approve')).toBeFocused()
      })
      return 'focus after "Clear decision": the heading of the decision'
    }],
    ['focus after "Clear sample review decisions"', async () => {
      for (const size of [{ width: 1360, height: 768 }, { width: 390, height: 844 }, { width: 360, height: 500 }]) for (const edge of ['end', 'start']) {
        await visit(browser, '#lab', { ...size, prepare: watchFocus }, async (page, { label }) => {
          await arrived(page, lab)
          const where = `${label}, the button at the ${edge} of the screen`
          const clear = button(page, 'Clear sample review decisions')
          const message = page.locator('.lab-actions [role=status]')
          for (const key of ['Enter', 'Space']) {
            await approve(page)
            // First a decision for every finding: no row of the list may be higher with one.
            if (key === 'Enter') for (const row of await page.locator('.lab-row').all()) {
              await row.click()
              await button(page, 'Not sure').click()
            }
            await expect(page.getByText(`${key === 'Enter' ? 14 : 1} of 14 reviewed`, { exact: true })).toBeVisible()
            // A decision made after clearing: the old message would be wrong.
            await expect(message).toHaveText('')
            await clear.evaluate((item, block) => {
              item.focus({ preventScroll: true })
              item.scrollIntoView({ block })
              // Room for the mark of the focus.
              window.scrollBy(0, block === 'end' ? 24 : -24)
            }, edge)
            const height = () => page.evaluate(() => document.documentElement.scrollHeight)
            const before = await height()
            const { top, unmoved } = await press(page, clear, key)
            assert.ok(top > 0, `${where}: nothing to scroll`)
            await expect(page.getByText('0 of 14 reviewed', { exact: true })).toHaveRole('status')
            await marked(page, message, where, true)
            await expect(message).toHaveText('Decisions cleared. 0 of 14 reviewed')
            await unmoved(where)
            assert.equal(await height(), before, `${where}: the page has another height`)
            await expect(clear).toBeDisabled()
          }
          await page.keyboard.press('Tab')
          await expect(page.locator('.lab-about a').first()).toBeFocused()
          await still(page, where)
        })
      }
      return 'focus after "Clear sample review decisions": the message beside the button, in view'
    }],
    ['focus after "Check again"', async () => {
      for (const width of [1360, 360]) await visit(browser, '#debugger', { width, prepare: async (page) => {
        await watchFocus(page)
        return controlServer(page, 'ready')
      } }, async (page, { label, prepared: server, requests }) => {
        const again = button(page, 'Check again')
        const strip = page.locator('.server-strip')
        const checks = () => requests.filter((request) => request.url() === API + '/readyz').length
        await serverSays(page, 'ready')
        const box = await boxOf(strip)
        let wanted = checks()
        for (const key of ['Enter', 'Space']) {
          const held = key === 'Enter'
          server.hold()
          const { unmoved } = await press(page, again, key, { held })
          wanted++
          await serverSays(page, 'checking')
          await marked(page, again, `${label}, while the check runs`, true)
          await expect(again).toHaveAttribute('aria-disabled', 'true')
          assert.equal(await boxOf(strip), box, `${label}: the strip has another size while the check runs`)
          // More presses meanwhile, with the key that is still down, with another one and with the mouse.
          if (held) for (let times = 0; times < 3; times++) await page.keyboard.down(key)
          else await page.keyboard.press('Enter')
          await again.click({ force: true })
          await delay(100)
          assert.equal(checks(), wanted, `${label}: a press during a check started another one`)
          server.open()
          await serverSays(page, 'ready')
          await marked(page, again, `${label}, after the check`, true)
          await expect(again).toHaveAttribute('aria-disabled', 'false')
          if (held) await repeat(page, again, label)
          await delay(100)
          assert.equal(checks(), wanted, `${label}: one press started more than one check`)
          assert.equal(await boxOf(strip), box, `${label}: the strip has another size after the check`)
          await unmoved(label)
        }
        await still(page, label)
      })
      return 'CONTROLLED focus after "Check again": the button keeps it, one check for one press'
    }],
    ['focus after "Show all findings"', async () => {
      await inLoadedLab(async (page, { label, large, key }) => {
        await page.getByLabel('Module').selectOption('cluster')
        await page.getByLabel('File', { exact: true }).selectOption('preprocess.py')
        await expect(page.getByText('No findings match these filters.')).toBeVisible()
        const held = key === 'Enter'
        const { top, unmoved } = await press(page, button(page, 'Show all findings'), key, { held })
        assert.equal(top > 0, !large)
        const chosen = await page.locator('#lab-detail-heading').innerText()
        await marked(page, page.locator('.lab-row').first(), label, true)
        if (held) await repeat(page, page.locator('.lab-row').first(), label)
        await expect(page.locator('#lab-detail-heading')).toHaveText(chosen)
        await unmoved(label)
        await expect(page.getByText('14 of 14 findings', { exact: true })).toBeVisible()
        await page.keyboard.press('Tab')
        await expect(page.locator('.lab-row').nth(1)).toBeFocused()
      })
      return 'focus after "Show all findings": the first finding'
    }],
    ['focus after "Retry sample"', async () => {
      await retried(inLab)
      return 'CONTROLLED focus after "Retry sample": the button after a failure, the heading after a success'
    }],
    ['focus after "Try again"', async () => {
      for (const item of pages) await retried(item)
      return `CONTROLLED focus after "Try again" on ${pages.map(({ hash }) => nameOf(hash)).join(', ')}: the button after a failure, the page after a success`
    }],
    ...[inLab, ...pages].map((item) => [`focus of a visitor who moved on, ${nameOf(item.hash)}`, async () => {
      await movedOn(item)
      // The address of a part moves the focus in a first load too.
      if (item.hash !== named) await firstLoad(item)
      if ([inLab, pages[1]].includes(item)) await leftPage(item)
      if (item === inLab) await leftLab()
      return `CONTROLLED focus of a visitor who moved on, ${nameOf(item.hash)}: it stays there, and a first load leaves it alone`
    }]),
  ]
}
