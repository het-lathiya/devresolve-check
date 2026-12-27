// CONTROLLED answers: the parts around every page. The header, the strip with the server state, the menu and the background.
import assert from 'node:assert/strict'
import { setTimeout as delay } from 'node:timers/promises'
import { API, FONTS, PAGES, SERVER, WIDTHS, accessible, arrived, controlServer, drawn, expect, heading, nameOf, serverSays, still, visit } from './support.mjs'

const HEADER = 68
const [START] = PAGES
const DEBUGGER_PAGE = PAGES.find((item) => item.hash === '#debugger')
const main = 'main:not([hidden])'

/** Take the page through six states of the server. The seventh, without an address, needs a page of its own. */
async function everyState(page, context, server, look) {
  const seen = async (state) => { await serverSays(page, state); await look(state) }
  await seen('checking')
  server.open()
  await seen('starting')
  // Past the time in which the page looks for a waking server.
  await page.clock.fastForward(241_000)
  await seen('unreachable')
  await context.setOffline(true)
  await seen('offline')
  server.mode = 'unavailable'
  server.hold()
  await context.setOffline(false)
  await seen('checking')
  server.open()
  await seen('unavailable')
  await context.setOffline(true)
  server.mode = 'ready'
  await context.setOffline(false)
  await seen('ready')
}
const controlled = async (page) => {
  await page.clock.install()
  const server = await controlServer(page, 'starting')
  server.hold()
  return server
}
/** The program gets a wrong address, as in a site that was built without one. */
const withoutAddress = (page) => page.route((url) => /\/api\/client\.ts$|\/assets\/.*\.js$/.test(url.pathname), async (route) => {
  const response = await route.fetch()
  await route.fulfill({ response, body: (await response.text()).replaceAll(API, 'no address') })
})

/** Places of the header and of the strip, and what must hold in every state by itself. */
const measure = (page) => page.evaluate((main) => {
  const box = (item) => { const { x, y, width, height } = item.getBoundingClientRect(); return { x, y, width, height } }
  const visible = (item) => item?.checkVisibility({ visibilityProperty: true })
  const parts = {}
  for (const name of ['.site-header', '.brand', '.site-header nav', '.header-cta', '.menu-button', '.server-strip', '.server-strip button']) {
    const item = document.querySelector(name)
    if (visible(item)) parts[name] = box(item)
  }
  // Their height may follow their own text, their place may not.
  for (const name of [main, '.input-column', '.result-panel']) {
    const item = document.querySelector(name)
    if (visible(item)) parts[name] = { ...box(item), height: 0 }
  }
  const controls = [...document.querySelectorAll('.site-header a:not(.skip-link), .site-header button')].filter(visible).map(box)
    .sort((a, b) => a.x - b.x)
  const strip = document.querySelector('.server-strip')
  const range = document.createRange()
  if (visible(strip)) range.selectNodeContents(strip.querySelector('[role=status]'))
  return { parts, controls, screen: document.documentElement.clientWidth, over: document.documentElement.scrollWidth - document.documentElement.clientWidth,
    text: visible(strip) ? box(range) : null }
}, main)

function sound({ parts, controls, screen, over, text }, where) {
  const header = parts['.site-header']
  assert.deepEqual([header.y, header.height], [0, HEADER], `${where}: the header is not ${HEADER}px high`)
  assert.ok(over <= 0, `${where}: horizontal page overflow of ${over}px`)
  for (const [index, item] of controls.entries()) {
    assert.ok(item.x >= 0 && item.x + item.width <= screen, `${where}: a part of the header leaves the screen`)
    assert.ok(item.y >= 0 && item.y + item.height <= HEADER, `${where}: a part of the header leaves its line`)
    if (index) assert.ok(controls[index - 1].x + controls[index - 1].width <= item.x + .5, `${where}: two parts of the header lie on each other`)
  }
  if (parts['.menu-button']) assert.ok(parts['.menu-button'].height >= 44, `${where}: the button Menu is too small`)
  if (!text) return
  const strip = parts['.server-strip']
  assert.ok(text.width > 0 && text.x >= strip.x && text.x + text.width <= strip.x + strip.width + .5 &&
    text.y >= strip.y && text.y + text.height <= strip.y + strip.height + .5, `${where}: the text leaves the strip`)
  assert.ok(parts['.server-strip button'].height >= 44, `${where}: the button "Check again" is too small`)
}

export function headerJobs(browser) {
  const jobs = [['widths of the fonts', async () => {
    const lengths = {}
    for (const font of Object.keys(FONTS)) lengths[font] = await visit(browser, '#check', { font }, async (page) => {
      await arrived(page, PAGES.find((item) => item.hash === '#check'))
      return page.locator('nav[aria-label="Main"]').evaluate((nav) => nav.getBoundingClientRect().width)
    })
    assert.ok(lengths.wide > lengths.normal * 1.1 && lengths.spaced > lengths.normal, `The other fonts are not wider: ${JSON.stringify(lengths)}`)
    return `widths of the fonts: the widest needs ${(lengths.wide / lengths.normal).toFixed(2)} times the room`
  }]]
  for (const font of Object.keys(FONTS)) {
    // At every width each state must leave each part where it was in the first state.
    for (const { hash } of [START, DEBUGGER_PAGE]) {
      const name = `header and strip on the ${nameOf(hash)} with a ${font} font`
      jobs.push([name, async () => {
        const first = {}
        const states = new Set()
        const look = (page) => async (state) => {
          states.add(state)
          for (const width of WIDTHS) {
            await page.setViewportSize({ width, height: 800 })
            const found = await measure(page)
            // The body is never narrower than 300 pixels, and at the smallest width the scroll bar takes a part of them.
            if (width === 300) Object.assign(found, { over: 0, screen: 300 })
            const where = `${name}, ${width}px, "${SERVER[state]}"`
            sound(found, where)
            first[width] ??= found.parts
            assert.deepEqual(found.parts, first[width], `${where}: another place than in the first state`)
          }
        }
        await visit(browser, hash, { font, prepare: controlled }, async (page, { context, prepared }) => {
          await expect(heading(page, hash ? 'Debugger' : START.title)).toBeVisible()
          await page.evaluate(() => document.fonts.ready)
          await everyState(page, context, prepared, look(page))
        })
        await visit(browser, hash, { font, prepare: withoutAddress }, async (page) => {
          await serverSays(page, 'configuration')
          await page.evaluate(() => document.fonts.ready)
          await look(page)('configuration')
        })
        assert.deepEqual([...states].sort(), Object.keys(SERVER).sort())
        return `CONTROLLED ${name}: ${states.size} states at ${WIDTHS.length} widths, each part keeps its place`
      }])
    }
    // The browser itself reports a movement while the state changes under the eyes of a visitor.
    for (const width of [320, 345, 360, 390, 768, 860, 1280]) {
      jobs.push([`states at ${width}px with a ${font} font`, () => visit(browser, '#debugger', { font, width, prepare: controlled }, async (page, { context, prepared, label }) => {
        await everyState(page, context, prepared, async (state) => {
          await drawn(page)
          await still(page, `${label} with a ${font} font, "${SERVER[state]}":`)
        })
        return `CONTROLLED states at ${width}px with a ${font} font: no layout shift`
      })])
    }
  }
  for (const width of [1360, 360]) jobs.push([`accessibility of the states at ${width}px`, async () => {
    const states = []
    const look = (page) => async (state) => { await accessible(page, `debugger, "${SERVER[state]}", ${width}px`); states.push(state) }
    await visit(browser, '#debugger', { width, prepare: controlled }, (page, { context, prepared }) => everyState(page, context, prepared, look(page)))
    await visit(browser, '#debugger', { width, prepare: withoutAddress }, async (page) => {
      await serverSays(page, 'configuration')
      await look(page)('configuration')
    })
    assert.deepEqual([...new Set(states)].sort(), Object.keys(SERVER).sort())
    return `CONTROLLED accessibility of all ${Object.keys(SERVER).length} states at ${width}px: axe 0 findings`
  }])
  return jobs
}

export function menuJobs(browser) {
  const jobs = [[320, 'wide'], [360, 'normal'], [860, 'normal']].map(([width, font]) => [`menu at ${width}px`, () => visit(browser, '#check', { width, font }, async (page, { label }) => {
    await arrived(page, PAGES.find((item) => item.hash === '#check'))
    const button = page.getByRole('button', { name: 'Menu', exact: true })
    const menu = page.locator('nav[aria-label="Menu"]')
    const places = () => page.evaluate((main) => ['.site-header', main, `${main} h1`, '.site-footer'].map((name) =>
      JSON.stringify(document.querySelector(name).getBoundingClientRect())), main)
    const closed = async () => {
      await expect(menu).toBeHidden()
      await expect(button).toHaveAttribute('aria-expanded', 'false')
    }
    await closed()
    await expect(page.locator('nav[aria-label="Main"]')).toBeHidden()
    const before = await places()

    // The order of the first stops: skip link, name of the site, button.
    await page.keyboard.press('Tab')
    await expect(page.getByRole('link', { name: 'Skip to content' })).toBeFocused()
    await page.keyboard.press('Tab')
    await expect(page.locator('.brand')).toBeFocused()
    await page.keyboard.press('Tab')
    await expect(button).toBeFocused()
    await page.keyboard.press('Enter')
    await expect(menu).toBeVisible()
    await expect(button).toHaveAttribute('aria-expanded', 'true')
    const controls = await button.getAttribute('aria-controls')
    assert.ok(await menu.evaluate((item, id) => document.getElementById(id)?.contains(item), controls), `${label}: aria-controls names another part`)
    assert.deepEqual(await places(), before, `${label}: the open menu moved the page`)
    await expect(menu.getByRole('link')).toHaveText(['Sample checks', 'Changes', 'Results', 'How it works', 'Migration Lab', 'Debugger'])
    await expect(menu.locator('[aria-current=page]')).toHaveText(['Sample checks'])
    assert.ok((await menu.getByRole('link').evaluateAll((links) => links.map((link) => link.getBoundingClientRect().height))).every((height) => height >= 44))
    await accessible(page, `${label} with the open menu`)

    // Every link is the next stop, on top of the page and visible.
    for (const link of await menu.getByRole('link').all()) {
      await page.keyboard.press('Tab')
      await expect(link).toBeFocused()
      assert.ok(await link.evaluate((item) => {
        const { x, y, width, height } = item.getBoundingClientRect()
        const top = document.elementFromPoint(x + width / 2, y + height / 2)
        return parseFloat(getComputedStyle(item).outlineWidth) >= 1 && item.contains(top)
      }), `${label}: a link of the menu is covered or shows no focus`)
    }
    await page.keyboard.press('Escape')
    await closed()
    await expect(button).toBeFocused()
    assert.deepEqual(await places(), before)

    // Space opens as well. Whatever has the focus after the last link must not lie under the menu.
    await page.keyboard.press('Space')
    await expect(menu).toBeVisible()
    for (let stop = 0; stop < 7; stop++) await page.keyboard.press('Tab')
    assert.ok(await page.evaluate(() => {
      const item = document.activeElement
      const { x, y, width, height } = item.getBoundingClientRect()
      const top = document.elementFromPoint(x + Math.min(width / 2, 20), y + height / 2)
      return item === document.body || item.contains(top) || Boolean(top?.contains(item))
    }), `${label}: the menu covers the control that has the focus`)

    // A choice closes the menu and goes to the heading of the new page.
    await page.evaluate(() => window.scrollTo(0, 0))
    if (await menu.isHidden()) await button.press('Enter')
    await menu.getByRole('link', { name: 'Results' }).press('Enter')
    await expect(heading(page, 'Every result, including the losses')).toBeFocused()
    await closed()
    // The page that is already open.
    await button.press('Enter')
    await menu.getByRole('link', { name: 'Results' }).press('Enter')
    await closed()
    await expect(button).toBeFocused()
    for (const [name, title] of [['Debugger', 'Debugger'], ['Migration Lab', 'Migration Lab']]) {
      await button.press('Enter')
      await menu.getByRole('link', { name }).press('Enter')
      await expect(heading(page, title)).toBeFocused()
      await closed()
    }

    // A window that grows has no place for the menu.
    await button.press('Enter')
    await page.setViewportSize({ width: 1024, height: 800 })
    await expect(menu).toBeHidden()
    await expect(button).toBeHidden()
    await expect(page.locator('nav[aria-label="Main"]')).toBeVisible()
    return `keyboard only: menu at ${width}px with a ${font} font`
  })])
  jobs.push(['links of the wide header', () => visit(browser, '', { width: 861 }, async (page) => {
    await arrived(page, START)
    await expect(page.locator('.menu-button')).toBeHidden()
    const nav = page.locator('nav[aria-label="Main"]')
    await expect(nav.getByRole('link')).toHaveText(['Sample checks', 'Changes', 'Results', 'How it works', 'Migration Lab'])
    await expect(nav.locator('[aria-current]')).toHaveCount(0)
    for (const { hash, title } of PAGES.filter((item) => item.hash && item.hash !== '#debugger')) {
      const link = nav.locator(`a[href="${hash}"]`)
      await link.press('Enter')
      await expect(heading(page, title)).toBeVisible()
      // The heading takes the focus, only the lab leaves it on the link. The next key must not come before that.
      await expect(hash === '#lab' ? link : heading(page, title)).toBeFocused()
      await expect(nav.locator('[aria-current=page]')).toHaveCount(1)
      await expect(link).toHaveAttribute('aria-current', 'page')
      await expect(page.locator('main:visible')).toHaveCount(1)
    }
    const cta = page.locator('.header-cta')
    await expect(cta).toHaveText('Open debugger')
    await cta.press('Enter')
    await expect(heading(page, 'Debugger')).toBeVisible()
    await page.locator('.brand').press('Enter')
    await expect(heading(page, START.title)).toBeVisible()
    return 'keyboard only: every link of the wide header at 861px'
  })])
  // The link of the open page is bold, and a bold word is wider.
  jobs.push(['places of the links on every page', async () => {
    for (const width of [861, 1280]) await visit(browser, '', { width }, async (page) => {
      const nav = page.locator('nav[aria-label="Main"]')
      const places = () => nav.getByRole('link').evaluateAll((links) => links.map((link) => {
        const { x, width } = link.getBoundingClientRect()
        return [link.textContent, x, width]
      }))
      await arrived(page, START)
      await page.evaluate(() => document.fonts.ready)
      const first = await places()
      for (const item of PAGES.filter(({ hash }) => hash)) {
        await page.evaluate((hash) => { window.location.hash = hash }, item.hash)
        await arrived(page, item)
        assert.deepEqual(await places(), first, `${width}px, ${nameOf(item.hash)}: a link has another place than on the start page`)
      }
    })
    return 'places of the links: the same on every page at 861px and 1280px'
  }])
  return jobs
}

/** Counts the pictures that the page draws. All strokes of one call are one picture. */
const countDrawings = (page) => page.addInitScript(() => {
  window.drawings = []
  let open = false
  const proto = CanvasRenderingContext2D.prototype
  for (const name of ['stroke', 'fill', 'fillRect', 'clearRect', 'drawImage', 'putImageData', 'fillText']) {
    const original = proto[name]
    proto[name] = function (...values) {
      if (!open) {
        open = true
        window.drawings.push(performance.now())
        queueMicrotask(() => { open = false })
      }
      return original.apply(this, values)
    }
  }
})
const canvas = (page) => page.locator(`${main} canvas.background`)
const picture = (page) => canvas(page).evaluate((item) => item.toDataURL())
const drawings = (page) => page.evaluate(() => window.drawings.length)
/** Nothing is drawn and no pixel changes for a second. A last picture may still come while the page stops. */
async function stands(page, label) {
  await delay(200)
  const [count, before] = [await drawings(page), await picture(page)]
  await delay(1000)
  assert.equal(await drawings(page) - count, 0, `${label}: the background draws`)
  assert.equal(await picture(page), before, `${label}: the background changes`)
}
async function moves(page, label) {
  const [count, before] = [await drawings(page), await picture(page)]
  await expect.poll(async () => await drawings(page) - count, { message: `${label}: the background does not draw` }).toBeGreaterThan(5)
  assert.notEqual(await picture(page), before, `${label}: the background does not change`)
}
const painted = (page) => canvas(page).evaluate((item) => {
  const { data } = item.getContext('2d').getImageData(0, 0, item.width, item.height)
  return data.some((value) => value > 0)
})

export function backgroundJobs(browser) {
  const button = (page, name) => page.getByRole('button', { name: `${name} background motion`, exact: true })
  const jobs = [['background of the start page', () => visit(browser, '', { reducedMotion: 'no-preference', prepare: countDrawings }, async (page) => {
    await arrived(page, START)
    await expect(canvas(page)).toHaveAttribute('aria-hidden', 'true')
    await moves(page, 'start page')
    const from = await drawings(page)
    const began = Date.now()
    await delay(3000)
    const rate = (await drawings(page) - from) / (Date.now() - began) * 1000
    assert.ok(rate <= 31, `The background draws ${rate.toFixed(1)} times a second`)

    await button(page, 'Pause').press('Enter')
    await expect(button(page, 'Play')).toBeFocused()
    await stands(page, 'after pause')
    // A new size needs a new picture, but no motion.
    await page.setViewportSize({ width: 1000, height: 800 })
    await stands(page, 'after pause and a new size')
    assert.ok(await painted(page))
    await button(page, 'Play').press('Enter')
    await moves(page, 'after play')

    await page.evaluate(() => {
      window.away = true
      Object.defineProperty(document, 'hidden', { configurable: true, get: () => window.away })
      Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => window.away ? 'hidden' : 'visible' })
      document.dispatchEvent(new Event('visibilitychange'))
    })
    await stands(page, 'in a hidden tab')
    await page.evaluate(() => { window.away = false; document.dispatchEvent(new Event('visibilitychange')) })
    await moves(page, 'back in the tab')

    await page.locator('.site-footer').scrollIntoViewIfNeeded()
    await stands(page, 'off screen')
    await page.evaluate(() => window.scrollTo(0, 0))
    await moves(page, 'on screen again')

    await page.emulateMedia({ reducedMotion: 'reduce' })
    await stands(page, 'after the wish for less motion')
    assert.ok(await painted(page))
    return `background of the start page: ${rate.toFixed(1)} pictures a second, and it stands still after pause, in a hidden tab, off screen and with reduced motion`
  })], ['background with reduced motion', async () => {
    // With the wish for less motion no part of any page may be animated.
    for (const item of PAGES) {
      await visit(browser, item.hash, { prepare: countDrawings }, async (page, { label }) => {
        await arrived(page, item)
        assert.ok(await painted(page), `${label}: the background is empty`)
        await stands(page, `${label} with reduced motion`)
        assert.equal(await page.evaluate(() => document.getAnimations().filter((one) => one.playState === 'running').length), 0)
      })
    }
    return `background with reduced motion: painted and still on ${PAGES.length} pages`
  }], ['background of the other pages', async () => {
    for (const item of PAGES.slice(1)) {
      await visit(browser, item.hash, { reducedMotion: 'no-preference', prepare: countDrawings }, async (page, { label }) => {
        await arrived(page, item)
        assert.ok(await painted(page), `${label}: the background is empty`)
        await stands(page, label)
        await expect(page.locator('.background-button')).toHaveCount(0)
      })
    }
    return 'background of the other six pages: painted, still and without a button'
  }], ['page without a canvas', async () => {
    for (const broken of ['return null', 'throw new Error("no canvas")']) {
      await visit(browser, '', { reducedMotion: 'no-preference', prepare: (page) => page.addInitScript((code) => {
        HTMLCanvasElement.prototype.getContext = new Function(code)
      }, broken) }, async (page) => {
        await arrived(page, START)
        await expect(page.locator('canvas.background').first()).toBeAttached()
        // A button that pauses nothing would be a riddle.
        await expect(page.locator('.background-button')).toHaveCount(0)
        await still(page, 'start page without a canvas')
      })
    }
    return 'CONTROLLED start page without a canvas: complete, no error and no pause button'
  }]]
  for (const width of [1360, 861, 860, 360]) {
    jobs.push([`text over the background at ${width}px`, async () => {
      let lowest = Infinity
      for (const item of width === 1360 || width === 360 ? PAGES : [START]) {
        const least = await visit(browser, item.hash, { width, reducedMotion: 'no-preference', prepare: (page) => page.clock.install() }, async (page, { context, label }) => {
          await arrived(page, item)
          const ratios = []
          // The lines need about half a minute until they are where they began.
          for (let moment = 0; moment < (item === START ? 8 : 1); moment++) {
            if (moment) await page.clock.runFor(4000)
            const found = await contrast(page, context)
            assert.ok(found.length >= 2, `${label}: no text was measured`)
            for (const one of found) assert.ok(one.ratio >= one.wanted, `${label}: contrast ${one.ratio.toFixed(2)} for "${one.text}" over the background`)
            ratios.push(...found.map((one) => one.ratio))
          }
          return Math.min(...ratios)
        })
        lowest = Math.min(lowest, least)
      }
      return `text over the background at ${width}px: lowest contrast ${lowest.toFixed(1)}`
    }])
  }
  return jobs
}

/** The contrast of every text that lies directly on the lines, against the worst pixel behind its letters. */
async function contrast(page, context) {
  const texts = await page.evaluate((main) => {
    const hero = document.querySelector(`${main} canvas.background`).parentElement
    hero.dataset.measured = ''
    const found = []
    const walker = document.createTreeWalker(hero, NodeFilter.SHOW_TEXT)
    for (let text = walker.nextNode(); text; text = walker.nextNode()) {
      const holder = text.parentElement
      if (!text.data.trim() || !holder.checkVisibility({ visibilityProperty: true })) continue
      // A part with its own ground lies between the text and the lines.
      let own = false
      for (let box = holder; box !== hero; box = box.parentElement) {
        const { backgroundColor, backgroundImage } = getComputedStyle(box)
        if (backgroundImage !== 'none' || !/^rgba\(.*, 0\)$/.test(backgroundColor)) own = true
      }
      if (own) continue
      const range = document.createRange()
      range.selectNodeContents(text)
      const { color, fontSize, fontWeight } = getComputedStyle(holder)
      const large = parseFloat(fontSize) >= 24 || (parseFloat(fontSize) >= 18.66 && Number(fontWeight) >= 700)
      found.push({ text: text.data.trim().slice(0, 50), color, wanted: large ? 3 : 4.5,
        boxes: [...range.getClientRects()].map(({ x, y, width, height }) => ({ x: x + window.scrollX, y: y + window.scrollY, width, height })) })
    }
    return found
  }, main)
  const cover = await page.addStyleTag({ content: '[data-measured] * { color: transparent !important; }' })
  // The picture is only as large as the band. Its left edge is that of the page.
  const { x, y, width, height } = await page.locator('[data-measured]').boundingBox()
  assert.equal(x, 0)
  const image = (await page.screenshot({ fullPage: true, clip: { x, y, width, height }, animations: 'disabled' })).toString('base64')
  await cover.evaluate((item) => item.remove())
  const reader = await context.newPage()
  try {
    return await reader.evaluate(async ({ image, texts, top }) => {
      const picture = await createImageBitmap(await (await fetch(`data:image/png;base64,${image}`)).blob())
      const paper = new OffscreenCanvas(picture.width, picture.height).getContext('2d')
      paper.drawImage(picture, 0, 0)
      const light = ([r, g, b]) => {
        const [x, y, z] = [r, g, b].map((value) => value / 255).map((value) => value <= .04045 ? value / 12.92 : ((value + .055) / 1.055) ** 2.4)
        return .2126 * x + .7152 * y + .0722 * z
      }
      const ratio = (one, other) => (Math.max(one, other) + .05) / (Math.min(one, other) + .05)
      return texts.map(({ text, color, wanted, boxes }) => {
        const ink = light(color.match(/[\d.]+/g).map(Number))
        let least = Infinity
        for (const { x, y, width, height } of boxes) {
          if (width < 1 || height < 1) continue
          const { data } = paper.getImageData(Math.floor(x), Math.floor(y - top), Math.ceil(width), Math.ceil(height))
          for (let at = 0; at < data.length; at += 4) if (data[at + 3]) least = Math.min(least, ratio(ink, light(data.subarray(at, at + 3))))
        }
        return { text, wanted, ratio: least }
      })
    }, { image, texts, top: y })
  } finally { await reader.close() }
}
