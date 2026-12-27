// Real browser and local Uvicorn verification. Controlled network cases are separate and say so.
// `--preview` checks the built site. `--only=widths,menu` runs some parts, for work on a page.
import assert from 'node:assert/strict'
import { access, rm } from 'node:fs/promises'
import { availableParallelism } from 'node:os'
import path from 'node:path'
import { chromium } from '@playwright/test'
import { createServer, preview } from 'vite'
import { answerJobs, controlledChecks, debuggerChecks, startupRecoveryChecks } from './debugger.mjs'
import { focusJobs } from './focus.mjs'
import { labChecks } from './lab.mjs'
import { fontJobs, sizeCheck, speedCheck } from './limits.mjs'
import { accessJobs, savedViewJobs, troubleJobs, widthJobs } from './pages.mjs'
import { backgroundJobs, headerJobs, menuJobs } from './shell.mjs'
import { startJobs } from './start.mjs'
import { API, FRONTEND, FRONTEND_DIR, PAGES, WEB_PORT, arrived, backendStops, builtCopy, check, production, python, startBackend, stopBackend, together, visit,
  webPortFree } from './support.mjs'

// These need no server, so they run beside each other while nothing answers at its address.
const saved = { views: savedViewJobs, start: startJobs, trouble: troubleJobs, focus: focusJobs, widths: widthJobs, access: accessJobs, header: headerJobs, menu: menuJobs,
  background: backgroundJobs, fonts: fontJobs }
const PARTS = ['debugger', 'answers', 'lab', ...Object.keys(saved), 'size', 'speed', 'recovery']
const only = process.argv.find((item) => item.startsWith('--only='))?.slice(7).split(',') ?? PARTS
const wanted = (part) => only.includes(part)
const pages = Math.max(2, Math.min(6, Math.floor(availableParallelism() / 2)))

async function main() {
  assert.deepEqual(only.filter((part) => !PARTS.includes(part)), [], `Known parts: ${PARTS}`)
  await access(python)
  await webPortFree()
  let viteServer
  let browser
  let copy
  try {
    if (production) copy = await builtCopy()
    // Two development servers must not write into one cache.
    const cacheDir = path.join(FRONTEND_DIR, 'node_modules', WEB_PORT === 5173 ? '.vite' : `.vite-${WEB_PORT}`)
    process.env.VITE_API_BASE_URL = API
    const config = { root: FRONTEND_DIR, configFile: path.join(FRONTEND_DIR, 'vite.config.ts') }
    // Without watching, so that a file that is saved meanwhile does not reload the pages.
    viteServer = production ? await preview({ ...config, build: { outDir: copy } })
      : await createServer({ ...config, cacheDir, server: { hmr: false, watch: null } })
    if (!production) await viteServer.listen()
    check(`real Vite ${production ? 'production preview' : 'development server'} at ${FRONTEND}`)
    // With the scroll bar of a computer, because it takes a part of the width.
    const installed = process.env.DEVRESOLVE_BROWSER
    browser = await chromium.launch({ ...(installed ? { executablePath: installed } : { channel: 'chrome' }), headless: true, ignoreDefaultArgs: ['--hide-scrollbars'] })
    check(`browser ${browser.version()}`)
    if (production && wanted('size')) await sizeCheck(copy)

    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } })
    await context.grantPermissions(['clipboard-read', 'clipboard-write'], { origin: FRONTEND })
    if (['debugger', 'answers', 'lab'].some(wanted)) await startBackend()
    if (wanted('debugger')) {
      const answer = await debuggerChecks(context)
      if (!production) await controlledChecks(context, answer)
    }
    if (wanted('lab')) await labChecks(context)
    if (wanted('answers')) await together(answerJobs(browser), pages)

    await stopBackend()
    // The first visit makes the development server prepare all files. The visits after it are quick.
    await visit(browser, '', {}, (page) => arrived(page, PAGES[0]))
    const jobs = []
    for (const [part, make] of Object.entries(saved)) if (wanted(part)) jobs.push(...await make(browser))
    await together(jobs, pages)
    if (wanted('speed')) await speedCheck(browser)
    if (wanted('recovery')) await startupRecoveryChecks(context)
    await context.close()
  } finally {
    if (browser) await browser.close()
    if (viteServer) await viteServer.close()
    if (copy) await rm(copy, { recursive: true, force: true })
    await stopBackend()
  }
  const part = only === PARTS ? '' : `, only ${only}`
  console.log(`Browser verification complete (${production ? 'production preview' : 'development'}${part}, ${backendStops} graceful backend shutdowns).`)
}

main().catch((error) => { console.error(error.message); process.exitCode = 1 })
