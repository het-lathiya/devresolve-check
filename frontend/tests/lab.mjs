// The Migration Lab: the saved sample report, the filters, the decisions and the exported file.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFile } from 'node:fs/promises'
import path from 'node:path'
import { API, DEBUGGER, FRONTEND, LAB_REVIEW, ROOT, accessible, capture, check, expect, heading, production, publicFile, python, serverSays } from './support.mjs'
import { realSubmit } from './debugger.mjs'

const labCapture = (page, name, locator) => capture(page, name, locator, LAB_REVIEW)

export async function labChecks(context) {
  const sample = await publicFile('migration-sample.json')
  const sampleUrl = FRONTEND + '/migration-sample.json'
  const page = await context.newPage()
  const errors = []
  const destinations = []
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('console', (message) => { if (message.type() === 'error') errors.push(message.text()) })
  page.on('request', (request) => {
    if (['fetch', 'xhr'].includes(request.resourceType())) destinations.push(request.url())
  })
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto(DEBUGGER)
  await serverSays(page, 'ready')
  const nav = page.locator('nav[aria-label="Main"]').getByRole('link', { name: 'Migration Lab', exact: true })
  await nav.focus()
  await page.keyboard.press('Enter')
  await expect(nav).toHaveAttribute('aria-current', 'page')
  await expect(page.getByTestId('lab-finding-count')).toHaveText(String(sample.summary.findings))
  await expect(page.locator('.lab-row')).toHaveCount(sample.summary.findings)
  // The card in the first screen counts the same report.
  const { counts, unresolved, findings } = sample.summary
  await expect(page.locator('.summary:visible')).toContainText(`${findings} calls in the sample project`)
  await expect(page.locator('.summary:visible li strong')).toHaveText([counts.behavior_change, counts.migration_required, unresolved, counts.preserved].map(String))
  await expect(page.getByText('Authored sample · Precomputed report')).toBeVisible()
  await expect(page.getByText(`${sample.before.coverage.files_inspected} original files · ${sample.after.coverage.files_inspected} proposed files · ${sample.summary.skipped_files} skipped · ${sample.summary.failed_files} failed`)).toBeVisible()
  await expect(heading(page, 'Error measure changed')).toBeVisible()
  await expect(page.getByText('2.828427', { exact: true })).toBeVisible()
  await expect(page.locator('.lab-detail').getByText('8', { exact: true })).toBeVisible()
  await accessible(page, 'migration lab desktop')
  await labCapture(page, '02-lab-overview.png')
  await labCapture(page, '03-rmse-comparison.png', page.locator('.lab-detail'))
  await page.getByLabel('Finding status').selectOption('behavior_change')
  await expect(page.getByText(`${sample.summary.counts.behavior_change} of ${sample.summary.findings} findings`)).toBeVisible()
  await page.getByLabel('Module').selectOption('preprocessing')
  await expect(page.getByText('1 of 14 findings')).toBeVisible()
  await expect(heading(page, 'Encoder output changed')).toBeVisible()
  await expect(page.getByText('Dense array output (False).', { exact: true })).toBeVisible()
  await expect(page.getByText(/Sparse matrix output \(True\)\./)).toBeVisible()
  assert.ok((await page.locator('.lab-evidence-list a').first().getAttribute('href')).startsWith('https://scikit-learn.org/1.8/'))
  await labCapture(page, '04-encoder-finding.png', page.locator('.lab-detail'))
  await page.getByLabel('Module').selectOption('cluster')
  await expect(heading(page, 'Clustering semantics changed')).toBeVisible()
  await expect(page.getByText('Manhattan distance with average linkage.', { exact: true })).toBeVisible()
  await expect(page.getByText(/Euclidean distance with average linkage\./)).toBeVisible()
  await labCapture(page, '04b-cluster-finding.png', page.locator('.lab-detail'))
  await page.getByLabel('File', { exact: true }).selectOption('preprocess.py')
  await expect(page.getByText('No findings match these filters.')).toBeVisible()
  await page.getByRole('button', { name: 'Reset filters' }).click()
  await page.getByLabel('Unresolved only').check()
  await expect(page.getByText(`${sample.summary.unresolved} of ${sample.summary.findings} findings`)).toBeVisible()
  await page.getByRole('button', { name: /Ambiguous call match/ }).first().click()
  await expect(heading(page, 'Ambiguous call match')).toBeFocused()
  await expect(page.getByText('2 possible matches')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Approve', exact: true })).toBeDisabled()
  await page.getByRole('button', { name: 'Not sure', exact: true }).click()
  await labCapture(page, '05-unresolved-review.png', page.locator('.lab-detail'))
  await page.getByRole('button', { name: 'Reset filters' }).click()
  await page.getByRole('button', { name: /Error measure changed/ }).click()
  await expect(heading(page, 'Error measure changed')).toBeFocused()
  await page.getByRole('button', { name: 'Approve', exact: true }).click()
  await expect(page.getByText('2 of 14 reviewed')).toBeVisible()
  await labCapture(page, '06-review-disposition.png', page.locator('.lab-detail'))
  const pendingDownload = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Export review JSON' }).click()
  const download = await pendingDownload
  assert.equal(download.suggestedFilename(), 'devresolve-migration-review.json')
  const exported = JSON.parse(await readFile(await download.path(), 'utf8'))
  execFileSync(python, ['-c', 'import sys; from devresolve.reports import MigrationReport; MigrationReport.model_validate_json(sys.stdin.buffer.read())'], {
    cwd: ROOT, input: JSON.stringify(exported), windowsHide: true,
  })
  assert.equal(exported.report_id, sample.report_id)
  assert.equal(exported.review_origin, 'browser_sample')
  assert.equal(exported.review_disposition, 'in_progress')
  assert.equal(exported.decisions.length, 2)
  assert.equal(exported.decisions.find((decision) => decision.decision === 'approved').verification_status, 'verified')
  await expect(page.getByText('Review JSON downloaded.')).toBeVisible()
  if (!production) await download.saveAs(path.join(LAB_REVIEW, 'browser-export.json'))
  await labCapture(page, '07-export-experience.png')
  for (const width of [768, 390, 360]) {
    await page.setViewportSize({ width, height: 844 })
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth), true, `Lab overflow at ${width}`)
  }
  await page.setViewportSize({ width: 390, height: 844 })
  await accessible(page, 'migration lab narrow')
  await labCapture(page, '08-lab-mobile.png')
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.locator('.header-cta').click()
  await page.getByRole('button', { name: /RMSE migration/ }).click()
  await realSubmit(page)
  await labCapture(page, '01-debugger-desktop.png')
  await nav.click()
  await expect(page.getByText('2 of 14 reviewed')).toBeVisible()
  assert.deepEqual(errors, [])
  assert.ok(destinations.includes(sampleUrl))
  assert.ok(destinations.every((url) => url === sampleUrl || new URL(url).origin === API))
  await page.close()
  check('real migration lab navigation, counts, exact evidence, filters, ambiguous review, disposition, JSON export, keyboard, narrow layout and debugger recovery')

  if (!production) {
    for (const invalid of [true, false]) {
      const controlled = await context.newPage()
      await controlled.goto(DEBUGGER)
      await controlled.route(sampleUrl, (route) => invalid
        ? route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ...sample, summary: { ...sample.summary, findings: 0 } }) })
        : route.abort('failed'))
      await controlled.locator('nav[aria-label="Main"]').getByRole('link', { name: 'Migration Lab', exact: true }).click()
      await expect(heading(controlled, 'Sample report unavailable')).toBeVisible()
      await controlled.unroute(sampleUrl)
      await controlled.getByRole('button', { name: 'Retry sample' }).click()
      await expect(controlled.getByTestId('lab-finding-count')).toHaveText('14')
      await controlled.close()
    }
    check('CONTROLLED invalid sample and network interruption followed by real static-report retry')
  }
}
