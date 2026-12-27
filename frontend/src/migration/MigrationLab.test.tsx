import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { webcrypto } from 'node:crypto'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { MigrationLab } from './MigrationLab'
import { exportPayload, reportSchema, verifySample } from './report'

const raw = () => JSON.parse(readFileSync(resolve('public/migration-sample.json'), 'utf8'))
const sample = reportSchema.parse(raw())
afterEach(() => vi.unstubAllGlobals())

describe('precomputed migration report contract', () => {
  it('validates the actual sample identity and count reconciliation', async () => {
    vi.stubGlobal('crypto', webcrypto)
    expect(await verifySample(raw())).toEqual(sample)
    expect(sample.summary.findings).toBe(sample.findings.length)
    expect(sample.summary.reviewed_files).toBe(6)
  })

  it('rejects tampered counts, unsupported URLs, and altered content', async () => {
    const counts = raw()
    counts.summary.findings++
    expect(reportSchema.safeParse(counts).success).toBe(false)
    const unsafe = raw()
    unsafe.findings.find((finding: { sources: unknown[] }) => finding.sources.length).sources[0].url = 'https://example.invalid'
    expect(reportSchema.safeParse(unsafe).success).toBe(false)
    vi.stubGlobal('crypto', webcrypto)
    const altered = raw()
    altered.findings[0].title = 'Changed title'
    await expect(verifySample(altered)).rejects.toThrow('identity')
  })

  it('exports typed browser sample dispositions without approving unknown findings', () => {
    const verified = sample.findings.find((row) => row.certainty === 'verified')!
    const uncertain = sample.findings.find((row) => row.certainty === 'uncertain')!
    const exported = exportPayload(sample, { [verified.id]: 'approved', [uncertain.id]: 'approved' })
    expect(exported.report_id).toBe(sample.report_id)
    expect(exported.review_origin).toBe('browser_sample')
    expect(exported.review_disposition).toBe('in_progress')
    expect(exported.decisions).toHaveLength(1)
    expect(exported.decisions[0].decision).toBe('approved')
  })
})

describe('Migration Lab', () => {
  it('loads and reconciles the overview and RMSE comparison', async () => {
    render(<MigrationLab load={async () => sample} />)
    expect(await screen.findByTestId('lab-finding-count')).toHaveTextContent(String(sample.findings.length))
    expect(screen.getByRole('heading', { name: 'Error measure changed' })).toBeVisible()
    expect(screen.getByText('2.828427', { exact: true })).toBeVisible()
    expect(screen.getByText('8', { exact: true })).toBeVisible()
    expect(screen.getByText(/Precomputed report/)).toBeVisible()
  })

  it('filters and resets actual findings and handles empty intersections', async () => {
    const user = userEvent.setup()
    render(<MigrationLab load={async () => sample} />)
    await screen.findByTestId('lab-finding-count')
    await user.selectOptions(screen.getByLabelText('Finding status'), 'behavior_change')
    expect(screen.getByText('3 of 14 findings')).toBeVisible()
    await user.selectOptions(screen.getByLabelText('Module'), 'preprocessing')
    expect(screen.getByText('1 of 14 findings')).toBeVisible()
    expect(screen.getByRole('heading', { name: 'Encoder output changed' })).toBeVisible()
    await user.click(screen.getByLabelText('Unresolved only'))
    expect(screen.getByText('No findings match these filters.')).toBeVisible()
    await user.click(screen.getByRole('button', { name: 'Reset filters' }))
    expect(screen.getByText('14 of 14 findings')).toBeVisible()
  })

  it('records a transient disposition and prevents approval of unresolved findings', async () => {
    const user = userEvent.setup()
    render(<MigrationLab load={async () => sample} />)
    await screen.findByTestId('lab-finding-count')
    await user.click(screen.getByRole('button', { name: 'Approve' }))
    expect(screen.getByText('1 of 14 reviewed')).toBeVisible()
    await user.selectOptions(screen.getByLabelText('Finding status'), 'unresolved')
    expect(screen.getByRole('button', { name: 'Approve' })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: 'Not sure' }))
    expect(screen.getByText('2 of 14 reviewed')).toBeVisible()
    expect(within(screen.getByRole('article')).getByText('Not sure', { selector: '[role=status]' })).toBeVisible()
  })

  it('supports an actionable retry after invalid data or a failed sample request', async () => {
    const user = userEvent.setup()
    const load = vi.fn().mockRejectedValueOnce(new Error('invalid')).mockResolvedValue(sample)
    render(<MigrationLab load={load} />)
    expect(await screen.findByRole('heading', { name: 'Sample report unavailable' })).toBeVisible()
    await user.click(screen.getByRole('button', { name: 'Retry sample' }))
    expect(await screen.findByTestId('lab-finding-count')).toHaveTextContent('14')
    expect(load).toHaveBeenCalledTimes(2)
  })
})
