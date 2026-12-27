import { describe, expect, it, vi } from 'vitest'
import { apiOrigin, createApiClient, retryAfterSeconds } from './client'
import { awaitAbort, errorResponse, jsonResponse, mockApi, rmse, rmseInput, ask, ID, ORIGIN } from '../test/fixtures'
import { trustedDocumentation } from '../components/Evidence'
import { formatValue } from '../components/ActionView'
import { reportLength, validateReport } from '../examples'

describe('API boundary', () => {
  it('accepts a nonsecret HTTP(S) origin and rejects unsupported configurations', async () => {
    expect(apiOrigin(undefined)).toBe(ORIGIN)
    expect(apiOrigin('https://api.example.invalid/')).toBe('https://api.example.invalid')
    for (const invalid of ['', 'javascript:alert(1)', 'https://user:pass@example.invalid', 'https://example.invalid/path', 'https://example.invalid/?secret=x']) {
      const fetcher = vi.fn()
      const client = createApiClient(invalid, { fetcher })
      await expect(client.versions()).rejects.toMatchObject({ kind: 'configuration' })
      expect(fetcher).not.toHaveBeenCalled()
    }
  })

  it('uses the actual endpoints, JSON body, no credentials and optional prior version', async () => {
    const { client, fetcher, posts } = mockApi()
    await expect(client.health()).resolves.toMatchObject({ status: 'ok' })
    await expect(client.readiness()).resolves.toMatchObject({ status: 'ready' })
    await expect(client.versions()).resolves.toEqual({ versions: ['1.3.2', '1.8.0'] })
    const investigated = await client.investigate(rmseInput)
    expect(investigated.result).toEqual(rmse)
    expect(investigated.durationMs).toBeGreaterThanOrEqual(0)
    expect(posts).toEqual([rmseInput])
    expect(fetcher.mock.calls[3][0]).toBe(ORIGIN + '/v1/investigations')
    expect(fetcher.mock.calls[3][1]).toMatchObject({ method: 'POST', credentials: 'omit', headers: { 'Content-Type': 'application/json' } })
  })

  it('serializes an unspecified target and leaves out an omitted prior', async () => {
    const { client, posts } = mockApi(() => jsonResponse(ask))
    const input = { report: 'OneHotEncoder sparse keyword fails', target: null }
    await expect(client.investigate(input)).resolves.toMatchObject({ result: ask })
    expect(posts).toEqual([input])
  })

  it.each([
    { result: 'invented' }, { ...rmse, target: '1.3.1' },
    { ...rmse, source: 'unexpected' }, { ...rmse, sources: [] },
    { ...rmse, claims: [{ text: 'Unrelated', evidence_ids: ['other'] }] },
  ])('rejects missing or conflicting response fields', async (body) => {
    const { client } = mockApi(() => jsonResponse(body))
    await expect(client.investigate(rmseInput)).rejects.toMatchObject({ kind: 'invalid-response' })
  })

  it('rejects a request ID mismatch and invalid JSON', async () => {
    const badId = mockApi(() => jsonResponse(rmse, 200, { 'X-Request-ID': 'different' }))
    await expect(badId.client.investigate(rmseInput)).rejects.toMatchObject({ kind: 'invalid-response' })
    const malformed = mockApi(() => new Response('not JSON'))
    await expect(malformed.client.investigate(rmseInput)).rejects.toMatchObject({ kind: 'invalid-response' })
  })

  it.each([413, 422, 429, 503, 500])('returns a sanitized typed HTTP %i error', async (status) => {
    const { client } = mockApi(() => errorResponse(status, { 'Retry-After': '3' }))
    await expect(client.investigate(rmseInput)).rejects.toMatchObject({ kind: 'http', status, requestId: ID, retryAfter: 3 })
  })

  it('parses seconds and dates in Retry-After', () => {
    expect(retryAfterSeconds('12')).toBe(12)
    const now = Date.parse('2026-12-20T00:00:00Z')
    expect(retryAfterSeconds('Sun, 20 Dec 2026 00:00:05 GMT', now)).toBe(5)
    expect(retryAfterSeconds('wrong')).toBeUndefined()
  })

  it('distinguishes network failure, cancellation and timeout', async () => {
    const failing = mockApi(() => { throw new Error('raw secret') })
    await expect(failing.client.investigate(rmseInput)).rejects.toMatchObject({ kind: 'network' })
    const blocked = mockApi((_, signal) => awaitAbort(signal), 30)
    const controller = new AbortController()
    const cancelled = blocked.client.investigate(rmseInput, controller.signal)
    controller.abort()
    await expect(cancelled).rejects.toMatchObject({ kind: 'cancelled' })
    await expect(blocked.client.investigate(rmseInput)).rejects.toMatchObject({ kind: 'timeout' })
  })
})

describe('Safe presentation', () => {
  it('only links to the exact-version HTTPS documentation host', () => {
    const source = rmse.sources[0]
    expect(trustedDocumentation(source)?.href).toBe(source.url)
    for (const url of ['javascript:alert(1)', 'http://scikit-learn.org/1.8/x', 'https://scikit-learn.org.evil.invalid/1.8/x',
      'https://user@scikit-learn.org/1.8/x', 'https://scikit-learn.org/1.3/x', 'https://scikit-learn.org:444/1.8/x']) {
      expect(trustedDocumentation({ ...source, url })).toBeNull()
    }
  })

  it('preserves false and zero as explicit technical values', () => {
    expect(formatValue(false)).toBe('False')
    expect(formatValue(0)).toBe('0')
    expect(formatValue('manhattan')).toBe('"manhattan"')
  })

  it('counts Unicode code points and rejects overlength or malformed Unicode', () => {
    expect(reportLength('🙂'.repeat(4000))).toBe(4000)
    expect(validateReport('🙂'.repeat(4000))).toBe('')
    expect(validateReport('🙂'.repeat(4001))).toMatch(/exceeds/)
    expect(validateReport('  ')).toMatch(/nonempty/)
    expect(validateReport('\ud800')).toMatch(/invalid Unicode/)
  })
})
