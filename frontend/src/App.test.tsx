import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import App from './App'
import { createApiClient } from './api/client'
import type { InvestigationInput } from './api/types'
import { abstain, ask, awaitAbort, cluster, deferred, encoder, errorResponse, ID, jsonResponse, mockApi, older, rmse } from './test/fixtures'

async function setup(handler?: (input: InvestigationInput, signal: AbortSignal | null) => Response | Promise<Response>, timeout?: number) {
  const api = mockApi(handler, timeout)
  const user = userEvent.setup()
  render(<App client={api.client} />)
  await screen.findByText('Server ready')
  return { user, ...api }
}
const report = () => screen.getByLabelText('What happened?')
const target = () => screen.getByLabelText('New version')
const prior = () => screen.getByLabelText('Old version')
/** The part of an answer with the call to use. No other outcome may have it. */
const change = () => screen.queryByRole('region', { name: 'Recommended change' })
const documentation = (version = '1.8.0') => within(screen.getByRole('region', { name: `Documentation of ${version}` }))
const investigate = () => screen.getByRole('button', { name: 'Investigate' })

describe('Investigation workspace', () => {
  it('announces initial service checking and updates after the real response shapes load', async () => {
    const { client } = mockApi()
    render(<App client={client} />)
    expect(screen.getByText('Checking the server. You can already write your report.', { exact: true })).toBeInTheDocument()
    expect(await screen.findByText('Server ready', { exact: true })).toBeInTheDocument()
  })

  it('shows an actionable configuration error without making a network request', async () => {
    const fetcher = vi.fn()
    const user = userEvent.setup()
    render(<App client={createApiClient('not-an-origin', { fetcher })} />)
    expect(screen.getByText('No server address is set. Configure VITE_API_BASE_URL and restart the frontend.')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: /RMSE migration/ }))
    await user.click(investigate())
    expect(await screen.findByRole('heading', { name: 'Backend configuration needed' })).toBeVisible()
    expect(report()).not.toHaveValue('')
    expect(fetcher).not.toHaveBeenCalled()
  })

  it('renders an empty form and loads exact versions from the API', async () => {
    const { fetcher } = await setup()
    expect(screen.getByRole('heading', { name: 'Debugger', level: 1 })).toBeInTheDocument()
    expect(report()).toHaveValue('')
    expect(target()).toHaveValue('')
    expect(within(target()).getByRole('option', { name: '1.3.2' })).toBeInTheDocument()
    expect(within(target()).getByRole('option', { name: '1.8.0' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Your answer appears here' })).toBeInTheDocument()
    expect(fetcher).toHaveBeenCalledTimes(3)
  })

  it('blocks whitespace and oversized reports without truncating the paste', async () => {
    const { user, posts } = await setup()
    await user.click(investigate())
    expect(screen.getByRole('alert')).toHaveTextContent('nonempty')
    expect(report()).toHaveFocus()
    const oversized = '🙂'.repeat(4001)
    fireEvent.change(report(), { target: { value: oversized } })
    expect(report()).toHaveValue(oversized)
    expect(screen.getByText('4,001 / 4,000 characters')).toBeInTheDocument()
    await user.click(investigate())
    expect(posts).toHaveLength(0)
    expect(report()).toHaveFocus()
  })

  it('accepts exactly 4,000 Unicode characters and preserves text', async () => {
    const { user, posts } = await setup(() => jsonResponse(ask))
    const text = '🙂'.repeat(4000)
    fireEvent.change(report(), { target: { value: text } })
    expect(screen.getByText('4,000 / 4,000 characters')).toBeInTheDocument()
    await user.click(investigate())
    await screen.findByRole('heading', { name: 'One question first' })
    expect(posts[0]).toEqual({ report: text, target: null })
  })

  it('populates an identified editable example and serializes the selected versions', async () => {
    const { user, posts } = await setup()
    await user.click(screen.getByRole('button', { name: /RMSE migration/ }))
    expect(screen.getByRole('button', { name: /RMSE migration/ })).toHaveAttribute('aria-pressed', 'true')
    expect(target()).toHaveValue('1.8.0')
    expect(prior()).toHaveValue('1.3.2')
    expect((report() as HTMLTextAreaElement).value).toContain('mean_squared_error')
    const edited = 'mean_squared_error(squared=False)\nPreserve RMSE.'
    fireEvent.change(report(), { target: { value: edited } })
    expect(screen.getByText('Edited example')).toBeInTheDocument()
    await user.click(investigate())
    await screen.findByRole('heading', { name: 'Use this call on 1.8.0' })
    expect(posts[0]).toEqual({ report: edited, target: '1.8.0', prior: '1.3.2' })
  })

  it('renders actual RMSE action, evidence links, check, mode and expandable diagnostics', async () => {
    const { user } = await setup()
    await user.click(screen.getByRole('button', { name: /RMSE migration/ }))
    await user.click(investigate())
    await screen.findByRole('heading', { name: 'Use this call on 1.8.0' })
    expect(within(change()!).getByText('root_mean_squared_error(…)')).toBeInTheDocument()
    expect(within(change()!).getByText('mean_squared_error(…, squared=False)')).toBeInTheDocument()
    expect(screen.getByText('Remove keyword')).toBeInTheDocument()
    expect(screen.getByText(rmse.check!)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Use this call on 1.8.0' })).toHaveFocus()
    const links = documentation().getAllByRole('link')
    expect(links.map((link) => link.getAttribute('href'))).toEqual(rmse.sources.map((source) => source.url))
    for (const link of links) expect(link).toHaveAttribute('rel', 'noopener noreferrer')
    expect(screen.getByText(/Answered by fixed rules, no language model/)).toBeInTheDocument()
    await user.click(screen.getByText('Investigation diagnostics'))
    expect(screen.getByText(ID)).toBeVisible()
    expect(screen.getByText('Browser-observed duration')).toBeVisible()
    expect(screen.getByText('Additional tool calls')).toBeVisible()
  })

  it('preserves false in encoder before/after and functional copy', async () => {
    const { user } = await setup(() => jsonResponse(encoder))
    await user.click(screen.getByRole('button', { name: /Dense encoding/ }))
    await user.click(investigate())
    await screen.findByText('OneHotEncoder(sparse_output=False)')
    expect(screen.getByText('OneHotEncoder(sparse=False)')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Copy change' }))
    expect(await navigator.clipboard.readText()).toBe('sparse_output=False')
    expect(screen.getByRole('button', { name: 'Copied' })).toBeInTheDocument()
    vi.spyOn(navigator.clipboard, 'writeText').mockRejectedValue(new Error('denied'))
    await user.click(screen.getByRole('button', { name: 'Copied' }))
    expect(screen.getByText(/Clipboard unavailable/)).toBeVisible()
  })

  it('renders clustering metric and preserved linkage', async () => {
    const { user } = await setup(() => jsonResponse(cluster))
    await user.click(screen.getByRole('button', { name: /Manhattan clustering/ }))
    await user.click(investigate())
    expect(await screen.findByText('AgglomerativeClustering(metric="manhattan", linkage="average")')).toBeVisible()
    expect(screen.getByText('AgglomerativeClustering(affinity="manhattan", linkage="average")')).toBeVisible()
    expect(screen.getByText('linkage="average"')).toBeVisible()
    expect(documentation().getAllByRole('link')).toHaveLength(3)
  })

  it('renders the original 1.3.2 explanation rather than a replacement', async () => {
    const { user } = await setup(() => jsonResponse(older))
    await user.click(screen.getByRole('button', { name: /RMSE migration/ }))
    await user.selectOptions(target(), '1.3.2')
    await user.click(investigate())
    expect(await screen.findByRole('heading', { name: 'Use this call on 1.3.2' })).toBeVisible()
    expect(within(screen.getByRole('region', { name: 'Supported call' })).getByText('mean_squared_error(…, squared=False)')).toBeVisible()
    expect(change()).toBeNull()
  })

  it('renders clarification with no action, preserves report and focuses target', async () => {
    const { user, posts } = await setup(() => jsonResponse(ask))
    await user.click(screen.getByRole('button', { name: 'Unknown target' }))
    const original = (report() as HTMLTextAreaElement).value
    await user.click(investigate())
    expect(await screen.findByText(ask.question!)).toBeVisible()
    expect(posts[0]).toEqual({ report: original, target: null })
    expect(report()).toHaveValue(original)
    expect(change()).toBeNull()
    await user.click(screen.getByRole('button', { name: 'Choose the new version' }))
    expect(target()).toHaveFocus()
  })

  it('renders abstention separately from network failure', async () => {
    const { user } = await setup(() => jsonResponse(abstain))
    await user.click(screen.getByRole('button', { name: 'Outside coverage' }))
    await user.click(investigate())
    expect(await screen.findByText(abstain.reason!)).toBeVisible()
    expect(screen.getByRole('heading', { name: 'No answer for this one' })).toHaveFocus()
    expect(change()).toBeNull()
    await user.click(screen.getByRole('button', { name: /Revise report/ }))
    expect(report()).toHaveFocus()
  })

  it('renders unsafe evidence addresses as unavailable, without clickable links', async () => {
    const result = { ...encoder, sources: encoder.sources.map((source) => ({ ...source, url: 'javascript:alert(1)' })) }
    const { user } = await setup(() => jsonResponse(result))
    await user.click(screen.getByRole('button', { name: /Dense encoding/ }))
    await user.click(investigate())
    expect(await screen.findAllByText('Documentation link unavailable')).toHaveLength(2)
    expect(documentation().queryByRole('link')).toBeNull()
  })

  it.each(['hosted', 'fallback'] as const)('labels %s execution without inventing model details', async (mode) => {
    const { user } = await setup(() => jsonResponse({ ...encoder, mode }))
    await user.click(screen.getByRole('button', { name: /Dense encoding/ }))
    await user.click(investigate())
    expect(await screen.findByText(mode === 'hosted' ? /A language model helped/ : /No usable answer from the language model/)).toBeVisible()
  })

  it('prevents duplicate and obsolete submissions and supports cancellation', async () => {
    const pending = deferred<Response>()
    const { user, posts } = await setup(() => pending.promise)
    await user.click(screen.getByRole('button', { name: /RMSE migration/ }))
    await user.click(investigate())
    expect(await screen.findByRole('heading', { name: 'Working on your report' })).toBeVisible()
    expect(screen.getByRole('button', { name: /Investigating/ })).toBeDisabled()
    fireEvent.keyDown(report(), { key: 'Enter', ctrlKey: true })
    expect(posts).toHaveLength(1)
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(await screen.findByRole('heading', { name: 'Request cancelled' })).toBeVisible()
    await act(async () => { pending.resolve(jsonResponse(rmse)); await pending.promise })
    expect(change()).toBeNull()
    expect(report()).not.toHaveValue('')
  })

  it('ignores an older response after editing and submitting a new report', async () => {
    const first = deferred<Response>()
    let calls = 0
    const { user } = await setup(() => ++calls === 1 ? first.promise : jsonResponse(encoder))
    await user.click(screen.getByRole('button', { name: /RMSE migration/ }))
    await user.click(investigate())
    await user.click(screen.getByRole('button', { name: /Dense encoding/ }))
    await user.click(investigate())
    expect(await screen.findByText('OneHotEncoder(sparse_output=False)')).toBeVisible()
    await act(async () => { first.resolve(jsonResponse(rmse)); await first.promise })
    expect(screen.getByText('OneHotEncoder(sparse_output=False)')).toBeVisible()
    expect(screen.queryByText(/root_mean_squared_error/)).not.toBeInTheDocument()
  })

  it('preserves input after an outage and retries only on request', async () => {
    let calls = 0
    const { user, posts } = await setup(() => {
      if (++calls === 1) throw new Error('raw internal exception')
      return jsonResponse(encoder)
    })
    await user.click(screen.getByRole('button', { name: /Dense encoding/ }))
    const original = (report() as HTMLTextAreaElement).value
    await user.click(investigate())
    expect(await screen.findByRole('heading', { name: 'Could not reach the backend' })).toBeVisible()
    expect(report()).toHaveValue(original)
    expect(posts).toHaveLength(1)
    expect(screen.queryByText('raw internal exception')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: /Retry investigation/ }))
    expect(await screen.findByText('OneHotEncoder(sparse_output=False)')).toBeVisible()
    expect(posts).toHaveLength(2)
    await screen.findByText('Server ready')
  })

  it('shows a deadline timeout', async () => {
    const { user } = await setup((_, signal) => awaitAbort(signal), 35)
    await user.click(screen.getByRole('button', { name: /Dense encoding/ }))
    await user.click(investigate())
    expect(await screen.findByRole('heading', { name: 'Request timed out' })).toBeVisible()
    expect(report()).not.toHaveValue('')
  })

  it('respects Retry-After across form selection and permits recovery', async () => {
    let calls = 0
    const { user, posts } = await setup(() => ++calls === 1 ?
      errorResponse(429, { 'Retry-After': '1' }) : jsonResponse(encoder))
    await user.click(screen.getByRole('button', { name: /Dense encoding/ }))
    await user.click(investigate())
    expect(await screen.findByRole('heading', { name: 'Request limit reached' })).toBeVisible()
    expect(screen.getAllByRole('button', { name: /Retry in/ }).every((button) => (button as HTMLButtonElement).disabled)).toBe(true)
    expect(posts).toHaveLength(1)
    await waitFor(() => expect(screen.getByRole('button', { name: /Retry investigation/ })).toBeEnabled(), { timeout: 2500 })
    await user.click(screen.getByRole('button', { name: /Retry investigation/ }))
    expect(await screen.findByText('OneHotEncoder(sparse_output=False)')).toBeVisible()
  })

  it.each([
    [413, 'Request body too large'], [422, 'Invalid investigation request'],
    [503, 'Documentation service unavailable'], [500, 'Backend error'],
  ] as const)('presents sanitized HTTP %i', async (status, heading) => {
    const { user } = await setup(() => errorResponse(status))
    await user.click(screen.getByRole('button', { name: /Dense encoding/ }))
    await user.click(investigate())
    expect(await screen.findByRole('heading', { name: heading })).toBeVisible()
    expect(screen.getByText(`HTTP ${status}`)).toBeInTheDocument()
    expect(screen.queryByText('Private diagnostic text to exclude.')).not.toBeInTheDocument()
    expect(report()).not.toHaveValue('')
  })

  it('rejects a malformed response and leaves the form available', async () => {
    const { user } = await setup(() => jsonResponse({ nonsense: true }))
    await user.click(screen.getByRole('button', { name: /Dense encoding/ }))
    await user.click(investigate())
    expect(await screen.findByRole('heading', { name: 'Unexpected API response' })).toBeVisible()
    expect(investigate()).toBeEnabled()
  })

  it('supports keyboard submission and resets all selections', async () => {
    const { user, posts } = await setup()
    await user.click(screen.getByRole('button', { name: /RMSE migration/ }))
    await user.click(report())
    await user.keyboard('{Control>}{Enter}{/Control}')
    await screen.findByRole('heading', { name: 'Use this call on 1.8.0' })
    expect(posts).toHaveLength(1)
    await user.click(screen.getByRole('button', { name: 'Clear' }))
    expect(report()).toHaveValue('')
    expect(target()).toHaveValue('')
    expect(prior()).toHaveValue('')
    expect(report()).toHaveFocus()
    expect(screen.getByRole('heading', { name: 'Your answer appears here' })).toBeVisible()
  })
})
