import { act, fireEvent, render, screen, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import { createApiClient } from './api/client'
import { awaitAbort, encoder, errorResponse, jsonResponse, ORIGIN, rmse, versions } from './test/fixtures'
import sample from '../public/migration-sample.json'

type Mode = 'up' | 'down' | 'hang' | 'not-ready' | 'gateway' | 'invalid'
const STRIP: Record<string, string> = {
  checking: 'Checking the server. You can already write your report.',
  starting: 'The server is waking up. This can take a few minutes. The page connects by itself.',
  ready: 'Server ready',
  unavailable: 'The server answers, but its documentation is not ready yet.',
  unreachable: 'The server is not responding. Your report is still here. Try again later.',
  offline: 'You appear to be offline. The page checks again when the connection returns.',
}
const WAITING = /^Your report will be sent once, when the server is ready\./
const MINUTE = 60_000
// The whole window for start-up checks. Written out here so that a change of the product value is noticed.
const WINDOW = 4 * MINUTE

/** A server whose condition changes during a test. Times are measured from the first render. */
function scripted(initial: Mode) {
  const began = Date.now()
  const calls: { path: string; at: number }[] = []
  const server = { mode: initial, post: (): Response | Promise<Response> => jsonResponse(rmse), calls }
  const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = new URL(String(input)).pathname
    calls.push({ path, at: Date.now() - began })
    if (server.mode === 'down') throw new TypeError('Failed to fetch')
    if (server.mode === 'hang') return awaitAbort(init?.signal ?? null)
    if (server.mode === 'gateway') return new Response('<html>Bad gateway</html>', { status: path === '/readyz' ? 503 : 502 })
    if (server.mode === 'invalid') return new Response('<html>Loading</html>')
    if (path === '/healthz') return jsonResponse({ status: 'ok', build_id: 'test' })
    if (path === '/v1/versions') return jsonResponse({ versions })
    if (path === '/readyz') {
      return server.mode === 'not-ready' ? errorResponse(503)
        : jsonResponse({ status: 'ready', build_id: 'test', index_version: 'test-index', versions })
    }
    return server.post()
  })
  const client = createApiClient(ORIGIN, { fetcher })
  const view = render(<App client={client} />)
  return { server, view, fetcher, posts: () => calls.filter((call) => call.path === '/v1/investigations'),
    rounds: () => calls.filter((call) => call.path === '/readyz').map((call) => call.at / 1000) }
}

const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })
// jsdom schedules a zero-delay selection event on focus, so those are flushed before counting.
const timers = async () => { await advance(0); return vi.getTimerCount() }
/** The state of the server in the strip. Each state has its own words, and only those are shown and announced. */
const label = () => {
  const strip = document.querySelector<HTMLElement>('.server-strip')!
  const state = strip.dataset.state!
  if (strip.querySelector('[role=status]')?.textContent !== STRIP[state]) throw new Error(`Wrong words for ${state}: ${strip.textContent}`)
  return state
}
const report = () => screen.getByLabelText<HTMLTextAreaElement>('What happened?')
const press = (name: string | RegExp) => fireEvent.click(screen.getByRole('button', { name }))
const submit = () => press('Investigate')
const recheck = () => press('Check again')
const online = (value: boolean) => {
  vi.spyOn(navigator, 'onLine', 'get').mockReturnValue(value)
  fireEvent(window, new Event(value ? 'online' : 'offline'))
}

describe('Server start-up', () => {
  beforeEach(() => { vi.useFakeTimers() })

  it('1. is ready after one round of three requests when the server is warm', async () => {
    const { server } = scripted('up')
    expect(label()).toBe('checking')
    await advance(0)
    expect(label()).toBe('ready')
    await advance(10 * MINUTE)
    expect(server.calls.map((call) => call.path).sort()).toEqual(['/healthz', '/readyz', '/v1/versions'])
    expect(await timers()).toBe(0)
  })

  it.each(['down', 'hang', 'gateway', 'invalid'] as const)('2. connects by itself when a server that was %s wakes', async (mode) => {
    const { server } = scripted(mode)
    await advance(6_000)
    expect(label()).toBe('starting')
    await advance(30_000)
    server.mode = 'up'
    await advance(13_000)
    expect(label()).toBe('ready')
    expect(document.body).not.toHaveTextContent(STRIP.starting)
    expect(within(screen.getByLabelText('New version')).getByRole('option', { name: '1.8.0' })).toBeInTheDocument()
    expect(await timers()).toBe(0)
  })

  it.each([
    ['refused', 'down', [0, 1, 3, ...Array.from({ length: 30 }, (_, step) => 7 + 8 * step)]],
    // Every five-second time-out is followed by the same gaps.
    ['timed-out', 'hang', [0, 6, 13, 22, ...Array.from({ length: 16 }, (_, step) => 35 + 13 * step)]],
  ] as const)('3. keeps exact gaps and one request per round for %s checks', async (_, mode, expected) => {
    const { server, rounds } = scripted(mode)
    await advance(5_000)
    const labels = new Set<string | null>()
    for (let step = 0; step < 456; step++) {
      labels.add(label())
      await advance(500)
    }
    expect([...labels]).toEqual(['starting'])
    await advance(10 * MINUTE)
    expect(rounds()).toEqual(expected)
    // Health and versions are only requested in the first round.
    expect(server.calls).toHaveLength(expected.length + 2)
  })

  it('4. stops as unreachable with no timer, and a manual check starts again', async () => {
    const { server, rounds } = scripted('down')
    await advance(WINDOW)
    expect(label()).toBe('unreachable')
    expect(document.body).not.toHaveTextContent(/allowed? (this )?(frontend )?origin|server settings|VITE_/i)
    expect(await timers()).toBe(0)
    const before = rounds().length
    recheck()
    recheck()
    await advance(0)
    expect(label()).toBe('starting')
    expect(await timers()).toBe(1)
    await advance(1_000)
    expect(rounds().length).toBeLessThanOrEqual(before + 3)
    expect(server.calls.at(-1)!.path).toBe('/readyz')
  })

  it('4. keeps the starting label through a whole round after a manual check', async () => {
    const { server } = scripted('hang')
    await advance(5_500)
    expect(label()).toBe('starting')
    const before = server.calls.length
    recheck()
    const labels = new Set([label()])
    for (let step = 0; step < 20; step++) {
      await advance(250)
      labels.add(label())
    }
    expect([...labels]).toEqual(['starting'])
    // The click started one full round, which ran until its five-second time-out.
    expect(server.calls.slice(before).map((call) => call.path).sort()).toEqual(['/healthz', '/readyz', '/v1/versions'])
  })

  it('5. recovers with a click when the server returns after the window', async () => {
    const { server, rounds } = scripted('down')
    await advance(WINDOW + MINUTE)
    server.mode = 'up'
    const before = rounds().length
    await advance(5 * MINUTE)
    expect(rounds()).toHaveLength(before)
    expect(label()).toBe('unreachable')
    recheck()
    await advance(0)
    expect(label()).toBe('ready')
  })

  it('6. sends a report submitted during start-up exactly once, when the server is ready', async () => {
    const { server, posts } = scripted('down')
    await advance(2_000)
    press(/RMSE migration/)
    submit()
    await advance(20_000)
    expect(posts()).toHaveLength(0)
    expect(screen.getByRole('heading', { name: 'Waiting for the server' })).toBeInTheDocument()
    expect(screen.getByText(WAITING)).toHaveAttribute('role', 'status')
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeInTheDocument()
    server.mode = 'up'
    await advance(8_000)
    expect(posts()).toHaveLength(1)
    expect(screen.getByRole('heading', { name: 'Use this call on 1.8.0' })).toBeInTheDocument()
    await advance(10 * MINUTE)
    expect(posts()).toHaveLength(1)
  })

  it('6. connects without a click and sends the waiting report once when the server needs 185 seconds', async () => {
    const { server, posts } = scripted('down')
    await advance(2_000)
    press(/RMSE migration/)
    submit()
    await advance(183_000)
    expect(label()).toBe('starting')
    expect(screen.getByText(WAITING)).toBeInTheDocument()
    expect(posts()).toHaveLength(0)
    server.mode = 'up'
    await advance(8_000)
    expect(label()).toBe('ready')
    expect(posts()).toHaveLength(1)
    expect(screen.getByRole('heading', { name: 'Use this call on 1.8.0' })).toBeInTheDocument()
    await advance(10 * MINUTE)
    expect(posts()).toHaveLength(1)
    expect(await timers()).toBe(0)
  })

  it('6. gives the waiting report its full 15 seconds from the moment it is sent', async () => {
    const { server, posts } = scripted('down')
    await advance(0)
    press(/RMSE migration/)
    submit()
    await advance(30_000)
    server.mode = 'up'
    server.post = () => new Promise((resolve) => { setTimeout(() => resolve(jsonResponse(rmse)), 14_000) })
    await advance(1_000)
    expect(posts()).toHaveLength(1)
    await advance(14_000)
    expect(screen.getByRole('heading', { name: 'Use this call on 1.8.0' })).toBeInTheDocument()
  })

  it('6. sends a report submitted during the first check only after that check', async () => {
    const { server, posts } = scripted('up')
    press(/RMSE migration/)
    submit()
    expect(posts()).toHaveLength(0)
    await advance(0)
    expect(server.calls.map((call) => call.path).slice(0, 3).sort()).toEqual(['/healthz', '/readyz', '/v1/versions'])
    expect(server.calls).toHaveLength(4)
    expect(posts()).toHaveLength(1)
  })

  it('7. stops waiting when the window ends, keeps the text and lets a retry work', async () => {
    const { server, posts } = scripted('down')
    await advance(0)
    press(/RMSE migration/)
    const text = report().value
    submit()
    await advance(WINDOW)
    expect(posts()).toHaveLength(0)
    expect(report()).toHaveValue(text)
    expect(screen.queryByText(WAITING)).not.toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'The server is not responding' })).toBeInTheDocument()
    expect(await timers()).toBe(0)
    server.mode = 'up'
    await advance(MINUTE)
    expect(posts()).toHaveLength(0)
    press(/Retry investigation/)
    await advance(0)
    expect(posts()).toHaveLength(1)
    expect(screen.getByRole('heading', { name: 'Use this call on 1.8.0' })).toBeInTheDocument()
  })

  it.each([
    ['editing', () => fireEvent.change(report(), { target: { value: 'Another report' } })],
    ['changing the version', () => fireEvent.change(screen.getByLabelText('New version'), { target: { value: '' } })],
    ['Clear', () => press('Clear')],
    ['Cancel', () => press('Cancel')],
    ['choosing an example', () => press(/Dense encoding/)],
  ] as const)('8. removes the waiting report after %s', async (_, action) => {
    const { server, posts } = scripted('down')
    await advance(0)
    press(/RMSE migration/)
    submit()
    await advance(2_000)
    expect(screen.getByText(WAITING)).toBeInTheDocument()
    action()
    expect(screen.queryByText(WAITING)).not.toBeInTheDocument()
    server.mode = 'up'
    await advance(5 * MINUTE)
    expect(label()).toBe('ready')
    expect(posts()).toHaveLength(0)
  })

  it('8. leaves a clean page after an edit and sends only the newest report', async () => {
    const { server, posts, fetcher } = scripted('down')
    const change = (value: string) => fireEvent.change(report(), { target: { value } })
    await advance(0)
    press(/RMSE migration/)
    submit()
    await advance(2_000)
    change('OneHotEncoder(sparse=False)')
    await advance(0)
    expect(screen.getByText('Your answer appears here')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: /cancelled|not responding|could not reach|failed/i })).not.toBeInTheDocument()
    submit()
    expect(screen.getByText(WAITING)).toBeInTheDocument()
    // Edited and submitted in one step, before the removed report has finished stopping.
    change('OneHotEncoder(sparse=False) needs a dense array')
    submit()
    await advance(0)
    expect(screen.getByText(WAITING)).toBeInTheDocument()
    server.post = () => jsonResponse(encoder)
    server.mode = 'up'
    await advance(8_000)
    expect(posts()).toHaveLength(1)
    const sent = fetcher.mock.calls.find(([, init]) => init?.method === 'POST')
    expect(JSON.parse(String(sent![1]!.body)).report).toBe('OneHotEncoder(sparse=False) needs a dense array')
    expect(screen.getByRole('heading', { name: 'Use this call on 1.8.0' })).toBeInTheDocument()
    expect(screen.getByText(encoder.claims[0].text)).toBeInTheDocument()
  })

  it('9. ignores repeated submissions while a report is waiting or sent', async () => {
    const { server, posts } = scripted('down')
    await advance(0)
    press(/RMSE migration/)
    const button = screen.getByRole('button', { name: 'Investigate' })
    fireEvent.click(button)
    fireEvent.click(button)
    fireEvent.keyDown(report(), { key: 'Enter', ctrlKey: true })
    await advance(3_000)
    fireEvent.keyDown(report(), { key: 'Enter', ctrlKey: true })
    server.post = () => new Promise((resolve) => { setTimeout(() => resolve(jsonResponse(rmse)), 5_000) })
    server.mode = 'up'
    await advance(8_000)
    expect(posts()).toHaveLength(1)
    fireEvent.keyDown(report(), { key: 'Enter', ctrlKey: true })
    await advance(10_000)
    expect(posts()).toHaveLength(1)
    expect(screen.getByRole('heading', { name: 'Use this call on 1.8.0' })).toBeInTheDocument()
  })

  it.each(['network', 'timeout'] as const)('10. never repeats a sent report after a %s failure', async (failure) => {
    const { server, posts, rounds } = scripted('up')
    await advance(0)
    press(/RMSE migration/)
    server.mode = failure === 'network' ? 'down' : 'hang'
    submit()
    await advance(15_000)
    expect(posts()).toHaveLength(1)
    await advance(6_000)
    // The lost connection starts one window of readiness checks.
    expect(label()).toBe('starting')
    expect(rounds().length).toBeGreaterThan(1)
    server.mode = 'up'
    await advance(5 * MINUTE)
    expect(label()).toBe('ready')
    expect(posts()).toHaveLength(1)
    press(/Retry investigation/)
    await advance(0)
    expect(posts()).toHaveLength(2)
  })

  it('11. checks again before sending when the last successful check is older than five minutes', async () => {
    const { server, posts } = scripted('up')
    await advance(0)
    press(/RMSE migration/)
    await advance(5 * MINUTE)
    submit()
    await advance(0)
    expect(server.calls.slice(3).map((call) => call.path)).toEqual(['/v1/investigations'])
    server.post = () => jsonResponse(encoder)
    press(/Dense encoding/)
    await advance(1)
    submit()
    await advance(0)
    const later = server.calls.slice(4).map((call) => call.path)
    expect(later.slice(0, 3).sort()).toEqual(['/healthz', '/readyz', '/v1/versions'])
    expect(later.slice(3)).toEqual(['/v1/investigations'])
    expect(posts()).toHaveLength(2)

    // The same page after the server fell asleep: the report waits instead of failing.
    press(/Dense encoding/)
    await advance(6 * MINUTE)
    server.mode = 'down'
    submit()
    await advance(10_000)
    expect(posts()).toHaveLength(2)
    expect(screen.getByText(WAITING)).toBeInTheDocument()
    server.mode = 'up'
    await advance(8_000)
    expect(posts()).toHaveLength(3)
  })

  it('12. shows a valid 503 as unavailable and becomes ready without a click', async () => {
    const { server, rounds } = scripted('not-ready')
    await advance(0)
    expect(label()).toBe('unavailable')
    expect(document.body).not.toHaveTextContent(STRIP.starting)
    await advance(3_500)
    expect(rounds()).toEqual([0, 1, 3])
    expect(label()).toBe('unavailable')
    server.mode = 'up'
    await advance(4_000)
    expect(label()).toBe('ready')
    expect(await timers()).toBe(0)
  })

  it('12. ends the bounded checks as unavailable when the server keeps answering 503', async () => {
    const { server, posts } = scripted('down')
    await advance(0)
    press(/RMSE migration/)
    submit()
    server.mode = 'not-ready'
    await advance(1_000)
    expect(label()).toBe('unavailable')
    expect(screen.getByText(WAITING)).toBeInTheDocument()
    await advance(WINDOW)
    expect(label()).toBe('unavailable')
    expect(document.body).not.toHaveTextContent(STRIP.unreachable)
    expect(screen.getByRole('heading', { name: 'Documentation service unavailable' })).toBeInTheDocument()
    expect(posts()).toHaveLength(0)
    expect(await timers()).toBe(0)
  })

  it('12. sends directly while unavailable and never repeats that report', async () => {
    const { server, posts } = scripted('not-ready')
    await advance(0)
    press(/RMSE migration/)
    server.post = () => errorResponse(503)
    submit()
    await advance(0)
    expect(posts()).toHaveLength(1)
    expect(label()).toBe('unavailable')
    server.mode = 'up'
    await advance(5 * MINUTE)
    expect(label()).toBe('ready')
    expect(posts()).toHaveLength(1)
  })

  it('starts no late round when the browser delayed a background timer past the window', async () => {
    const { rounds } = scripted('down')
    await advance(4_000)
    const before = rounds().length
    vi.setSystemTime(Date.now() + WINDOW + MINUTE)
    await advance(10_000)
    expect(rounds()).toHaveLength(before)
    expect(label()).toBe('unreachable')
  })

  it('13. does not poll while offline and recovers when the browser is online', async () => {
    const { server, posts } = scripted('down')
    await advance(1_500)
    press(/RMSE migration/)
    submit()
    act(() => online(false))
    await advance(0)
    expect(label()).toBe('offline')
    expect(screen.getByRole('heading', { name: 'You appear to be offline' })).toBeInTheDocument()
    expect(await timers()).toBe(0)
    const before = server.calls.length
    act(recheck)
    await advance(5 * MINUTE)
    expect(server.calls).toHaveLength(before)
    server.mode = 'up'
    act(() => online(true))
    await advance(0)
    expect(label()).toBe('ready')
    expect(posts()).toHaveLength(0)
  })

  it.each([0, 500, 2_500])('14. makes no request or update after unmounting at %i ms', async (when) => {
    const error = vi.spyOn(console, 'error')
    const { server, view } = scripted('hang')
    await advance(5_000 + when)
    press(/RMSE migration/)
    submit()
    const before = server.calls.length
    view.unmount()
    expect(await timers()).toBe(0)
    server.mode = 'up'
    await advance(5 * MINUTE)
    expect(server.calls).toHaveLength(before)
    expect(error).not.toHaveBeenCalled()
  })

  it.each([['starting', 2_000], ['down', WINDOW]] as const)('15. opens the prepared sample while the server is %s', async (_, when) => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(sample))))
    scripted('down')
    await advance(when)
    const hint = screen.getByText(/is a saved sample that works without the server/i)
    fireEvent.click(within(hint).getByRole('link', { name: 'Migration Lab' }))
    // The new address is announced by an event of its own.
    await advance(10)
    expect(screen.getByRole('heading', { name: 'Migration Lab', level: 1 })).toHaveFocus()
    expect(within(screen.getByRole('navigation', { name: 'Main' })).getByRole('link', { name: 'Migration Lab' })).toHaveAttribute('aria-current', 'page')
    vi.unstubAllGlobals()
  })
})

describe('Start-up presentation', () => {
  beforeEach(() => { vi.useFakeTimers() })

  it('does not call an example version unlisted before the versions load', async () => {
    const { server } = scripted('down')
    press(/RMSE migration/)
    await advance(2_000)
    expect(screen.getByLabelText('New version')).toHaveValue('1.8.0')
    expect(screen.queryByText(/unlisted/)).not.toBeInTheDocument()
    server.mode = 'up'
    await advance(MINUTE)
    expect(screen.queryByText(/unlisted/)).not.toBeInTheDocument()
  })

  it('announces each state change once, not each check', async () => {
    const { server } = scripted('down')
    const region = document.querySelector('.server-strip [role=status]')!
    const announced: (string | null)[] = []
    const observer = new MutationObserver(() => announced.push(region.textContent))
    observer.observe(region, { childList: true, characterData: true, subtree: true })
    await advance(MINUTE)
    server.mode = 'up'
    await advance(10_000)
    observer.disconnect()
    expect(announced).toEqual([STRIP.starting, STRIP.ready])
    // The strip is the only place that speaks about the server.
    expect(document.querySelectorAll('.server-strip [role], .server-strip [aria-live]')).toHaveLength(1)
  })

  it('leaves focus where the visitor moved it and announces the finished result', async () => {
    const { server } = scripted('down')
    await advance(0)
    press(/RMSE migration/)
    submit()
    const elsewhere = screen.getByRole('button', { name: /Manhattan clustering/ })
    elsewhere.focus()
    server.mode = 'up'
    await advance(8_000)
    expect(screen.getByRole('heading', { name: 'Use this call on 1.8.0' })).toBeInTheDocument()
    expect(elsewhere).toHaveFocus()
    expect(screen.getByText('Your investigation has finished.')).toHaveAttribute('role', 'status')
  })
})
