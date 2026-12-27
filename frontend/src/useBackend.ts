import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiFailure } from './api/client'
import type { ApiClient } from './api/client'

export type ServiceState = {
  kind: 'checking' | 'starting' | 'ready' | 'unavailable' | 'unreachable' | 'configuration'
  offline: boolean
  versions: string[]
  versionsVerified: boolean
}

// A free host sleeps when idle. One wake-up, timed without a saved record, took more than two minutes. The gaps
// are fixed: there is one small server, so spreading clients out gains nothing.
export const CHECK_GAPS_MS = [1_000, 2_000, 4_000, 8_000]
export const START_WINDOW_MS = 240_000
export const READY_FRESH_MS = 5 * 60_000

type Outcome =
  | { kind: 'ready'; versions: string[] }
  | { kind: 'starting' | 'unavailable'; failure: ApiFailure; versions?: string[] }

const isOffline = () => navigator.onLine === false
const asFailure = (error: unknown) => error instanceof ApiFailure ? error : new ApiFailure('invalid-response')
// The application's own 503 proves that it is running. A host's 503 page does not.
const isUnready = (error: ApiFailure) => error.status === 503 && error.code === 'index_unavailable'
const isLost = (error: ApiFailure) => error.kind === 'network' || error.kind === 'timeout' ||
  (!isUnready(error) && [502, 503, 504].includes(error.status ?? 0))

function classify(failures: ApiFailure[]): Outcome {
  const failure = failures.find((item) => item.kind === 'offline') ?? failures.find(isUnready)
  if (failure) return { kind: isUnready(failure) ? 'unavailable' : 'starting', failure }
  const starting = failures.find((item) => isLost(item) || item.kind === 'invalid-response')
  return starting ? { kind: 'starting', failure: starting } : { kind: 'unavailable', failure: failures[0] }
}

async function checkService(client: ApiClient, signal: AbortSignal): Promise<Outcome> {
  const [health, ready, versions] = await Promise.allSettled([
    client.health(signal), client.readiness(signal), client.versions(signal),
  ])
  const failures = [ready, health, versions].flatMap((item) => item.status === 'rejected' ? [asFailure(item.reason)] : [])
  if (ready.status === 'fulfilled' && versions.status === 'fulfilled' && !failures.length) {
    const listed = versions.value.versions
    if (ready.value.versions.length === listed.length && ready.value.versions.every((version) => listed.includes(version))) {
      return { kind: 'ready', versions: listed }
    }
    return { kind: 'unavailable', failure: new ApiFailure('invalid-response'), versions: listed }
  }
  return { ...classify(failures), ...(versions.status === 'fulfilled' ? { versions: versions.value.versions } : {}) }
}

async function checkReadiness(client: ApiClient, signal: AbortSignal): Promise<Outcome> {
  try { await client.readiness(signal) } catch (error) { return classify([asFailure(error)]) }
  return checkService(client, signal)
}

function pause(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const finish = () => {
      window.clearTimeout(timer)
      signal.removeEventListener('abort', finish)
      resolve()
    }
    const timer = window.setTimeout(finish, ms)
    signal.addEventListener('abort', finish, { once: true })
  })
}

export function useBackend(client: ApiClient) {
  const [state, setState] = useState<ServiceState>({
    kind: client.origin ? 'checking' : 'configuration', offline: false, versions: [], versionsVerified: false,
  })
  // Event handlers need the current condition, not the one from their render.
  const kind = useRef<ServiceState['kind']>(state.kind)
  const readyAt = useRef(0)
  const active = useRef<AbortController | null>(null)
  const waiting = useRef(new Set<(failure: ApiFailure | null) => void>())

  const show = useCallback((next: ServiceState['kind'], versions?: string[], offline = false) => {
    kind.current = next
    setState((previous) => ({ kind: next, offline, versions: versions ?? previous.versions, versionsVerified: versions !== undefined }))
  }, [])

  const finish = useCallback((failure: ApiFailure | null) => {
    active.current?.abort()
    active.current = null
    for (const resolve of [...waiting.current]) resolve(failure)
  }, [])

  const goOffline = useCallback(() => {
    if (!client.origin) return
    show('unreachable', undefined, true)
    finish(new ApiFailure('offline'))
  }, [client, show, finish])

  /** Start the only window of bounded checks, replacing any window in progress. */
  const refresh = useCallback(async (label: 'checking' | 'unavailable' = 'checking') => {
    active.current?.abort()
    active.current = null
    if (!client.origin) return
    if (isOffline()) { goOffline(); return }
    const controller = new AbortController()
    const { signal } = controller
    active.current = controller
    const began = Date.now()
    const expired = (delay: number) => Date.now() - began + delay > START_WINDOW_MS
    // A new window during start-up keeps its label instead of flickering.
    show(kind.current === 'starting' ? 'starting' : label)
    let outcome = await checkService(client, signal)
    for (let round = 0; !signal.aborted; round++) {
      if (outcome.kind === 'ready') {
        readyAt.current = Date.now()
        show('ready', outcome.versions)
        finish(null)
        return
      }
      if (outcome.failure.kind === 'offline') { goOffline(); return }
      const gap = CHECK_GAPS_MS[Math.min(round, CHECK_GAPS_MS.length - 1)]
      const last = expired(gap)
      if (!last) {
        show(outcome.kind, outcome.versions)
        await pause(gap, signal)
        if (signal.aborted) return
      }
      // Checked again after the pause because browsers can delay background timers.
      if (last || expired(0)) {
        // An answering server without its index is not an unreachable one.
        const unavailable = outcome.kind === 'unavailable'
        show(unavailable ? 'unavailable' : 'unreachable', outcome.versions)
        finish(unavailable ? outcome.failure : new ApiFailure('unreachable'))
        return
      }
      outcome = await checkReadiness(client, signal)
    }
  }, [client, show, finish, goOffline])

  const canSend = useCallback(() => {
    if (kind.current === 'ready') return Date.now() - readyAt.current <= READY_FRESH_MS
    return kind.current === 'unavailable' || kind.current === 'configuration' || isOffline()
  }, [])

  /** Resolve with null when the service is ready, or with the reason that checks ended. */
  const whenReady = useCallback((signal: AbortSignal) => new Promise<ApiFailure | null>((resolve) => {
    const settle = (failure: ApiFailure | null) => {
      waiting.current.delete(settle)
      signal.removeEventListener('abort', cancel)
      resolve(failure)
    }
    const cancel = () => settle(new ApiFailure('cancelled'))
    signal.addEventListener('abort', cancel, { once: true })
    waiting.current.add(settle)
    if (!active.current) void refresh()
  }), [refresh])

  const markFailure = useCallback((error: ApiFailure) => {
    if (error.kind === 'offline') goOffline()
    else if (isLost(error)) void refresh()
    else if (isUnready(error)) void refresh('unavailable')
  }, [refresh, goOffline])

  const markSuccess = useCallback(() => { if (kind.current !== 'ready') void refresh() }, [refresh])

  useEffect(() => {
    const online = () => { void refresh() }
    void refresh()
    window.addEventListener('offline', goOffline)
    window.addEventListener('online', online)
    return () => {
      active.current?.abort()
      active.current = null
      window.removeEventListener('offline', goOffline)
      window.removeEventListener('online', online)
    }
  }, [refresh, goOffline])

  return { state, refresh, canSend, whenReady, markFailure, markSuccess }
}
