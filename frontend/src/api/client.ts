import type { ZodType } from 'zod'
import { errorSchema, healthSchema, investigationSchema, readinessSchema, requestId, versionsSchema } from './types'
import type { Investigation, InvestigationInput } from './types'

export type FailureKind = 'configuration' | 'network' | 'offline' | 'timeout' | 'cancelled' | 'invalid-response' | 'http' | 'unreachable'

export class ApiFailure extends Error {
  constructor(
    public readonly kind: FailureKind,
    public readonly status?: number,
    public readonly requestId?: string,
    public readonly retryAfter?: number,
    public readonly code?: string,
  ) {
    super(kind)
    this.name = 'ApiFailure'
  }
}

export const INVESTIGATION_TIMEOUT_MS = 15_000
const PROBE_TIMEOUT_MS = 5_000

export function apiOrigin(value: string | undefined): string {
  const url = new URL(value === undefined ? 'http://127.0.0.1:8000' : value.trim())
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password ||
      url.pathname !== '/' || url.search || url.hash) throw new ApiFailure('configuration')
  return url.origin
}

export function retryAfterSeconds(value: string | null, now = Date.now()): number | undefined {
  if (!value) return undefined
  const seconds = /^\d+$/.test(value.trim()) ? Number(value) : (Date.parse(value) - now) / 1000
  return Number.isFinite(seconds) ? Math.max(0, Math.ceil(seconds)) : undefined
}

export type TimedInvestigation = { result: Investigation; durationMs: number }
export type ApiClient = {
  origin: string | null
  health(signal?: AbortSignal): Promise<{ status: 'ok'; build_id: string }>
  readiness(signal?: AbortSignal): Promise<{ status: 'ready'; build_id: string; index_version: string; versions: string[] }>
  versions(signal?: AbortSignal): Promise<{ versions: string[] }>
  investigate(input: InvestigationInput, signal?: AbortSignal): Promise<TimedInvestigation>
}

export function createApiClient(value: string | undefined, options: { fetcher?: typeof fetch; timeoutMs?: number } = {}): ApiClient {
  let origin: string | null
  try { origin = apiOrigin(value) } catch { origin = null }
  const fetcher = options.fetcher ?? ((...args: Parameters<typeof fetch>) => fetch(...args))

  async function call<T>(path: string, schema: ZodType<T>, signal?: AbortSignal, input?: InvestigationInput): Promise<T> {
    if (origin === null) throw new ApiFailure('configuration')
    const controller = new AbortController()
    const cancel = () => controller.abort()
    let expired = false
    if (signal?.aborted) cancel()
    else signal?.addEventListener('abort', cancel, { once: true })
    const timer = window.setTimeout(() => { expired = true; controller.abort() },
      options.timeoutMs ?? (input ? INVESTIGATION_TIMEOUT_MS : PROBE_TIMEOUT_MS))
    try {
      const response = await fetcher(origin + path, {
        method: input ? 'POST' : 'GET', signal: controller.signal, credentials: 'omit',
        cache: 'no-store', redirect: 'error',
        ...(input ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(input) } : {}),
      })
      const headerId = requestId.safeParse(response.headers.get('X-Request-ID'))
      let body: unknown
      try { body = await response.json() } catch { body = undefined }
      if (controller.signal.aborted) throw new ApiFailure(expired ? 'timeout' : 'cancelled')
      if (!response.ok) {
        const error = errorSchema.safeParse(body)
        throw new ApiFailure('http', response.status,
          headerId.success ? headerId.data : error.success ? error.data.request_id : undefined,
          retryAfterSeconds(response.headers.get('Retry-After')), error.success ? error.data.code : undefined)
      }
      const parsed = schema.safeParse(body)
      if (!parsed.success) throw new ApiFailure('invalid-response', undefined, headerId.success ? headerId.data : undefined)
      if (input) {
        const result = investigationSchema.parse(parsed.data)
        if ((headerId.success && result.request_id !== headerId.data) || result.target !== input.target) {
          throw new ApiFailure('invalid-response', undefined, headerId.success ? headerId.data : undefined)
        }
      }
      return parsed.data
    } catch (error) {
      if (expired) throw new ApiFailure('timeout')
      if (signal?.aborted) throw new ApiFailure('cancelled')
      if (error instanceof ApiFailure) throw error
      throw new ApiFailure(navigator.onLine === false ? 'offline' : 'network')
    } finally {
      window.clearTimeout(timer)
      signal?.removeEventListener('abort', cancel)
    }
  }

  return {
    origin,
    health: (signal) => call('/healthz', healthSchema, signal),
    readiness: (signal) => call('/readyz', readinessSchema, signal),
    versions: (signal) => call('/v1/versions', versionsSchema, signal),
    async investigate(input, signal) {
      const start = performance.now()
      const result = await call('/v1/investigations', investigationSchema, signal, input)
      return { result, durationMs: Math.round(performance.now() - start) }
    },
  }
}

export const defaultApi = createApiClient(import.meta.env.VITE_API_BASE_URL)
