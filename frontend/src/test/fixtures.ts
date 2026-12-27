import { vi } from 'vitest'
import type { Investigation, InvestigationInput, Source, Action } from '../api/types'
import { createApiClient } from '../api/client'

export const ID = '1234567890abcdef1234567890abcdef'
export const ORIGIN = 'http://127.0.0.1:8000'
export const versions = ['1.3.2', '1.8.0']
export const rmseInput: InvestigationInput = {
  report: 'mean_squared_error(squared=False) needs RMSE', target: '1.8.0', prior: '1.3.2',
}

function source(symbol: string, module: string, target = '1.8.0', section = 'signature'): Source {
  return {
    id: `sklearn-${target}-${symbol}-${section}`, version: target,
    url: `https://scikit-learn.org/${target.split('.').slice(0, 2).join('.')}/modules/generated/sklearn.${module}.${symbol}.html#sklearn.${module}.${symbol}`,
  }
}

function answer(action: Action, sources: Source[], text: string, check: string, target = '1.8.0'): Investigation {
  return {
    request_id: ID, status: 'answer', mode: 'local', target, action,
    claims: [{ text, evidence_ids: sources.map((item) => item.id) }], sources,
    question: null, reason: null, check, tool_calls: 0,
  }
}

export const rmse = answer(
  { kind: 'replace_function', symbol: 'mean_squared_error', new: 'root_mean_squared_error', drop: ['squared'] },
  [source('mean_squared_error', 'metrics'), source('root_mean_squared_error', 'metrics')],
  'Use root_mean_squared_error without squared to preserve RMSE in the original units.',
  'For actual [0, 0] and predicted [0, 4], verify RMSE is approximately 2.828427; ordinary MSE is 8.0.',
)
export const older = answer(
  { kind: 'explain', symbol: 'mean_squared_error', arguments: { squared: false }, drop: [] },
  [source('mean_squared_error', 'metrics', '1.3.2')], 'On 1.3.2, squared=False requests RMSE.',
  'Verify RMSE is approximately 2.828427.', '1.3.2',
)
export const encoder = answer(
  { kind: 'rename_arg', symbol: 'OneHotEncoder', old: 'sparse', new: 'sparse_output', value: false, linkage: null },
  [source('OneHotEncoder', 'preprocessing'), source('OneHotEncoder', 'preprocessing', '1.8.0', 'sparse_output')],
  'Use sparse_output=False to preserve dense array output.', 'Verify the encoded result is a dense array with the expected entries.',
)
export const cluster = answer(
  { kind: 'rename_arg', symbol: 'AgglomerativeClustering', old: 'affinity', new: 'metric', value: 'manhattan', linkage: 'average' },
  [source('AgglomerativeClustering', 'cluster'), source('AgglomerativeClustering', 'cluster', '1.8.0', 'metric'),
    source('AgglomerativeClustering', 'cluster', '1.8.0', 'linkage')],
  "Use metric='manhattan' and keep linkage='average'.", 'Verify the intended partition.',
)
export const ask: Investigation = {
  request_id: ID, status: 'ask', mode: 'local', target: null, action: null, claims: [], sources: [],
  question: 'What exact scikit-learn version is imported by the failing Python interpreter?',
  reason: null, check: null, tool_calls: 0,
}
export const abstain: Investigation = {
  request_id: ID, status: 'abstain', mode: 'local', target: '1.8.0', action: null, claims: [], sources: [],
  question: null, reason: 'The specified API is outside the supported scikit-learn scope.', check: null, tool_calls: 0,
}

export function jsonResponse(body: unknown, status = 200, headers: HeadersInit = {}) {
  return new Response(JSON.stringify(body), {
    status, headers: { 'Content-Type': 'application/json', 'X-Request-ID': ID, ...headers },
  })
}

export function errorResponse(status: number, headers: HeadersInit = {}) {
  const codes: Record<number, string> = { 413: 'body_too_large', 422: 'validation_error', 429: 'rate_limited',
    503: 'index_unavailable', 500: 'internal_error' }
  return jsonResponse({ request_id: ID, code: codes[status], message: 'Private diagnostic text to exclude.' }, status, headers)
}

export function mockApi(handler: (input: InvestigationInput, signal: AbortSignal | null) => Response | Promise<Response> = () => jsonResponse(rmse),
  timeoutMs?: number) {
  const posts: InvestigationInput[] = []
  const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input))
    if (url.pathname === '/healthz') return jsonResponse({ status: 'ok', build_id: 'test' })
    if (url.pathname === '/readyz') return jsonResponse({ status: 'ready', build_id: 'test', index_version: 'test-index', versions })
    if (url.pathname === '/v1/versions') return jsonResponse({ versions })
    if (url.pathname === '/v1/investigations') {
      const payload = JSON.parse(String(init?.body)) as InvestigationInput
      posts.push(payload)
      return handler(payload, init?.signal ?? null)
    }
    throw new Error('Unexpected endpoint')
  })
  return { client: createApiClient(ORIGIN, { fetcher, timeoutMs }), fetcher, posts }
}

export function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((done) => { resolve = done })
  return { promise, resolve }
}

export function awaitAbort(signal: AbortSignal | null): Promise<Response> {
  return new Promise((_, reject) => {
    const abort = () => reject(new DOMException('Aborted', 'AbortError'))
    if (signal?.aborted) abort()
    else signal?.addEventListener('abort', abort, { once: true })
  })
}
