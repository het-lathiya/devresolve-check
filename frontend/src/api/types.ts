import { z } from 'zod'

const version = z.string().regex(/^\d+\.\d+\.\d+$/)
export const requestId = z.string().regex(/^[A-Za-z0-9_-]{1,80}$/)
const nonempty = z.string().trim().min(1)
const symbol = z.enum(['mean_squared_error', 'root_mean_squared_error', 'OneHotEncoder', 'AgglomerativeClustering'])
const metric = z.enum(['euclidean', 'manhattan', 'cosine', 'precomputed'])
const linkage = z.enum(['ward', 'average', 'complete', 'single'])
const mode = z.enum(['local', 'hosted', 'fallback'])

export const actionSchema = z.discriminatedUnion('kind', [
  z.strictObject({
    kind: z.literal('rename_arg'), symbol,
    old: z.enum(['sparse', 'affinity']), new: z.enum(['sparse_output', 'metric']),
    value: z.union([z.boolean(), metric]), linkage: linkage.nullable().optional(),
  }),
  z.strictObject({
    kind: z.literal('replace_function'), symbol: z.literal('mean_squared_error'),
    new: z.literal('root_mean_squared_error'), drop: z.array(z.literal('squared')),
  }),
  z.strictObject({
    kind: z.literal('explain'), symbol,
    arguments: z.partialRecord(z.enum(['squared', 'sparse_output', 'metric', 'linkage']),
      z.union([z.boolean(), metric, linkage])).default({}),
    drop: z.array(z.literal('squared')).default([]),
  }),
])

export const sourceSchema = z.strictObject({ id: nonempty, version, url: nonempty })
const claim = z.strictObject({ text: nonempty, evidence_ids: z.array(nonempty).min(1) })
const common = { request_id: requestId, mode, tool_calls: z.number().int().min(0).max(1) }
const nonanswer = {
  ...common, target: z.string().nullable(), action: z.null(),
  claims: z.array(claim).length(0), sources: z.array(sourceSchema).length(0), check: z.null(),
}

export const investigationSchema = z.discriminatedUnion('status', [
  z.strictObject({
    ...common, status: z.literal('answer'), target: version, action: actionSchema,
    claims: z.array(claim).min(1), sources: z.array(sourceSchema).min(1),
    question: z.null(), reason: z.null(), check: nonempty,
  }),
  z.strictObject({ ...nonanswer, status: z.literal('ask'), question: nonempty, reason: z.null() }),
  z.strictObject({ ...nonanswer, status: z.literal('abstain'), question: z.null(), reason: nonempty }),
]).refine((response) => {
  if (response.status !== 'answer') return true
  const ids = new Set(response.sources.map((source) => source.id))
  const cited = new Set(response.claims.flatMap((item) => item.evidence_ids))
  return ids.size === response.sources.length && ids.size === cited.size &&
    response.sources.every((source) => source.version === response.target && cited.has(source.id))
}, { message: 'Inconsistent evidence' })

const versions = z.array(version).min(1).refine((values) => new Set(values).size === values.length)
export const versionsSchema = z.strictObject({ versions })
export const healthSchema = z.strictObject({ status: z.literal('ok'), build_id: nonempty })
export const readinessSchema = z.strictObject({
  status: z.literal('ready'), build_id: nonempty, index_version: nonempty, versions,
})
export const errorSchema = z.object({
  request_id: requestId, code: z.enum(['validation_error', 'body_too_large', 'rate_limited',
    'index_unavailable', 'internal_error', 'cors_preflight_denied', 'bad_request', 'not_found', 'method_not_allowed']),
  message: z.string(),
})

export type Investigation = z.infer<typeof investigationSchema>
export type Action = z.infer<typeof actionSchema>
export type Source = z.infer<typeof sourceSchema>
export type Mode = z.infer<typeof mode>
export type InvestigationInput = { report: string; target: string | null; prior?: string | null }
