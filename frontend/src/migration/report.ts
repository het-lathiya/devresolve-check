import { z } from 'zod'
import { actionSchema, sourceSchema } from '../api/types'
import type { Source } from '../api/types'

const hex24 = z.string().regex(/^[a-f0-9]{24}$/)
const sha256 = z.string().regex(/^[a-f0-9]{64}$/)
const count = z.number().int().min(0)
const positive = z.number().int().min(1)
const text = z.string().min(1).max(2000)
const path = z.string().min(1).max(4000).refine((name) =>
  !name.startsWith('/') && !name.includes('\\') && !name.includes(':') &&
  Array.from(name).every((char) => char.charCodeAt(0) >= 32) &&
  name.split('/').every((part) => part && part !== '.' && part !== '..'))
const modules = {
  mean_squared_error: 'sklearn.metrics',
  root_mean_squared_error: 'sklearn.metrics',
  OneHotEncoder: 'sklearn.preprocessing',
  AgglomerativeClustering: 'sklearn.cluster',
} as const
const qualified = z.enum([
  'sklearn.metrics.mean_squared_error', 'sklearn.metrics.root_mean_squared_error',
  'sklearn.preprocessing.OneHotEncoder', 'sklearn.cluster.AgglomerativeClustering',
])
const keywords = z.enum(['squared', 'sparse', 'sparse_output', 'affinity', 'metric', 'linkage', 'n_clusters'])
const literal = z.union([z.boolean(), z.number().finite().min(-1e9).max(1e9), z.null(),
  z.enum(['euclidean', 'manhattan', 'cosine', 'precomputed', 'average', 'ward', 'complete', 'single'])])

const callSchema = z.strictObject({
  id: hex24, path, line: positive, column: positive, scope: text, context: text,
  symbol: qualified.nullable(), module: z.enum(['sklearn.metrics', 'sklearn.preprocessing', 'sklearn.cluster']).nullable(),
  resolution: z.enum(['resolved', 'unresolved']), reason: z.enum(['explicit_supported_import', 'uncertain_or_shadowed_import']),
  arguments: z.partialRecord(keywords, literal), unknown_arguments: z.array(keywords),
  dynamic_kwargs: z.boolean(), positional_count: count, starred_args: z.boolean(), unsupported_keywords: count,
  fingerprint: sha256,
}).refine((call) => {
  const unknown = new Set(call.unknown_arguments)
  return unknown.size === call.unknown_arguments.length && Object.keys(call.arguments).every((name) => !unknown.has(name as z.infer<typeof keywords>)) &&
    (call.resolution === 'resolved'
      ? call.symbol !== null && call.module === call.symbol.slice(0, call.symbol.lastIndexOf('.'))
      : call.symbol === null && call.module === null)
}, 'Invalid call facts')

export const findingStatus = z.enum([
  'compatible', 'deprecated', 'migration_required', 'behavior_change', 'preserved', 'unresolved',
  'unsupported', 'insufficient_evidence', 'added', 'removed', 'ambiguous',
])
export const impact = z.enum(['none', 'advisory', 'migration', 'behavior', 'review'])
const verified = new Set(['compatible', 'deprecated', 'migration_required', 'behavior_change', 'preserved'])

export function sampleSource(source: Source): boolean {
  const matched = /^sklearn-1\.8\.0-(mean_squared_error|root_mean_squared_error|OneHotEncoder|AgglomerativeClustering)-(signature|sparse_output|metric|linkage)$/.exec(source.id)
  if (!matched || source.version !== '1.8.0') return false
  const name = matched[1] as keyof typeof modules
  const section = matched[2]
  if (section !== 'signature' && !(name === 'OneHotEncoder' && section === 'sparse_output') &&
    !(name === 'AgglomerativeClustering' && (section === 'metric' || section === 'linkage'))) return false
  const symbol = modules[name] + '.' + name
  return source.url === `https://scikit-learn.org/1.8/modules/generated/${symbol}.html#${symbol}`
}

const findingSchema = z.strictObject({
  id: hex24, status: findingStatus, impact, certainty: z.enum(['verified', 'uncertain']),
  prior: z.literal('1.3.2'), target: z.literal('1.8.0'), before: callSchema.nullable(), after: callSchema.nullable(),
  candidate_after: z.array(callSchema).max(8), candidate_count: count,
  title: text, rationale: text, expected_behavior: text.nullable(), observed_change: text.nullable(),
  action: actionSchema.nullable(), claims: z.array(z.strictObject({ text, evidence_ids: z.array(text).min(1) })),
  sources: z.array(sourceSchema), verification: text.nullable(), tool_calls: count.max(2), provider_attempts: count.max(4),
}).refine((finding) => {
  if ((!finding.before && !finding.after) || finding.candidate_count < finding.candidate_after.length ||
    (finding.status !== 'ambiguous' && finding.candidate_count !== 0) ||
    ((finding.certainty === 'verified') !== verified.has(finding.status))) return false
  if (finding.certainty === 'uncertain') return !finding.action && !finding.sources.length && !finding.claims.length && !finding.verification
  const ids = new Set(finding.sources.map((source) => source.id))
  const cited = new Set(finding.claims.flatMap((claim) => claim.evidence_ids))
  return !!finding.action && !!finding.verification && !!finding.expected_behavior && ids.size > 0 &&
    ids.size === finding.sources.length && ids.size === cited.size && finding.sources.every((source) => sampleSource(source) && cited.has(source.id))
}, 'Inconsistent finding or documentation')

const coverage = z.strictObject({
  entries_considered: count, files_considered: count, files_inspected: count, files_skipped: count,
  parse_failures: count, directories_skipped: count, bytes_inspected: count, calls_recognized: count,
  calls_unresolved: count, other_calls: count, unsupported_patterns: count, diagnostics_omitted: count,
}).refine((c) => c.files_considered === c.files_inspected + c.files_skipped + c.parse_failures)
const scan = z.strictObject({
  status: z.enum(['complete', 'partial', 'failed']), snapshot_digest: sha256, coverage,
  limits: z.strictObject({
    max_files: positive, max_file_bytes: positive, max_total_bytes: positive, max_depth: positive,
    max_nodes: positive, max_entries: positive, max_calls: positive, max_diagnostics: positive,
  }),
  diagnostics: z.array(z.strictObject({ path: z.string().min(1), code: text })),
})

export const reportSchema = z.strictObject({
  schema_version: z.literal('1.0'), report_id: sha256, analysis_mode: z.literal('comparison'),
  project: z.literal('Upgrade the evaluation pipeline'), sample: z.literal(true),
  prior: z.literal('1.3.2'), target: z.literal('1.8.0'),
  source_corpus_identity: z.literal('c259a96f6c5cef1ca5db82ee66ecf7612b08d903e389236000b11e37f42a33ba'),
  before: scan, after: scan,
  summary: z.strictObject({
    result: z.enum(['scan_failed', 'partial_analysis', 'no_relevant_calls', 'unresolved_analysis',
      'confirmed_findings', 'no_confirmed_incompatibilities']),
    reviewed_files: count, skipped_files: count, failed_files: count, findings: count,
    verified: count, unresolved: count, counts: z.partialRecord(findingStatus, count),
  }),
  findings: z.array(findingSchema).max(100), limitations: z.array(text).min(1),
  review_disposition: z.literal('pending'), review_origin: z.null(), decisions: z.array(z.never()).length(0),
}).refine((report) => {
  const { before, after, summary, findings } = report
  const counts = Object.fromEntries(findingStatus.options.map((status) =>
    [status, findings.filter((finding) => finding.status === status).length]))
  return summary.findings === findings.length && new Set(findings.map((finding) => finding.id)).size === findings.length &&
    summary.verified === findings.filter((finding) => finding.certainty === 'verified').length &&
    summary.verified + summary.unresolved === findings.length &&
    summary.reviewed_files === before.coverage.files_inspected + after.coverage.files_inspected &&
    summary.skipped_files === before.coverage.files_skipped + after.coverage.files_skipped &&
    summary.failed_files === before.coverage.parse_failures + after.coverage.parse_failures &&
    findingStatus.options.every((status) => (summary.counts[status] ?? 0) === counts[status])
}, 'Inconsistent report counts')

export type MigrationReport = z.infer<typeof reportSchema>
export type Finding = z.infer<typeof findingSchema>
export type CallFact = z.infer<typeof callSchema>
export type Decision = 'approved' | 'rejected' | 'uncertain'
export type Decisions = Record<string, Decision>

function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`
  if (value && typeof value === 'object') {
    const record = value as Record<string, unknown>
    return `{${Object.keys(record).sort().map((key) => `${canonical(key)}:${canonical(record[key])}`).join(',')}}`
  }
  return JSON.stringify(value).replace(/[\u007f-\uffff]/g, (char) => '\\u' + char.charCodeAt(0).toString(16).padStart(4, '0'))
}

export async function verifySample(value: unknown): Promise<MigrationReport> {
  const report = reportSchema.parse(value)
  const payload: Record<string, unknown> = { ...report }
  for (const field of ['report_id', 'review_disposition', 'review_origin', 'decisions']) delete payload[field]
  const bytes = new TextEncoder().encode(canonical(payload))
  const digest = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)))
    .map((byte) => byte.toString(16).padStart(2, '0')).join('')
  if (digest !== report.report_id) throw new Error('Sample report identity mismatch.')
  return report
}

export async function loadSample(signal: AbortSignal): Promise<MigrationReport> {
  const response = await fetch(`${import.meta.env.BASE_URL}migration-sample.json`, { signal, cache: 'no-store' })
  if (!response.ok) throw new Error('Sample request failed.')
  const body = await response.text()
  if (body.length > 200_000) throw new Error('Sample report exceeds the size limit.')
  return verifySample(JSON.parse(body))
}

export function exportPayload(report: MigrationReport, decisions: Decisions) {
  const items = report.findings.flatMap((finding) => {
    const decision = decisions[finding.id]
    if (!decision || (decision === 'approved' && finding.certainty !== 'verified')) return []
    return [{
      finding_id: finding.id, decision, verification_status: finding.certainty === 'verified' ? 'verified' : 'unresolved',
      clarification: null, candidate_id: null, resolution: null,
    }]
  })
  return { ...report, review_origin: items.length ? 'browser_sample' : null,
    review_disposition: !items.length ? 'pending' : items.length === report.findings.length ? 'reviewed' : 'in_progress',
    decisions: items }
}
