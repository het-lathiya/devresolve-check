import { z } from 'zod'

const slug = z.string().regex(/^[a-z0-9]+(?:-[a-z0-9]+)*$/).max(120)
const runId = z.string().regex(/^[0-9a-f]{16}$/)
const digest = z.string().regex(/^[0-9a-f]{64}$/)
const text = z.string().min(1).max(2000)
const count = z.number().int().min(0)
const prior = z.literal('1.3.2')
const target = z.literal('1.8.0')
const systemType = z.enum(['deterministic', 'scripted', 'local_model', 'hosted_model', 'provider_failure', 'fallback',
  'unsupported', 'correct_refusal'])
export type SystemType = z.infer<typeof systemType>

const comparison = z.object({
  question: slug, verdict: text, seeds: count,
  prior_inputs: z.record(z.string(), z.unknown()), target_inputs: z.record(z.string(), z.unknown()),
})
const comparisons = z.record(runId, comparison)
export type Comparison = z.infer<typeof comparison>

const values = z.array(z.number()).min(1).max(1000)
const reading = z.object({
  version: z.enum(['1.3.2', '1.8.0']), code: text, value: z.number(), mean: z.number(), values,
  warnings: z.array(text), error: z.boolean(), run_id: runId,
})
export type Reading = z.infer<typeof reading>
/** How the signature of one version writes the default, as Python shows it, and how many starts it stands for. */
const setting = z.object({ default: text, tries: count.min(1) })
const pairs = (one: number[], other: number[], test: (one: number, other: number) => boolean) =>
  one.filter((value, index) => test(value, other[index])).length
const headline = z.object({
  symbol: text, entry_id: slug, measure: z.literal('inertia'), lower_is_better: z.literal(true), data: text,
  random_state: z.number().int(), seeds: count.min(1), prior: reading, target: reading, repaired: reading, repair: text,
  points: count.min(1), clusters: count.min(1),
  // Starts, compared one by one: the new version against the old one, and the repaired call against the old one.
  worse: count, better: count, equal_after_repair: count,
  signature: z.object({ parameter: text, prior: setting, target: setting }),
}).refine((item) => item.prior.version === '1.3.2' && item.target.version === '1.8.0' && item.repaired.version === '1.8.0' &&
  [item.prior, item.target, item.repaired].every((side) => side.values.length === item.seeds && side.values[0] === side.value) &&
  item.worse === pairs(item.target.values, item.prior.values, (now, before) => now > before) &&
  item.better === pairs(item.target.values, item.prior.values, (now, before) => now < before) &&
  item.equal_after_repair === pairs(item.repaired.values, item.prior.values, (now, before) => now === before))
export type Headline = z.infer<typeof headline>

const example = z.object({
  id: slug, title: text, before: text, after: text, command: z.array(text).min(1), exit_code: count.max(3),
  status: z.enum(['preserved', 'changed', 'documented', 'undecided']),
  basis: z.enum(['verified', 'documented_only']).nullable(), detail: text,
  settings_before: z.array(text), settings_after: z.array(text), entry_ids: z.array(slug), run_ids: z.array(runId),
})
export type Example = z.infer<typeof example>

/** One file with three calls, judged by the checker. `reason` is a written sentence about exactly this answer. */
const startCheck = z.object({
  file: text, before: text, after: text, command: z.array(text).min(1), exit_code: count.max(3),
  // The checker reads code and never runs it.
  lines_executed: z.literal(0),
  calls: z.array(z.object({
    line: count.min(1), old_line: count.min(1), old_code: text, status: example.shape.status, detail: text, reason: text,
    entry_ids: z.array(slug), run_ids: z.array(runId),
  })).min(1),
}).refine((item) => item.calls.every((call) => call.line <= item.after.split('\n').length))
export type StartCheck = z.infer<typeof startCheck>
const modulePart = z.object({ name: text, different: count, same: count, documented: count })
/** The list of changes in numbers, counted from the same list that the page Changes reads. */
const changeCounts = z.object({
  entries: count, tested: count, documented: count, runs: count, different: count, same: count,
  // How many of the saved runs used how many random seeds. 0 means one fixed input.
  seeds: z.array(z.object({ seeds: count, runs: count })).min(1),
  modules: z.array(modulePart).min(1),
  samples: z.array(z.object({ id: slug, symbol: text, parameter: text.nullable(), verdict: text })).min(1),
}).refine((item) => item.tested === item.different + item.same && item.entries === item.tested + item.documented &&
  item.runs === item.seeds.reduce((sum, part) => sum + part.runs, 0) &&
  (['different', 'same', 'documented'] as const).every((part) =>
    item[part] === item.modules.reduce((sum, module) => sum + module[part], 0)))
export type ChangeCounts = z.infer<typeof changeCounts>
const share = z.object({ numerator: count, denominator: count.min(1) }).refine((item) => item.numerator <= item.denominator)
/** Changed calls that a method accepted as unchanged. */
const wrongFixes = z.object({
  cases: count.min(1), decided: share,
  rows: z.array(z.object({ system: slug, label: text, run_id: runId, accepted: share })).min(1),
})
const labSample = z.object({ title: text, file: text, line: count.min(1), status: text })

const cell = z.object({ metric: slug, kind: z.enum(['share', 'mean', 'value']), numerator: z.number(), denominator: count })
  .refine((item) => item.kind !== 'share' || (item.numerator >= 0 && item.numerator <= item.denominator))
export type Cell = z.infer<typeof cell>
const row = z.object({
  system: slug, label: text, role: z.enum(['baseline', 'system', 'not measured']), system_type: systemType.nullable(),
  run_id: runId.nullable(), cells: z.array(cell), families: z.array(z.object({ family: slug, cells: z.array(cell) })),
}).refine((item) => item.role === 'not measured' ? !item.run_id && !item.cells.length && !item.families.length
  : Boolean(item.run_id && item.system_type))
export type Row = z.infer<typeof row>
const table = z.object({
  id: slug, title: text, short: text, question: text, data_name: slug, basis: text, note: text,
  columns: z.array(z.object({ metric: slug, label: text, better: z.enum(['lower', 'higher']) })).min(1), rows: z.array(row).min(1),
}).refine((item) => item.rows.every((line) => line.role === 'not measured' ||
  item.columns.every((column) => line.cells.some((value) => value.metric === column.metric))))
export type Table = z.infer<typeof table>
/** A share of projects and its 95% interval, as fractions. */
const rateOf = z.object({ numerator: count, denominator: count.min(1), low: z.number().min(0), high: z.number().max(1) })
  .refine((item) => item.low <= item.numerator / item.denominator && item.numerator / item.denominator <= item.high)
const versions = z.object({ below_1_4: count, allows_1_4: count, says_nothing: count, unclear: count })
/** The study of public projects. It holds totals only, and no name of a project. */
const publicCode = z.object({
  id: slug, title: text, short: text, question: text, note: text, file: text, time: text, checker_commit: text,
  rules_hash: digest, sample_hash: digest, candidates: count, drawn: count.min(1),
  not_fetched: count, not_read: count, no_scikit_learn: count, with_scikit_learn: count.min(1),
  rows: z.array(z.object({
    count: text, label: text, of_drawn: rateOf, of_scikit_learn: rateOf, calls: count, calls_in_tests_or_examples: count, projects_in_other_code: count,
  })).min(1),
  top_changes: z.array(z.object({
    id: slug, symbol: text, parameter: text.nullable(), basis: z.enum(['verified', 'documented_only']), silent: z.boolean(),
    projects: count, projects_in_other_code: count, calls: count,
  })),
  not_analysed: z.array(z.object({ reason: text, projects: count, calls_or_files: count })),
  undecided: z.object({ projects: count, projects_without_a_finding: count, calls: count }),
  versions, versions_with_silent: versions,
  reading: z.object({ drawn: count.min(1), right: count, wrong: count, unclear: count, low: z.number().min(0), high: z.number().max(1), no_effect_at_least: count })
    .refine((item) => item.drawn === item.right + item.wrong + item.unclear && item.no_effect_at_least <= item.right &&
      item.low <= item.right / item.drawn && item.right / item.drawn <= item.high),
  checker_faults: z.array(z.object({ description: text, findings: count.min(1), projects: count.min(1) })),
}).refine((item) => item.rows.some((row) => row.count === 'silent') && item.rows.every((row) =>
  row.projects_in_other_code <= row.of_drawn.numerator && row.calls_in_tests_or_examples <= row.calls)).refine((item) => item.drawn === item.not_fetched + item.not_read + item.no_scikit_learn + item.with_scikit_learn &&
  item.rows.every((row) => row.of_drawn.denominator === item.drawn && row.of_scikit_learn.denominator === item.with_scikit_learn))
export type PublicCode = z.infer<typeof publicCode>
const run = z.object({
  time: text, code_sha: text, tree: z.enum(['clean', 'changed']), command: z.array(text).min(1), data_name: slug,
  data_hash: digest, system: slug, system_type: systemType, seed: z.number().int().nullable(), cases: count,
})
export type RunSummary = z.infer<typeof run>

const trace = z.object({
  system: slug, system_type: systemType, pair: slug, old_call: text, new_call: text, budget: count, runs_used: count,
  outcome: text, command: z.array(text).min(1),
  steps: z.array(z.object({
    number: count.min(1), action: z.enum(['look_up', 'try_input', 'stop']),
    input: z.record(z.string(), z.unknown()).nullable(), verdict: z.string().nullable(), note: text,
  })).min(1).max(200),
})
export type Trace = z.infer<typeof trace>

// Each view checks only its own part, so one damaged table cannot take the first screen with it.
const agentRun = z.object({
  id: text, program: slug, inputs: z.record(z.string(), z.unknown()), seeds: count,
  agree: z.enum(['yes', 'no', 'by_chance', 'not_decided']), rows: z.array(z.object({ name: text, prior: text, target: text })).min(1),
})
/** One saved question of the agent study with its searches, its runs of both versions and its answer. */
const agentExample = z.object({
  kind: z.enum(['first', 'first_with_program', 'first_wrong']), file: text, question: slug, code: text, data: text,
  searches: z.array(z.object({
    query: text, version: z.enum(['1.3.2', '1.8.0']), passages: count, quotes: z.array(z.object({ passage: text, text })),
  })),
  runs: z.array(agentRun), verdict: text.nullable(), explanation: text.nullable(), supported: z.boolean(),
  right_answer: text, right: z.boolean(), requests: count.min(1), seconds: z.number().min(0),
}).refine((item) => item.right === (item.verdict === item.right_answer) && !(item.right && item.kind === 'first_wrong'))
export type AgentExample = z.infer<typeof agentExample>

export const parts = {
  home: z.object({
    headline, comparisons, start_check: startCheck, changes: changeCounts, wrong_fixes: wrongFixes,
    examples: z.array(example).min(1), lab_samples: z.array(labSample).min(1), public_code: publicCode,
  }).refine((data) => [data.headline.prior.run_id, data.headline.target.run_id, data.headline.repaired.run_id,
    ...data.start_check.calls.flatMap((call) => call.run_ids)].every((id) => id in data.comparisons)),
  check: z.object({ examples: z.array(example).min(1), comparisons }).refine((data) =>
    data.examples.every((item) => item.run_ids.every((id) => id in data.comparisons))),
  results: z.object({ basis: text, tables: z.array(table).min(1), public_code: publicCode, agent: z.array(agentExample).min(2), runs: z.record(runId, run) }).refine((data) =>
    data.tables.every((item) => item.rows.every((line) => !line.run_id || line.run_id in data.runs))),
  how: z.object({ trace: trace.nullable() }),
}
const envelope = z.object({ site_version: z.literal(2), prior, target })

const verdict = z.enum(['same_on_tested_inputs', 'same_after_alignment', 'within_random_variation', 'changed_default',
  'behaviour_change', 'breaks', 'warns', 'unresolved', 'not_tested'])
const entry = z.object({
  id: slug, family: slug, symbol: text, aliases: z.array(text), parameter: text.nullable(),
  kind: z.enum(['removed', 'renamed', 'default_changed', 'added', 'deprecated', 'behaviour']),
  status: z.enum(['verified', 'documented only']), verdict, condition: text.nullable(),
  old_behaviour: text, new_behaviour: text, action: text.nullable(),
  evidence: z.array(z.object({
    version: z.enum(['1.3.2', '1.8.0']), source: z.enum(['docstring', 'changelog', 'signature']), object: text,
    section: text, summary: text,
    url: z.string().regex(/^https:\/\/scikit-learn\.org\/1\.(?:3|8)\/modules\/generated\/[A-Za-z0-9_.]+\.html$/).nullable(),
  })),
  run_ids: z.array(runId),
}).refine((item) => (item.status === 'verified') === item.run_ids.length > 0 &&
  (item.status === 'verified') === (item.verdict !== 'not_tested'))
export type Entry = z.infer<typeof entry>
export const catalogSchema = z.object({
  public_version: z.literal(1), prior, target,
  counts: z.object({ entries: count, verified: count, documented_only: count, runs: count }),
  entries: z.array(entry).min(1), runs: z.record(runId, z.object({ question: slug, verdict, seeds: count })),
}).refine(({ counts, entries, runs }) => {
  const verified = entries.filter((item) => item.status === 'verified').length
  return counts.entries === entries.length && counts.verified === verified &&
    counts.documented_only === entries.length - verified && counts.runs === Object.keys(runs).length &&
    entries.every((item) => item.run_ids.every((id) => id in runs))
})
export type Catalog = z.infer<typeof catalogSchema>

/** `missing`: not on the server. `unreachable`: no answer. `damaged`: an answer of another shape. */
export class DataProblem extends Error {
  constructor(readonly kind: 'missing' | 'unreachable' | 'damaged', readonly file: string) { super(`${file}: ${kind}`) }
}

const TIMEOUT_MS = 20_000
const MAX_CHARACTERS = 4_000_000

export async function readJson(file: string): Promise<unknown> {
  let response: Response
  let body: string
  try {
    // no-cache still allows the stored copy, but only after the server confirmed it.
    response = await fetch(`${import.meta.env.BASE_URL}data/${file}`, { cache: 'no-cache', signal: AbortSignal.timeout(TIMEOUT_MS) })
    body = await response.text()
  } catch { throw new DataProblem('unreachable', file) }
  // A host can answer a missing file with its own page and the status 200.
  if (response.status === 404 || response.headers.get('content-type')?.includes('text/html')) throw new DataProblem('missing', file)
  if (!response.ok) throw new DataProblem('unreachable', file)
  if (body.length > MAX_CHARACTERS) throw new DataProblem('damaged', file)
  try { return JSON.parse(body) } catch { throw new DataProblem('damaged', file) }
}

function shaped<T>(schema: z.ZodType<T>, value: unknown, file: string): T {
  const result = schema.safeParse(value)
  if (!result.success) throw new DataProblem('damaged', file)
  return result.data
}

export function readPart<T>(schema: z.ZodType<T>, value: unknown): T {
  shaped(envelope, value, 'site.json')
  return shaped(schema, value, 'site.json')
}

export const readCatalog = (value: unknown): Catalog => shaped(catalogSchema, value, 'catalog.json')
