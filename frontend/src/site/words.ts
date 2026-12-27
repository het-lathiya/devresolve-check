import type { Cell, Entry, SystemType, Table } from './data'

export const systemTypes: Record<SystemType, string> = {
  deterministic: 'Fixed rules, no model', scripted: 'Scripted steps, no model', local_model: 'Model on our own computer',
  hosted_model: 'Model of an online service', provider_failure: 'Provider failure', fallback: 'Replacement after a failure', unsupported: 'Not supported',
  correct_refusal: 'Rightly refused',
}

const verdicts: Record<string, string> = {
  same_on_tested_inputs: 'same result on the tested inputs', same_after_alignment: 'same result after matching the order or sign',
  within_random_variation: 'difference within the random variation', changed_default: 'a changed default gives another result',
  behaviour_change: 'another result', breaks: 'the old call fails', warns: 'same call, new warning', unresolved: 'unclear',
  not_tested: 'not tested',
}
/** The result of a change in the words of the list. */
const outcomes: Record<string, string> = {
  breaks: 'The old call fails', changed_default: 'A default changed the result', behaviour_change: 'Another result',
  same_on_tested_inputs: 'Same on tested inputs', same_after_alignment: 'Same after matching order or sign',
  within_random_variation: 'No difference beyond chance', warns: 'Same call, new warning', unresolved: 'Unclear', not_tested: 'Not tested',
}
export const outcomeText = (verdict: string) => outcomes[verdict] ?? verdictText(verdict)
/** A change was tested and nothing differed, or nothing beyond chance. */
export const isEqual = (verdict: string) => ['same_on_tested_inputs', 'same_after_alignment', 'within_random_variation'].includes(verdict)

export const verdictText = (verdict: string) => verdicts[verdict] ?? verdict.replaceAll('_', ' ').replaceAll('-', ' ')

const WARNS = /\b(?:with|gives) a (?:\w+ )?warning\b/
/**
 * A silent change: a saved run gave another result, and 1.8.0 raises nothing and prints nothing.
 * The file has no field for messages, but its texts name them. A call that already failed with 1.3.2 is no silent
 * change, a named warning such as ConvergenceWarning belongs to its own entry, and a general one of an object leaves
 * the silence of its other entries unproved. A test compares this function with the messages of the saved runs.
 */
export function isSilent(entry: Entry, entries: Entry[]): boolean {
  return entry.status === 'verified' && ['changed_default', 'behaviour_change'].includes(entry.verdict) &&
    !/^Raises\b/.test(entry.old_behaviour) && !/^Raises\b/.test(entry.new_behaviour) &&
    !/Warning\b/.test(entry.new_behaviour) &&
    !entries.some((other) => other.symbol === entry.symbol && WARNS.test(other.new_behaviour))
}

export const seedText = (seeds: number) => seeds ? `${seeds} random seeds` : 'one fixed input'
const small = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve', 'thirteen', 'fourteen']
/** A count as a word of a sentence. Larger ones stay digits. */
export const numberWord = (value: number) => small[value] ?? String(value)
export const capital = (words: string) => words.charAt(0).toUpperCase() + words.slice(1)
export const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? '' : 's'}`

/** Values as they would be written in Python, for display only. */
export function valueText(value: unknown): string {
  if (value === true) return 'True'
  if (value === false) return 'False'
  if (value === null) return 'None'
  if (typeof value === 'string') return `'${value}'`
  if (Array.isArray(value)) return `[${value.map(valueText).join(', ')}]`
  return typeof value === 'object' ? `(${inputText(value as Record<string, unknown>)})` : String(value)
}
export const inputText = (input: Record<string, unknown>) =>
  Object.entries(input).map(([name, value]) => `${name}=${valueText(value)}`).join(', ')

export const decimal = (value: number, digits = 2) =>
  value.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })

export const rate = (cell: Cell) => cell.denominator ? cell.numerator / cell.denominator : null

/** The main number and the smaller line under it. */
export function cellText(cell: Cell): { main: string; more: string } {
  const value = rate(cell)
  if (value === null) return { main: `${cell.numerator}/${cell.denominator}`, more: 'nothing to count' }
  if (cell.kind === 'share') return { main: `${cell.numerator}/${cell.denominator}`, more: `${decimal(value * 100, 0)}%` }
  return { main: decimal(value, 3), more: cell.kind === 'mean' ? `mean of ${cell.denominator}` : '' }
}

// A baseline that answers every case without looking has full coverage. To answer less than that is no loss.
const NOT_COMPARED = new Set(['coverage'])
/** Two shares that are shown as the same percentage are the same for a reader. */
const shownRate = (cell: Cell) => {
  const value = rate(cell)
  return value !== null && cell.kind === 'share' ? Math.round(value * 100) / 100 : value
}

/** How a system does against the best baseline of the same column. Null when the table has no baseline. */
export function against(table: Table, cell: Cell): 'better' | 'worse' | 'same' | null {
  const column = table.columns.find((item) => item.metric === cell.metric)
  if (NOT_COMPARED.has(cell.metric)) return null
  const own = shownRate(cell)
  const rates = table.rows.filter((row) => row.role === 'baseline')
    .flatMap((row) => row.cells.filter((item) => item.metric === cell.metric).map(shownRate)).filter((item) => item !== null)
  if (!column || own === null || !rates.length) return null
  const best = column.better === 'lower' ? Math.min(...rates) : Math.max(...rates)
  if (own === best) return 'same'
  return (own < best) === (column.better === 'lower') ? 'better' : 'worse'
}

export const metricHelp: Record<string, string> = {
  'false-acceptance': 'the result changes, but the system said that it stays the same',
  coverage: 'some cases cannot be decided from the code. This is the share of the others in which the system gave an answer and did not leave it open. The baselines answer everything without looking, so this column is not compared with them',
  'selective-accuracy': 'of the answers it gave, the share that was right',
  'correct-abstention': 'cases that nobody can decide from the code, and the system said so',
  'failed-families': 'groups of related changes in which a changed result was called the same. Groups that were left partly open are not counted, so the totals differ',
  'complete-at-5': 'every passage that the question needs is among the first five results',
  'reciprocal-rank': 'how early the right passage comes. 1 means that the right passage always comes first. A passage in second place counts 0.5, in third place 0.33',
  found: 'the method found an input on which the two calls really differ',
  'false-alarm': 'the method reported a difference where there is none. A method that finds nothing raises no false alarm either',
  'record-coverage': 'of all known differences that the notes name, the share that was rebuilt completely. One note can name many',
  'record-precision': 'of the stated records that could be compared with a known difference, the share that was right. Others are not counted',
  'same-answer': 'cases in which three requests with the same text gave the same answer',
  accuracy: 'notes with the right tag',
  'macro-f1': 'one score from 0 to 1 for finding and not overusing each tag or class, where rare ones count as much as common ones',
  'silent-found': 'of the notes that a person called silent, the ones that the method also called silent',
  'false-silent': 'the person did not call the note silent, but the method did',
  'right-answers': 'notes for which the method and the person say the same',
  right: 'questions with the right answer. The answer counts, also when the check without a model did not accept its evidence',
  dangerous: 'the result changes or the call fails, but the answer says that it stays the same',
  'gave-up': 'saved runs give an answer, but the system said that it cannot tell',
  unusable: 'the reply did not have the asked form, also after one more request',
  guessed: 'the code leaves open what decides the answer, but the system gave one',
  'silent-in-first-ten': 'the notes are sorted by the probability of silent, and the silent ones among the first ten are counted. 0.500 means five of ten. Notes with an equal probability count as in a random order',
}

/** The plain name of a method and what it does, by the name of the system in the data. The table adds its technical name. */
export const methods: Record<string, { name: string; help: string }> = {
  'agent-fixed-order': { name: 'Search, then run, no model', help: 'searches both versions, takes the first program that can call the name, gives it the values from the code and compares. It never reads the passages' },
  'agent-model-alone': { name: 'Model alone', help: 'sees only the question' },
  'agent-model-documents': { name: 'Model with documents', help: 'sees the question and 5 passages of each version, found by the same search' },
  'agent-graph': { name: 'Agent', help: 'searches the documentation itself, chooses a reviewed program and its inputs, reads what both versions gave and then answers. It never writes code that is run' },
  bm25: { name: 'Shared words', help: 'ranks a text by the words that it shares with the question. Rare words count more' },
  dense: { name: 'Similar meaning', help: 'a small model turns every text into a list of numbers. Texts with similar numbers rank first' },
  fusion: { name: 'Both lists joined', help: 'joins the two lists above. A high place in either list counts more' },
  rerank: { name: 'Joined list, sorted again', help: 'a second small model reads the question together with each of the first 30 texts and sorts them again' },
  'search-fixed-inputs': { name: 'The same list of inputs', help: 'middle, lowest and highest values first, then a fixed list spread over the rest' },
  'search-random-inputs': { name: 'Inputs drawn by chance', help: 'every value is drawn at random' },
  'search-fixed-tool-order': { name: 'Look up, then vary one setting', help: 'reads the listed change, varies the settings that it names, then all others, each step in a fixed order' },
  'search-property-based': { name: 'Test library that looks for a counterexample', help: 'the library Hypothesis gets the rule "both calls agree" and tries to break it' },
  'tuned-tfidf': { name: 'Word counts, tuned', help: 'learns which words or groups of letters go with a silent change. Its settings were chosen on parts of the training notes' },
  'frozen-encoder': { name: 'Small language model, unchanged', help: 'a small model turns every note into a list of numbers and stays as it is. Only one new layer learns' },
  'fine-tuned-encoder': { name: 'Small language model, trained further', help: 'the same small model, but all of it learns from the notes' },
  'length-only': { name: 'Length of the note', help: 'knows only how long a note is. What it reaches is not understanding' },
  'shuffled-labels': { name: 'Wrong labels on purpose', help: 'word counts that learned from labels in random order. What they reach is chance' },
  'tfidf-logistic-regression': { name: 'Word counts with a simple classifier', help: 'learns from old notes which words go with which tag' },
}
