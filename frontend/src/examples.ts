export type FormValues = { report: string; target: string; prior: string; exampleId: string | null }

export const emptyForm: FormValues = { report: '', target: '', prior: '', exampleId: null }

export const examples = [
  {
    id: 'rmse', title: 'RMSE migration', detail: 'Preserve the error measure',
    report: 'mean_squared_error(y_true, y_pred, squared=False) fails after upgrading. I need RMSE in the original units.',
    target: '1.8.0', prior: '1.3.2',
  },
  {
    id: 'encoder', title: 'Dense encoding', detail: 'OneHotEncoder output format',
    report: 'OneHotEncoder(sparse=False) now rejects the keyword. I need a dense matrix.',
    target: '1.8.0', prior: '1.3.2',
  },
  {
    id: 'cluster', title: 'Manhattan clustering', detail: 'Keep metric and linkage',
    report: "AgglomerativeClustering(affinity='manhattan', linkage='average') fails after upgrading. Preserve the same distance and linkage.",
    target: '1.8.0', prior: '1.3.2',
  },
  {
    id: 'unknown', title: 'Unknown target', detail: 'Asks one question',
    report: 'My notebook rejects the sparse option in OneHotEncoder. What should I change?',
    target: '', prior: '',
  },
  {
    id: 'unsupported', title: 'Outside coverage', detail: 'No answer',
    report: 'Can you tell me how to change pandas.read_csv for my upcoming upgrade?',
    target: '1.8.0', prior: '',
  },
] as const

export type Example = (typeof examples)[number]
export const REPORT_LIMIT = 4000
export function reportLength(report: string) { return Array.from(report).length }

export function validateReport(report: string): string {
  if (!report.trim()) return 'Enter a nonempty developer report.'
  if (reportLength(report) > REPORT_LIMIT) return 'The report exceeds 4,000 characters. Shorten it before investigating.'
  if (/[\uD800-\uDFFF]/u.test(report)) return 'The report contains an invalid Unicode character.'
  return ''
}
