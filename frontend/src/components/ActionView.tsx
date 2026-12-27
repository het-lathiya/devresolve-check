import type { Action } from '../api/types'
import { CopyButton } from './CopyButton'

export function formatValue(value: string | boolean | number) {
  if (typeof value === 'boolean') return value ? 'True' : 'False'
  return typeof value === 'string' ? JSON.stringify(value) : String(value)
}

/** The metric functions are always called with data, which the answer does not repeat. */
const call = (symbol: string, args: string[]) =>
  `${symbol}(${(symbol.endsWith('_error') ? ['…', ...args] : args).join(', ')})`

function describe(action: Action): { before?: string; after: string; copy: string; keep?: string } {
  if (action.kind === 'rename_arg') {
    const value = formatValue(action.value)
    const keep = action.linkage == null ? undefined : `linkage=${formatValue(action.linkage)}`
    const old = [`${action.old}=${value}`, ...(keep ? [keep] : [])]
    const now = [`${action.new}=${value}`, ...(keep ? [keep] : [])]
    return { before: call(action.symbol, old), after: call(action.symbol, now), copy: now.join(', '), keep }
  }
  if (action.kind === 'replace_function') {
    // root_mean_squared_error is what squared=False computed. No other value of the keyword leads to this answer.
    const old = action.drop.map((keyword) => `${keyword}=False`)
    return { before: call(action.symbol, old), after: call(action.new, []), copy: action.new }
  }
  const args = Object.entries(action.arguments).map(([name, value]) => `${name}=${formatValue(value)}`)
  return { after: call(action.symbol, args), copy: args.join(', ') || action.symbol }
}

/** The call before and after. The words stand beside the colours. */
export function ActionView({ action }: { action: Action }) {
  const { before, after, copy, keep } = describe(action)
  const drop = action.kind === 'rename_arg' ? [] : action.drop
  return <section aria-label={before ? 'Recommended change' : 'Supported call'}>
    <div className="answer-lines">
      {before && <div className="answer-old">
        <span>Before</span> <code><span aria-hidden="true">− </span>{before}</code></div>}
      <div className="answer-new"><span>{before ? 'After' : 'Supported'}</span>
        {' '}<code>{before && <span aria-hidden="true">+ </span>}{after}</code></div>
    </div>
    <div className="answer-notes">
      {keep && <p>Keep <code>{keep}</code></p>}
      {drop.map((keyword) => <p key={keyword}>Remove keyword <code>{keyword}</code></p>)}
      <CopyButton key={copy} text={copy} label={action.kind === 'replace_function' ? 'Copy function' : 'Copy change'} />
    </div>
  </section>
}
