import { useState } from 'react'
import type { StartCheck } from '../data'
import { AnswerLabel, answers } from '../Page'

/**
 * Not a result, and never visible: the words of the file, so that the empty window breaks its lines in the same places
 * and has its final height before the file arrives. When the example in the file changes, change it here too.
 */
const EMPTY: Pick<StartCheck, 'file' | 'after' | 'calls'> = {
  file: 'train.py',
  after: `from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OneHotEncoder

model = KMeans(n_clusters=15)
encoder = OneHotEncoder(sparse_output=False)
error = mean_squared_error(actual, predicted)`,
  calls: ([[5, 'changed'], [6, 'preserved'], [7, 'changed']] as const).map(([line, status]) => ({
    line, old_line: line, status, old_code: 'KMeans(n_clusters=15)', detail: '-', entry_ids: [], run_ids: ['-'],
    reason: 'You did not edit this line, but its default changed. Set n_init=10 to keep the old number of tries.',
  })),
}

/** Code may break after the bracket of a call. */
function Code({ text }: { text: string }) {
  const start = text.indexOf('(') + 1
  return <>{text.slice(0, start)}<wbr />{text.slice(start)}</>
}

/** The first thing to see: one edited file and the answer for each call in it. */
export function CheckWindow({ check, failed }: { check: StartCheck | null; failed: boolean }) {
  const { file, after, calls } = check ?? EMPTY
  const [picked, setPicked] = useState(0)
  const call = calls[picked] ?? calls[0]
  const count = (status: keyof typeof answers) => calls.filter((item) => item.status === status).length
  const shown = (['changed', 'preserved', 'documented', 'undecided'] as const).filter((status) => status !== 'documented' || count(status))

  const content = <>
    <div className="window-title"><strong id="home-window">{file}, after the edit</strong><span>1.3.2 to 1.8.0</span></div>
    <div className="window-code">
      {after.trimEnd().split('\n').map((text, index) => {
        const place = calls.findIndex((item) => item.line === index + 1)
        const line = <><span className="window-number" aria-hidden="true">{index + 1}</span><span className="window-text"><Code text={text} /></span></>
        return place < 0 ? <div className="window-line" key={index}>{line}</div>
          : <button type="button" className="window-call" key={index} aria-pressed={calls[place] === call} onClick={() => setPicked(place)}>
            {line}<AnswerLabel status={calls[place].status} /></button>
      })}
    </div>
    <div className="window-answer" aria-live="polite">
      <p className="window-label"><AnswerLabel status={call.status} /></p>
      <p>{call.reason}</p>
      <p className="window-note">Before the edit: <code>{call.old_code}</code></p>
      {call.run_ids.length ? <details className="window-note">
        <summary>Saved runs behind it: {call.run_ids.length}</summary>
        <code>{call.run_ids.join(' ')}</code>
      </details> : <p className="window-note">No saved run stands behind it.</p>}
    </div>
    <p className="window-counts">{shown.map((status) => <span key={status}>
      <strong className={`tone-${answers[status].tone} tone-ink`}>{count(status)}</strong> {answers[status].label.toLowerCase()}</span>)}</p>
  </>
  if (check) return <div className="window dark home-dark" role="group" aria-labelledby="home-window">{content}</div>
  return <div className="window dark home-dark">
    <p className="window-wait">{failed ? 'The example did not arrive.' : 'Loading the example…'}</p>
    <div className="window-empty" aria-hidden="true" inert>{content}</div>
  </div>
}
