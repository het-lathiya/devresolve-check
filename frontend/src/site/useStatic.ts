import { useCallback, useEffect, useState } from 'react'
import { DataProblem, readJson } from './data'

export type Loaded<T> = { kind: 'loading' } | { kind: 'failed'; problem: DataProblem } | { kind: 'ready'; data: T }

// One download per file and page visit. A failed one is forgotten, so that a retry asks again.
const files = new Map<string, Promise<unknown>>()

function load(file: string): Promise<unknown> {
  const known = files.get(file)
  if (known) return known
  const fresh = readJson(file)
  files.set(file, fresh)
  fresh.catch(() => { files.delete(file) })
  return fresh
}

/** For tests: forget every downloaded file. */
export const forgetFiles = () => files.clear()

/** `check` must be a constant function. It throws a DataProblem when the content has another shape. */
export function useStatic<T>(file: string, check: (value: unknown) => T) {
  const [state, setState] = useState<Loaded<T>>({ kind: 'loading' })
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let current = true
    load(file).then((value) => check(value)).then(
      (data) => { if (current) setState({ kind: 'ready', data }) },
      (error: unknown) => {
        files.delete(file)
        if (current) setState({ kind: 'failed', problem: error instanceof DataProblem ? error : new DataProblem('damaged', file) })
      },
    )
    return () => { current = false }
  }, [file, check, attempt])

  const retry = useCallback(() => { setState({ kind: 'loading' }); setAttempt((value) => value + 1) }, [])
  return { state, retry }
}
