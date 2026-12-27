import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, vi } from 'vitest'

// Most tests are about the debugger, which has its own address. Tests of other views set theirs.
beforeEach(() => { window.history.replaceState(null, '', '/#debugger') })

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.useRealTimers()
})
