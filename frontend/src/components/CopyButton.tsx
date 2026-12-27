import { useState } from 'react'

export function CopyButton({ text, label = 'Copy change' }: { text: string; label?: string }) {
  const [status, setStatus] = useState<'idle' | 'copied' | 'failed'>('idle')
  async function copy() {
    try {
      await navigator.clipboard.writeText(text)
      setStatus('copied')
    } catch {
      setStatus('failed')
    }
  }
  return (
    <div className="copy-control">
      <button type="button" className="text-button" onClick={() => void copy()}>{status === 'copied' ? 'Copied' : label}</button>
      <span className={status === 'failed' ? 'copy-error' : 'sr-only'} role="status">
        {status === 'copied' ? 'Copied to clipboard.' : status === 'failed' ? 'Clipboard unavailable. Select the text to copy it manually.' : ''}
      </span>
    </div>
  )
}
