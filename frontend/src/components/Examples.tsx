import { examples } from '../examples'
import type { Example } from '../examples'

export function Examples({ activeId, onSelect }: { activeId: string | null; onSelect: (example: Example) => void }) {
  return <div role="group" aria-labelledby="examples-label">
    <p id="examples-label" className="field-label">Start from an example</p>
    <div className="example-buttons">{examples.map((example) =>
      <button key={example.id} type="button" title={example.detail} aria-pressed={activeId === example.id}
        onClick={() => onSelect(example)}>{example.title}</button>)}</div>
  </div>
}
