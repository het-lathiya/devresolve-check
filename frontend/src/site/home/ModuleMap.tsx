import { useState } from 'react'
import { address } from '../../views'
import type { ChangeCounts } from '../data'

const kinds = [['different', 'different or fails'], ['same', 'no difference found'], ['documented', 'documentation only']] as const

/** One square for each change, grouped by the module of scikit-learn. */
export function ModuleMap({ modules }: { modules: ChangeCounts['modules'] }) {
  const [picked, setPicked] = useState(0)
  const chosen = modules[picked]
  return <section className="map-band" aria-labelledby="home-map"><div className="wrap section">
    <h2 className="h2" id="home-map">Every change we know, and how we know it</h2>
    <p className="lead">One square is one change. A filled square was tested by running both versions. An empty one comes from the documentation only.</p>
    <div className="map">
      <div className="module-map">{modules.map((module, index) => {
        const total = module.different + module.same + module.documented
        // About two and a half times as wide as high. A square and its gap take 20 pixels.
        const width = Math.ceil(Math.sqrt(2.6 * total)) * 20 - 4
        return <button type="button" key={module.name} aria-pressed={index === picked} onClick={() => setPicked(index)}>
          <span>{module.name} <small>{total}</small></span>
          <span className="squares" aria-hidden="true" style={{ maxWidth: width }}>{kinds.flatMap(([kind]) =>
            Array.from({ length: module[kind] }, (_, place) => <i key={`${kind}${place}`} className={`square square-${kind}`} />))}</span>
        </button>
      })}</div>
      <div className="module-detail" aria-live="polite">
        <h3>{chosen.name}</h3>
        <ul>{kinds.map(([kind, label]) => <li key={kind}>
          <i className={`square square-${kind}`} aria-hidden="true" /><strong>{chosen[kind]}</strong> {label}</li>)}</ul>
        <a href={address('changes')}>Open the list</a>
      </div>
    </div>
  </div></section>
}
