import type { Investigation, Source } from '../api/types'

export function trustedDocumentation(source: Source): URL | null {
  try {
    const url = new URL(source.url)
    const snapshot = source.version.split('.').slice(0, 2).join('.')
    if (url.protocol !== 'https:' || url.hostname !== 'scikit-learn.org' || url.port ||
        url.username || url.password || url.search || !url.pathname.startsWith(`/${snapshot}/`)) return null
    return url
  } catch { return null }
}

export function Claims({ result }: { result: Investigation }) {
  return <section aria-labelledby="claims-heading">
    <h3 id="claims-heading">Why</h3>
    <ul className="claim-list">
      {result.claims.map((claim, index) => <li key={index}>{claim.text}{' '}
        {claim.evidence_ids.map((id) => {
          const n = result.sources.findIndex((source) => source.id === id) + 1
          return <a key={id} href={`#source-${n}`} aria-label={`Supporting source ${n}`}>[{n}]</a>
        })}
      </li>)}
    </ul>
  </section>
}

export function Evidence({ sources, target }: { sources: Source[]; target: string }) {
  return <section aria-labelledby="evidence-heading">
    <h3 id="evidence-heading">Documentation of {target}</h3>
    <p className="fine">{sources.length} {sources.length === 1 ? 'passage' : 'passages'}.
      A link opens scikit-learn.org in a new tab.</p>
    <ol className="source-list">
      {sources.map((source, index) => {
        const name = source.id.replace(`sklearn-${source.version}-`, '')
        const url = trustedDocumentation(source)
        return <li id={`source-${index + 1}`} key={source.id}>
          {url ? <a href={url.href} target="_blank" rel="noopener noreferrer">{name}</a>
            : <><span>{name}</span> <span className="fine">Documentation link unavailable</span></>}
        </li>
      })}
    </ol>
  </section>
}
