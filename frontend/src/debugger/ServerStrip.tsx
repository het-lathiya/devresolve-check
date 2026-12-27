import type { ServiceState } from '../useBackend'
import { ignoreHeldEnter } from '../site/Page'
import type { Tone } from '../site/Page'
import { Steady } from './Steady'

const states: Record<ServiceState['kind'] | 'offline', { text: string; tone: Tone }> = {
  checking: { text: 'Checking the server. You can already write your report.', tone: 'grey' },
  starting: {
    text: 'The server is waking up. This can take a few minutes. The page connects by itself.', tone: 'orange',
  },
  ready: { text: 'Server ready', tone: 'blue' },
  unavailable: { text: 'The server answers, but its documentation is not ready yet.', tone: 'amber' },
  unreachable: { text: 'The server is not responding. Your report is still here. Try again later.', tone: 'orange' },
  offline: { text: 'You appear to be offline. The page checks again when the connection returns.', tone: 'grey' },
  configuration: {
    text: 'No server address is set. Configure VITE_API_BASE_URL and restart the frontend.', tone: 'amber',
  },
}
const texts = Object.values(states).map((state) => state.text)

/** The only place that shows the state of the server. It is equally high in every state, so nothing below it moves. */
export function ServerStrip({ service, onRefresh }: { service: ServiceState; onRefresh: () => void }) {
  const state = service.offline ? 'offline' : service.kind
  const checking = service.kind === 'checking'
  return <div className="server-strip" data-state={state}>
    <div className={`strip-state tone-${states[state].tone}`}>
      {/* A new element for each text: the same one would count as moved when the next text has more lines. */}
      <Steady texts={texts}><span role="status"><span key={state}>{states[state].text}</span></span></Steady>
    </div>
    {/* Not `disabled`, which would take the keyboard focus away from it. */}
    <button type="button" className="text-button" aria-disabled={checking} onKeyDown={ignoreHeldEnter}
      onClick={() => { if (!checking) onRefresh() }}>Check again</button>
  </div>
}
