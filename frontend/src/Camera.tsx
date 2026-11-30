import { useState } from 'react'
import type { Live } from './recognition'

const points = (items: [number, number][]) => items.map(([x, y]) => `${x * 640},${y * 480}`).join(' ')

/** The employee's side of the glass: a tall portrait frame, the lip reader's view, and the trust line. */
export function Camera({ src, mouthSrc, live, connected }: {
  src: string | null; mouthSrc: string | null; live: Live | null; connected: boolean
}) {
  const [mouthOk, setMouthOk] = useState(true)
  const face = Boolean(live?.face)
  const lips = live?.weights?.lips ?? 0.4
  return (
    <figure className={`camera ${live?.ptt ? 'is-listening' : ''}`}>
      {src ? <img className="camera-feed" src={src} alt="Live camera" /> : <div className="camera-off">camera off</div>}
      {src && live?.tracking && (
        <svg className="tracking" viewBox="0 0 640 480" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
          <polygon points={points(live.tracking.head)} />
          <polygon className="lips" points={points(live.tracking.lips)} />
        </svg>
      )}
      <figcaption className="camera-top">
        <span><i className={`dot ${face ? 'dot-on' : 'dot-warn'}`} />{connected ? (face ? 'face' : 'look at the camera') : 'connecting'}</span>
      </figcaption>
      {src && mouthSrc && mouthOk && (
        <div className={`lipview ${face ? '' : 'is-dim'}`} title="What the lip reader sees">
          <img src={mouthSrc} alt="Lip reader's view" onError={() => setMouthOk(false)} />
          <span>lip view</span>
        </div>
      )}
      <div className="trust" title="How much each sense is trusted right now">
        <span className="trust-label">voice</span>
        <span className="trust-line"><span style={{ width: `${(1 - lips) * 100}%` }} /></span>
        <span className="trust-label">lips</span>
      </div>
    </figure>
  )
}
