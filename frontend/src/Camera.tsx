import type { Live } from './recognition'

const points = (items: [number, number][]) => items.map(([x, y]) => `${x * 640},${y * 480}`).join(' ')

export function Camera({ src, live, connected }: { src: string | null; live: Live | null; connected: boolean }) {
  const face = Boolean(live?.face)
  return (
    <figure className={`camera ${live?.ptt ? 'is-listening' : ''}`}>
      {src ? <img className="camera-feed" src={src} alt="Live camera" /> : <div className="camera-off">Camera preview off</div>}
      {src && live?.tracking && (
        <svg className="tracking" viewBox="0 0 640 480" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
          <polygon points={points(live.tracking.head)} />
          <polygon className="lips" points={points(live.tracking.lips)} />
        </svg>
      )}
      <figcaption className="camera-hud">
        <span className={`chip ${face ? '' : 'chip-warn'}`}>
          <i className={`dot ${face ? 'dot-on' : connected ? 'dot-warn' : ''}`} />
          {connected ? (face ? 'Face tracked' : 'Face the camera') : 'Connecting'}
        </span>
        {live?.weights && (
          <span className="mix" title="How much the system trusts each sense right now">
            <span>Voice</span>
            <span className="mix-bar"><span style={{ width: `${live.weights.audio * 100}%` }} /></span>
            <span>Lips</span>
          </span>
        )}
      </figcaption>
    </figure>
  )
}
