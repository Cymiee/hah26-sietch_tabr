import { Sculpture } from './Sculpture'
import type { Live } from './recognition'

export function Stage({ camera, filtered, tracking, analyser, active, inputLevel }: {
  camera: string | null
  filtered: boolean
  tracking: Live['tracking']
  analyser: () => AnalyserNode | null | undefined
  active: boolean
  inputLevel: number
}) {
  const points = (items: [number, number][]) => items.map(([x, y]) => `${x * 100},${y * 100}`).join(' ')
  return (
    <div className={`stage ${camera ? 'stage-camera' : ''}`}>
      {camera && <div className="camera-image">
        <img className="camera-frame" src={camera} alt="Live camera preview" />
        {filtered && <img className="camera-frame camera-filtered" src={camera} alt="" aria-hidden="true" />}
        {tracking && <svg className="tracking" viewBox="0 0 640 480" preserveAspectRatio="xMidYMid slice" aria-label="Head and lip tracking">
          <g transform="scale(6.4 4.8)"><polygon points={points(tracking.head)} /><polygon points={points(tracking.lips)} /></g>
        </svg>}
      </div>}
      <Sculpture analyser={analyser} active={active} inputLevel={inputLevel} />
    </div>
  )
}
