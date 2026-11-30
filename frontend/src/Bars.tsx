import { useEffect, useRef } from 'react'

const COUNT = 28

/** A row of thin bars: flat while idle, follows the mic level while listening, the voice while speaking. */
export function Bars({ mode, level, analyser }: {
  mode: 'idle' | 'listening' | 'speaking'
  level: number
  analyser: () => AnalyserNode | undefined
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const state = useRef({ mode, level })
  state.current = { mode, level }

  useEffect(() => {
    const el = canvas.current
    const ctx = el?.getContext('2d')
    if (!el || !ctx) return
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const heights = new Float32Array(COUNT)
    const data = new Uint8Array(256)
    let frame = 0
    let start = performance.now()

    function draw(now: number) {
      const { mode: m, level: lv } = state.current
      const dpr = window.devicePixelRatio || 1
      const w = el!.clientWidth, h = el!.clientHeight
      if (el!.width !== w * dpr) { el!.width = w * dpr; el!.height = h * dpr }
      ctx!.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx!.clearRect(0, 0, w, h)
      const node = m === 'speaking' ? analyser() : undefined
      if (node) node.getByteFrequencyData(data)
      const t = (now - start) / 1000
      for (let i = 0; i < COUNT; i++) {
        const centre = 1 - Math.abs(i - (COUNT - 1) / 2) / (COUNT / 2)
        let target = 0.06
        if (m === 'listening') {
          const amp = Math.min(1, lv * 14)
          target = 0.08 + amp * centre * (0.55 + 0.45 * Math.sin(t * 9 + i * 0.7))
        } else if (m === 'speaking') {
          target = node ? 0.08 + (data[2 + i * 3] / 255) * 0.9 : 0.1 + 0.35 * centre * (0.5 + 0.5 * Math.sin(t * 7 + i))
        }
        heights[i] += (target - heights[i]) * (reduced ? 1 : 0.22)
        const bh = Math.max(2, heights[i] * h)
        const x = (i + 0.5) * (w / COUNT)
        ctx!.fillStyle = m === 'idle' ? 'rgba(233,230,221,0.18)' : 'rgba(233,230,221,0.75)'
        ctx!.beginPath()
        ctx!.roundRect(x - 1, (h - bh) / 2, 2, bh, 1)
        ctx!.fill()
      }
      frame = requestAnimationFrame(draw)
    }
    frame = requestAnimationFrame(draw)
    return () => { cancelAnimationFrame(frame); start = 0 }
  }, [analyser])

  return <canvas ref={canvas} className="bars" aria-hidden="true" />
}
