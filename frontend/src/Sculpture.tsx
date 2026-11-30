import { useEffect, useRef, useState } from 'react'
import type { createSculpture } from './sculptureScene'

type Scene = NonNullable<ReturnType<typeof createSculpture>>

export function Sculpture({ active, analyser, inputLevel }: {
  active: boolean
  analyser: () => AnalyserNode | null | undefined
  inputLevel: number
}) {
  const surface = useRef<HTMLDivElement>(null)
  const scene = useRef<Scene | undefined>(undefined)
  const readAudio = useRef(analyser)
  const level = useRef(inputLevel)
  const [ready, setReady] = useState(false)
  readAudio.current = analyser
  level.current = inputLevel

  useEffect(() => {
    const host = surface.current
    if (!host) return
    let closed = false
    import('./sculptureScene').then(({ createSculpture: makeScene }) => {
      if (closed) return
      const rendered = makeScene(host)
      if (!rendered) return
      scene.current = rendered
      setReady(true)
      rendered.canvas.addEventListener('webglcontextlost', (event) => {
        event.preventDefault()
        setReady(false)
      })
      rendered.canvas.addEventListener('webglcontextrestored', () => {
        rendered.reset()
        setReady(true)
      })
    }).catch(() => {
      if (!closed) setReady(false)
    })
    return () => {
      closed = true
      scene.current?.dispose()
      scene.current = undefined
    }
  }, [])

  useEffect(() => {
    const rendered = scene.current
    if (!ready || !rendered) return
    const preference = window.matchMedia('(prefers-reduced-motion: reduce)')
    let animation = 0
    let last = 0

    function showFrame(now: number) {
      if (now - last >= (active ? 13 : 52) && rendered) {
        rendered.render(now, active ? readAudio.current() ?? undefined : undefined, level.current)
        last = now
      }
      animation = requestAnimationFrame(showFrame)
    }

    function syncMotion() {
      cancelAnimationFrame(animation)
      if (preference.matches) rendered?.reset()
      else if (!document.hidden) animation = requestAnimationFrame(showFrame)
    }

    syncMotion()
    preference.addEventListener('change', syncMotion)
    document.addEventListener('visibilitychange', syncMotion)
    return () => {
      cancelAnimationFrame(animation)
      preference.removeEventListener('change', syncMotion)
      document.removeEventListener('visibilitychange', syncMotion)
    }
  }, [active, ready])

  return (
    <div className={`sculpture ${ready ? 'sculpture-ready' : ''}`} role="img"
      aria-label="Sculptural metal waveform that reacts to input and output audio">
      <img className="monitor-art" src="/monitor.webp" alt="" fetchPriority="high" />
      <div className="sculpture-render" ref={surface} />
    </div>
  )
}
