import { useEffect, useState } from 'react'

const LOWER = 'abcdefghijklmnopqrstuvwxyz'
const UPPER = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
const START_MS = 90
const STEP_MS = 14 // each character settles this much after the previous one (left to right)
const FLIP_MS = 55 // how often an unsettled character changes

export type FlapWord = { text: string; className?: string }

function randomLike(ch: string) {
  if (LOWER.includes(ch)) return LOWER[Math.floor(Math.random() * 26)]
  if (UPPER.includes(ch)) return UPPER[Math.floor(Math.random() * 26)]
  return ch
}

/** Split-flap entrance: characters shuffle briefly, then settle in reading order, like a departure board. */
export function SplitFlap({ words, runKey }: { words: FlapWord[]; runKey: string | number }) {
  const total = words.reduce((n, w) => n + w.text.length + 1, 0)
  const reduced = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const [elapsed, setElapsed] = useState(reduced ? Infinity : 0)

  useEffect(() => {
    if (reduced) return
    const start = performance.now()
    const end = START_MS + total * STEP_MS + 40
    let frame = 0
    let last = -FLIP_MS
    setElapsed(0)
    const tick = (now: number) => {
      const t = now - start
      if (t - last >= FLIP_MS || t >= end) { setElapsed(t); last = t }
      if (t < end) frame = requestAnimationFrame(tick)
      else setElapsed(Infinity)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [runKey, total, reduced])

  let index = 0
  return (
    <>
      {words.map((word, wi) => {
        const chars = [...word.text].map((ch) => {
          const settled = elapsed >= START_MS + index * STEP_MS
          index++
          return (
            <span className={`ch ${settled ? '' : 'ch-flip'}`} key={index}>
              <span className="ch-final">{ch}</span>
              {!settled && <span className="ch-rand" aria-hidden="true">{randomLike(ch)}</span>}
            </span>
          )
        })
        index++ // the space
        return <span key={wi} className={`w ${word.className ?? ''}`}>{chars}{' '}</span>
      })}
    </>
  )
}
