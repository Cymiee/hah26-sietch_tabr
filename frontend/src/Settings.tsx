import { useEffect, useRef } from 'react'
import { tones, voices } from './voice'
import type { ToneId, VoiceId } from './voice'

export type ToneMode = 'auto' | ToneId

type Props = {
  open: boolean
  inline?: boolean
  onClose: () => void
  voiceId: VoiceId
  setVoice: (v: VoiceId) => void
  toneMode: ToneMode
  setToneMode: (t: ToneMode) => void
  faceTone: ToneId
  stutter: boolean
  setStutter: (v: boolean) => void
  sensitivity: number
  setSensitivity: (v: number) => void
  camera: boolean
  setCamera: (v: boolean) => void
  onCalibrate: () => void
  canCalibrate: boolean
  talkMode: 'hold' | 'tap'
  setTalkMode: (m: 'hold' | 'tap') => void
}

const Option = ({ on, onClick, children }: { on: boolean; onClick: () => void; children: React.ReactNode }) => (
  <button type="button" className={`opt ${on ? 'on' : ''}`} aria-pressed={on} onClick={onClick}>{children}</button>
)

/** Settings as a quiet sheet: plain text options on hairlines, opened from the bottom bar. */
export function Settings(p: Props) {
  const sheet = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!p.open || p.inline) return
    const away = (e: PointerEvent) => { if (!sheet.current?.contains(e.target as Node) && !(e.target as Element).closest('.settings-toggle')) p.onClose() }
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') p.onClose() }
    window.addEventListener('pointerdown', away)
    window.addEventListener('keydown', esc)
    return () => { window.removeEventListener('pointerdown', away); window.removeEventListener('keydown', esc) }
  }, [p.open, p])

  return (
    <div ref={sheet} className={`sheet ${p.inline ? 'is-inline' : ''} ${p.open ? 'is-open' : ''}`} role={p.inline ? 'region' : 'dialog'}
      aria-label="Settings" aria-hidden={!p.open}>
      <div className="sheet-row">
        <span className="sheet-key">Talk</span>
        <span className="sheet-val">
          <Option on={p.talkMode === 'hold'} onClick={() => p.setTalkMode('hold')}>Hold</Option>
          <Option on={p.talkMode === 'tap'} onClick={() => p.setTalkMode('tap')}>Tap</Option>
        </span>
      </div>
      <div className="sheet-row">
        <span className="sheet-key">Voice</span>
        <span className="sheet-val">{voices.map((v) => <Option key={v.id} on={p.voiceId === v.id} onClick={() => p.setVoice(v.id)}>{v.name}</Option>)}</span>
      </div>
      <div className="sheet-row sheet-row-tall">
        <span className="sheet-key">Tone</span>
        <span className="sheet-val sheet-wrap">
          <Option on={p.toneMode === 'auto'} onClick={() => p.setToneMode('auto')}>From face</Option>
          {tones.map((t) => <Option key={t.id} on={p.toneMode === t.id} onClick={() => p.setToneMode(t.id)}>{t.label}</Option>)}
        </span>
      </div>
      <div className="sheet-row">
        <span className="sheet-key">Stutter filter</span>
        <span className="sheet-val"><Option on={p.stutter} onClick={() => p.setStutter(true)}>On</Option><Option on={!p.stutter} onClick={() => p.setStutter(false)}>Off</Option></span>
      </div>
      <div className="sheet-row">
        <span className="sheet-key">Tic sensitivity</span>
        <span className="sheet-val stepper">
          <button type="button" aria-label="Less sensitive" onClick={() => p.setSensitivity(Math.min(10, p.sensitivity + 0.5))}>−</button>
          <output>{(12 - p.sensitivity).toFixed(1).replace('.0', '')}</output>
          <button type="button" aria-label="More sensitive" onClick={() => p.setSensitivity(Math.max(2, p.sensitivity - 0.5))}>+</button>
        </span>
      </div>
      <div className="sheet-row">
        <span className="sheet-key">Camera</span>
        <span className="sheet-val"><Option on={p.camera} onClick={() => p.setCamera(true)}>Shown</Option><Option on={!p.camera} onClick={() => p.setCamera(false)}>Hidden</Option></span>
      </div>
      <button type="button" className="sheet-cta" disabled={!p.canCalibrate} onClick={() => { p.onCalibrate(); p.onClose() }}>
        Calibrate to my voice and face <span aria-hidden="true">→</span>
      </button>
    </div>
  )
}
