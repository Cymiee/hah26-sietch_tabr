import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'
import type { CSSProperties } from 'react'
import { Mic, RotateCcw, Square, Volume2 } from 'lucide-react'
import { Bars } from './Bars'
import { Camera } from './Camera'
import { backendUrl, useRecognition } from './recognition'
import type { Health, Live, Sentence } from './recognition'
import { SpeechOutput } from './speech'
import { textLimit, toneLabel, tones, toneVector, voices } from './voice'
import type { Emotion, ToneId, VoiceId } from './voice'

type ToneMode = 'auto' | ToneId
type Calibration = { index: number; total: number; text: string } | { done: true; weights: { audio: number; lips: number } } | null

export function App() {
  const [player] = useState(() => new SpeechOutput())
  const playback = useSyncExternalStore(player.subscribe, player.getSnapshot)
  const [voiceId, setVoice] = useState<VoiceId>('alba')
  const [toneMode, setToneMode] = useState<ToneMode>('auto')
  const [text, setText] = useState('')
  const [sentence, setSentence] = useState<Sentence | null>(null)
  const [partial, setPartial] = useState('')
  const [live, setLive] = useState<Live | null>(null)
  const [customer, setCustomer] = useState('')
  const [notice, setNotice] = useState('')
  const [calibration, setCalibration] = useState<Calibration>(null)
  const [camera, setCamera] = useState(true)
  const [ptt, setPtt] = useState(false)
  const [stutterFilter, setStutterFilter] = useState(false)
  const [sensitivity, setSensitivity] = useState(4)
  const [health, setHealth] = useState<Health | null>(null)
  const outputEpoch = useRef(0)
  const down = useRef(false)
  const seen = useRef(new Set<number>())
  const sendRef = useRef<(message: object) => boolean>(() => false)
  const noticeTimer = useRef<number | undefined>(undefined)
  const choice = useRef({ voiceId, toneMode })
  choice.current = { voiceId, toneMode }
  const speaking = playback.phase === 'speaking'
  const busy = playback.phase !== 'idle'

  const flash = useCallback((message: string) => {
    setNotice(message)
    window.clearTimeout(noticeTimer.current)
    noticeTimer.current = window.setTimeout(() => setNotice(''), 3500)
  }, [])

  const say = useCallback((message: string, id?: number, faceEmotion?: Emotion) => {
    const attempt = outputEpoch.current
    const { voiceId: voice, toneMode: mode } = choice.current
    const emotion: Emotion = mode === 'auto' ? (faceEmotion ?? { tone: 'neutral', intensity: 0 }) : { tone: mode, intensity: 1 }
    void player.enable().then(() => {
      if (attempt !== outputEpoch.current) return
      player.enqueue({
        text: message, voiceId: voice, emotionVector: toneVector(emotion.tone, emotion.intensity),
        onStarted: id === undefined ? undefined : () => sendRef.current({ type: 'audio_started', id, t: Date.now() }),
      })
    }).catch(() => flash('Click anywhere to enable sound'))
  }, [player, flash])

  const { connected, send } = useRecognition((event) => {
    if (event.type === 'live') {
      setLive(event)
      if (event.profile) { setStutterFilter(event.profile.stutter_filter); setSensitivity(event.profile.tic_sensitivity) }
    } else if (event.type === 'partial') setPartial(event.text)
    else if (event.type === 'customer') setCustomer(event.text)
    else if (event.type === 'tic') flash(`${event.source === 'head' ? 'Head' : 'Facial'} tic noticed — filtered`)
    else if (event.type === 'calib_prompt') setCalibration({ index: event.index, total: event.total, text: event.text })
    else if (event.type === 'calib_done') { setCalibration({ done: true, weights: event.weights }); window.setTimeout(() => setCalibration(null), 4000) }
    else if (event.type === 'sentence' && !seen.current.has(event.id)) {
      seen.current.add(event.id)
      setPartial('')
      if (!event.text.trim()) { flash('Nothing heard — try again'); return }
      setSentence(event)
      setText('')
      if (event.auto_speak && event.text.length <= textLimit) say(event.text, event.id, event.emotion)
    }
  })
  sendRef.current = send

  useEffect(() => {
    if (!connected) { down.current = false; setPtt(false); setLive(null); return }
    const abort = new AbortController()
    const check = () => fetch(`${backendUrl}/health`, { signal: abort.signal }).then((r) => r.json()).then(setHealth).catch(() => undefined)
    void check()
    const interval = window.setInterval(check, 10000)
    return () => { abort.abort(); window.clearInterval(interval); if (down.current) send({ type: 'ptt_up' }); down.current = false }
  }, [connected, send])
  useEffect(() => () => { outputEpoch.current++; window.clearTimeout(noticeTimer.current); player.close() }, [player])

  function begin() {
    if (down.current || !connected) return
    setPartial('')
    void player.enable().catch(() => undefined)
    void fetch('/api/tts/warm', { method: 'POST' }).catch(() => undefined)
    if (send({ type: 'ptt_down' })) { down.current = true; setPtt(true) }
  }
  function end() {
    if (!down.current) return
    down.current = false
    setPtt(false)
    send({ type: 'ptt_up' })
  }
  const endRef = useRef(end)
  endRef.current = end
  useEffect(() => {
    const release = () => endRef.current()
    window.addEventListener('blur', release)
    window.addEventListener('pointerup', release)
    window.addEventListener('pointercancel', release)
    return () => { window.removeEventListener('blur', release); window.removeEventListener('pointerup', release); window.removeEventListener('pointercancel', release) }
  }, [])

  const held = Boolean(sentence && !sentence.auto_speak)
  function confirm() {
    if (!sentence || busy) return
    send({ type: 'confirm', id: sentence.id })
    say(sentence.text, sentence.id, sentence.emotion)
    setSentence({ ...sentence, auto_speak: true })
  }
  function retry() {
    if (!sentence) return
    send({ type: 'retry', id: sentence.id })
    setSentence(null)
  }
  function speakTyped() {
    const message = text.trim()
    if (!message || message.length > textLimit || busy) return
    say(message, undefined, live?.emotion)
    setText('')
  }
  function stop() { outputEpoch.current++; player.stop() }

  useEffect(() => {
    function keydown(event: KeyboardEvent) {
      const typing = event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement
      if (typing) return
      if (event.code === 'Space' && !event.repeat && !(event.target instanceof HTMLButtonElement)) { event.preventDefault(); begin() }
      else if (event.key === 'Enter' && held) { event.preventDefault(); confirm() }
      else if ((event.key === 'r' || event.key === 'R') && held) retry()
      else if (event.key === 'Escape' && busy) stop()
    }
    function keyup(event: KeyboardEvent) { if (event.code === 'Space' && down.current) { event.preventDefault(); end() } }
    window.addEventListener('keydown', keydown)
    window.addEventListener('keyup', keyup)
    return () => { window.removeEventListener('keydown', keydown); window.removeEventListener('keyup', keyup) }
  })

  const faceTone = live?.emotion?.tone ?? 'neutral'
  const activeTone: ToneId = toneMode === 'auto' ? faceTone : toneMode
  const mode = ptt ? 'listening' : speaking ? 'speaking' : 'idle'
  const status = [
    { label: 'Camera', ok: Boolean(health?.camera?.ok) },
    { label: 'Lips', ok: Boolean(health?.vsr?.ready) },
    { label: 'Voice', ok: Boolean(health?.asr_employee?.connected) },
    { label: 'Fusion', ok: Boolean(health?.llm?.configured) },
  ]

  return (
    <div className="app">
      <header className="topbar">
        <img className="logo" src="/equivox.jpg" alt="Equivox" />
        <nav className="status" aria-label="System status">
          {!connected && <span className="status-item"><i className="dot dot-warn" />Backend offline</span>}
          {connected && status.map((s) => <span key={s.label} className="status-item"><i className={`dot ${s.ok ? 'dot-on' : 'dot-warn'}`} />{s.label}</span>)}
        </nav>
      </header>

      <main className="workspace">
        <section className="stage" aria-label="Conversation">
          <Camera src={camera && connected ? `${backendUrl}/video` : null} live={live} connected={connected} />

          <div className="conversation">
            <div className={`customer ${customer ? 'is-shown' : ''}`}>
              <span className="label">Customer</span>
              <p>{customer || 'Waiting for a question…'}</p>
            </div>

            {calibration ? (
              <div className="calibration" key={'done' in calibration ? 'done' : calibration.index}>
                {'done' in calibration ? (
                  <>
                    <span className="label">Calibrated</span>
                    <p className="said">Voice {Math.round(calibration.weights.audio * 100)}% · Lips {Math.round(calibration.weights.lips * 100)}%</p>
                  </>
                ) : (
                  <>
                    <span className="label">Calibration {calibration.index} of {calibration.total} · hold Space and read aloud</span>
                    <p className="said">{calibration.text}</p>
                    <div className="progress"><span style={{ width: `${(calibration.index / calibration.total) * 100}%` }} /></div>
                  </>
                )}
              </div>
            ) : ptt || partial ? (
              <div className="utterance is-live">
                <span className="label">Listening</span>
                <p className="said said-live">{partial || '…'}</p>
              </div>
            ) : sentence ? (
              <div className="utterance" key={sentence.id}>
                <span className="label">
                  You said
                  {sentence.mode === 'silent' && <em> · read from lips</em>}
                  {sentence.mode === 'noisy' && <em> · noisy room</em>}
                </span>
                <p className="said">
                  {sentence.text.split(' ').map((word, i) => (
                    <span key={i} style={{ '--i': i } as CSSProperties}
                      className={`w w-${sentence.provenance?.[i] ?? 'both'} ${sentence.unsure.includes(i) ? 'w-unsure' : ''}`}>{word} </span>
                  ))}
                  {sentence.deleted.length > 0 && <del title="Removed as tic words">{sentence.deleted.join(' ')}</del>}
                </p>
                <div className="meta">
                  {held ? (
                    <div className="review">
                      <span>Check before speaking</span>
                      <button className="btn btn-primary" onClick={confirm}><Volume2 size={15} /> Speak <kbd>↵</kbd></button>
                      <button className="btn" onClick={retry}><RotateCcw size={14} /> Retry <kbd>R</kbd></button>
                    </div>
                  ) : (
                    <span className="meta-line">
                      {speaking ? 'Speaking' : playback.phase === 'synthesizing' ? 'Preparing voice…' : 'Spoken'}
                      {' · '}{toneLabel(sentence.emotion?.tone ?? 'neutral')}
                      {sentence.timings?.total_backend !== undefined && <> · {(sentence.timings.total_backend / 1000).toFixed(1)} s</>}
                      {playback.fallback && <> · browser voice</>}
                    </span>
                  )}
                </div>
              </div>
            ) : (
              <div className="utterance empty">
                <span className="label">Ready</span>
                <p className="said said-hint">Hold <kbd>Space</kbd> and speak — or just mouth the words.</p>
              </div>
            )}
          </div>

          <div className="dock">
            <button className={`talk ${ptt ? 'is-on' : ''}`} disabled={!connected}
              style={{ '--lvl': Math.min(1, (live?.level ?? 0) * 14) } as CSSProperties}
              onPointerDown={(e) => { e.preventDefault(); e.currentTarget.setPointerCapture(e.pointerId); begin() }}
              onPointerUp={end} onPointerCancel={end}
              onKeyDown={(e) => { if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) { e.preventDefault(); begin() } }}
              onKeyUp={(e) => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); end() } }}>
              <span className="talk-ring" />
              <Mic size={18} />
              <Bars mode={mode} level={live?.level ?? 0} analyser={player.readAnalyser} />
              <span className="talk-label">{ptt ? 'Release to send' : speaking ? 'Speaking…' : 'Hold to speak'}</span>
              {busy && <span className="talk-stop" role="button" aria-label="Stop speaking" onPointerDown={(e) => { e.stopPropagation(); stop() }}><Square size={12} /></span>}
            </button>
            <input className="type" aria-label="Type a sentence to speak" placeholder="or type a sentence…" value={text}
              maxLength={textLimit} onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => { if (e.key === 'Enter' && !e.nativeEvent.isComposing) speakTyped() }} />
          </div>
        </section>

        <aside className="panel" aria-label="Voice settings">
          <section>
            <h2>Voice</h2>
            <div className="segmented" role="radiogroup">
              {voices.map((v) => (
                <button key={v.id} role="radio" aria-checked={voiceId === v.id} className={voiceId === v.id ? 'on' : ''}
                  onClick={() => setVoice(v.id)}>{v.name}</button>
              ))}
            </div>
          </section>

          <section>
            <h2>Tone</h2>
            <button className={`auto ${toneMode === 'auto' ? 'on' : ''}`} onClick={() => setToneMode('auto')}>
              <span className="auto-title">Auto <span className="muted">· from your face</span></span>
              <span className="auto-now"><i className={`dot ${toneMode === 'auto' && faceTone !== 'neutral' ? 'dot-on pulse' : ''}`} />{toneLabel(faceTone)}</span>
            </button>
            <div className="chips">
              {tones.map((t) => (
                <button key={t.id} className={`chip-btn ${toneMode === t.id ? 'on' : ''} ${toneMode === 'auto' && activeTone === t.id ? 'hint' : ''}`}
                  onClick={() => setToneMode(toneMode === t.id ? 'auto' : t.id)}>{t.label}</button>
              ))}
            </div>
          </section>

          <section>
            <h2>Filters</h2>
            <label className="row">
              <span>Remove stutters</span>
              <input type="checkbox" className="switch" checked={stutterFilter}
                onChange={(e) => { setStutterFilter(e.target.checked); send({ type: 'profile', data: { stutter_filter: e.target.checked } }) }} />
            </label>
            <label className="row">
              <span>Tic sensitivity</span>
              <span className="range">
                <input type="range" min={2} max={10} step={0.5} value={sensitivity} style={{ '--p': `${((sensitivity - 2) / 8) * 100}%` } as CSSProperties}
                  onChange={(e) => { const v = Number(e.target.value); setSensitivity(v); send({ type: 'profile', data: { tic_sensitivity: v } }) }} />
                <output>{sensitivity}</output>
              </span>
            </label>
            <label className="row">
              <span>Camera preview</span>
              <input type="checkbox" className="switch" checked={camera} onChange={(e) => setCamera(e.target.checked)} />
            </label>
          </section>

          <section className="panel-foot">
            <button className="btn btn-block" disabled={!connected || calibration !== null} onClick={() => send({ type: 'calib_start' })}>
              Calibrate to my voice &amp; face
            </button>
            <p className="muted small">Hold <kbd>Space</kbd> to talk · <kbd>↵</kbd> confirm · <kbd>R</kbd> retry · <kbd>Esc</kbd> stop</p>
          </section>
        </aside>
      </main>

      <div className={`toast ${notice ? 'is-shown' : ''}`} role="status">{notice}</div>
    </div>
  )
}
