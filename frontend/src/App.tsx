import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { Mic, Square } from 'lucide-react'
import { Bars } from './Bars'
import { Camera } from './Camera'
import { backendUrl, useRecognition } from './recognition'
import type { Health, Live, Sentence } from './recognition'
import { Settings } from './Settings'
import type { ToneMode } from './Settings'
import { SpeechOutput } from './speech'
import { SplitFlap } from './SplitFlap'
import { textLimit, toneAdverb, tones, toneVector } from './voice'
import type { Emotion, ToneId, VoiceId } from './voice'

type TalkMode = 'hold' | 'tap'
// Tap mode: ends by itself after this much stillness (no voice and no mouth movement)...
const PAUSE_TO_SEND_MS = 1300
// ...or gives up if nothing was said at all, or a sentence runs past the backend's 8 s limit.
const NOTHING_SAID_MS = 7000
const MAX_TURN_MS = 8000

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
  const [stutter, setStutter] = useState(false)
  const [sensitivity, setSensitivity] = useState(4)
  const [health, setHealth] = useState<Health | null>(null)
  const [clock, setClock] = useState(() => new Date())
  useEffect(() => { const id = window.setInterval(() => setClock(new Date()), 1000); return () => window.clearInterval(id) }, [])
  // Between release and the result: what was heard so far, and when processing started (0 = not processing).
  const [pending, setPending] = useState<{ text: string; since: number } | null>(null)
  const [, setTick] = useState(0)
  const [talkMode, setTalkModeState] = useState<TalkMode>(() => (localStorage.getItem('equivox.talk') === 'tap' ? 'tap' : 'hold'))
  const setTalkMode = (m: TalkMode) => { setTalkModeState(m); localStorage.setItem('equivox.talk', m) }
  const turn = useRef({ start: 0, heard: false, lastActive: 0 })
  const talkModeRef = useRef(talkMode)
  talkModeRef.current = talkMode
  const [toneMenu, setToneMenu] = useState(false)
  const outputEpoch = useRef(0)
  const partialRef = useRef('')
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
    noticeTimer.current = window.setTimeout(() => setNotice(''), 3200)
  }, [])

  const toneFor = (faceEmotion?: Emotion): Emotion => {
    const mode = choice.current.toneMode
    return mode === 'auto' ? (faceEmotion ?? { tone: 'neutral', intensity: 0 }) : { tone: mode, intensity: 1 }
  }

  const say = useCallback((message: string, id?: number, faceEmotion?: Emotion) => {
    const attempt = outputEpoch.current
    const emotion = toneFor(faceEmotion)
    void player.enable().then(() => {
      if (attempt !== outputEpoch.current) return
      player.enqueue({
        text: message, voiceId: choice.current.voiceId, emotionVector: toneVector(emotion.tone, emotion.intensity),
        onStarted: id === undefined ? undefined : () => sendRef.current({ type: 'audio_started', id, t: Date.now() }),
      })
    }).catch(() => flash('Click anywhere to enable sound'))
  }, [player, flash])

  const { connected, send } = useRecognition((event) => {
    if (event.type === 'live') {
      setLive(event)
      if (down.current && talkModeRef.current === 'tap') autoStop(event.activity)
      if (event.profile) { setStutter(event.profile.stutter_filter); setSensitivity(event.profile.tic_sensitivity) }
    } else if (event.type === 'partial') { setPartial(event.text); partialRef.current = event.text }
    else if (event.type === 'customer') setCustomer(event.text)
    else if (event.type === 'tic') flash(`${event.source === 'head' ? 'Head' : 'Facial'} tic noticed, its words are filtered`)
    else if (event.type === 'calib_prompt') { setPending(null); setCalibration({ index: event.index, total: event.total, text: event.text }) }
    else if (event.type === 'calib_done') { setPending(null); setCalibration({ done: true, weights: event.weights }); window.setTimeout(() => setCalibration(null), 4500) }
    else if (event.type === 'sentence' && !seen.current.has(event.id)) {
      seen.current.add(event.id)
      setPending(null)
      setPartial('')
      if (!event.text.trim()) { flash('Nothing heard, try again'); return }
      setSentence(event)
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
    partialRef.current = ''
    setPending(null)
    setToneMenu(false)
    void player.enable().catch(() => undefined)
    void fetch('/api/tts/warm', { method: 'POST' }).catch(() => undefined)
    if (send({ type: 'ptt_down' })) {
      down.current = true
      setPtt(true)
      const now = performance.now()
      turn.current = { start: now, heard: false, lastActive: now }
    }
  }
  function autoStop(activity?: { voice: boolean; mouth: boolean }) {
    const now = performance.now()
    const t = turn.current
    if (activity && (activity.voice || activity.mouth)) { t.heard = true; t.lastActive = now }
    const paused = t.heard && now - t.lastActive > PAUSE_TO_SEND_MS
    const silent = !t.heard && now - t.start > NOTHING_SAID_MS
    if (paused || silent || now - t.start > MAX_TURN_MS) endRef.current()
  }
  function toggle() { if (down.current) end(); else begin() }
  function end() {
    if (!down.current) return
    down.current = false
    setPtt(false)
    setPending({ text: partialRef.current, since: performance.now() })
    send({ type: 'ptt_up' })
  }
  const endRef = useRef(end)
  endRef.current = end
  useEffect(() => {
    const release = () => { if (talkModeRef.current === 'hold') endRef.current() }
    window.addEventListener('blur', release)
    window.addEventListener('pointerup', release)
    window.addEventListener('pointercancel', release)
    return () => { window.removeEventListener('blur', release); window.removeEventListener('pointerup', release); window.removeEventListener('pointercancel', release) }
  }, [])

  useEffect(() => {
    if (!pending) return
    const tick = window.setInterval(() => setTick((n) => n + 1), 200)
    const giveUp = window.setTimeout(() => { setPending(null); flash('That took too long, try again') }, 15000)
    return () => { window.clearInterval(tick); window.clearTimeout(giveUp) }
  }, [pending, flash])
  const pendingFor = pending ? performance.now() - pending.since : 0
  const stage = pendingFor < 450 ? 'Hearing' : pendingFor < 1100 ? 'Reading your lips' : 'Choosing the words'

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
  function profile(data: object) { send({ type: 'profile', data }) }

  useEffect(() => {
    function keydown(event: KeyboardEvent) {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) return
      if (event.code === 'Space' && !event.repeat && !(event.target instanceof HTMLButtonElement)) { event.preventDefault(); if (talkMode === 'tap') toggle(); else begin() }
      else if (event.key === 'Enter' && held) { event.preventDefault(); confirm() }
      else if ((event.key === 'r' || event.key === 'R') && held) retry()
      else if (event.key === 'Escape' && busy) stop()
    }
    function keyup(event: KeyboardEvent) { if (talkMode === 'hold' && event.code === 'Space' && down.current) { event.preventDefault(); end() } }
    window.addEventListener('keydown', keydown)
    window.addEventListener('keyup', keyup)
    return () => { window.removeEventListener('keydown', keydown); window.removeEventListener('keyup', keyup) }
  })

  const faceTone: ToneId = live?.emotion?.tone ?? 'neutral'
  const sentenceTone: ToneId = toneMode === 'auto' ? (sentence?.emotion?.tone ?? faceTone) : toneMode
  const mode = ptt ? 'listening' : speaking ? 'speaking' : 'idle'
  const systems = [
    { label: 'camera', ok: Boolean(health?.camera?.ok) },
    { label: 'lips', ok: Boolean(health?.vsr?.ready) },
    { label: 'voice', ok: Boolean(health?.asr_employee?.connected) },
    { label: 'fusion', ok: Boolean(health?.llm?.configured) },
  ]
  const words = sentence?.text.split(' ').map((w, i) => ({
    text: w,
    className: [`w-${sentence.provenance?.[i] ?? 'both'}`, sentence.unsure.includes(i) ? 'w-unsure' : ''].join(' '),
  })) ?? []

  return (
    <div className="app">
      <header className={`topbar ${ptt ? 'is-listening' : pending ? 'is-working' : ''}`}>
        <div className="station">
          <img className="logo" src="/equivox-logo.png" alt="Equivox" />
          <span className="rule" aria-hidden="true" />
          <span className="post">
            <span className="post-name">Counter 03</span>
            <span className="post-sub">employee side</span>
          </span>
        </div>
        <div className="panel-right">
          <div className="systems" aria-label="System status">
            {connected
              ? systems.map((s) => <span key={s.label} className={s.ok ? '' : 'is-off'}><i className={`dot ${s.ok ? 'dot-on' : 'dot-warn'}`} />{s.label}</span>)
              : <span className="is-off"><i className="dot dot-warn" />backend offline</span>}
          </div>
          <span className="rule" aria-hidden="true" />
          <time className="clock" dateTime={clock.toISOString()}>
            {clock.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false })}
            <small>{String(clock.getSeconds()).padStart(2, '0')}</small>
          </time>
        </div>
        <span className="signal" aria-hidden="true" />
      </header>

      <main className="counter">
        <Camera src={camera && connected ? `${backendUrl}/video` : null} mouthSrc={connected ? `${backendUrl}/mouth` : null}
          live={live} connected={connected} />

        <div className="side">
          <Settings inline open onClose={() => undefined} voiceId={voiceId} setVoice={setVoice}
            toneMode={toneMode} setToneMode={setToneMode} faceTone={faceTone}
            stutter={stutter} setStutter={(v) => { setStutter(v); profile({ stutter_filter: v }) }}
            sensitivity={sensitivity} setSensitivity={(v) => { setSensitivity(v); profile({ tic_sensitivity: v }) }}
            camera={camera} setCamera={setCamera} canCalibrate={connected && calibration === null}
            talkMode={talkMode} setTalkMode={setTalkMode}
            onCalibrate={() => send({ type: 'calib_start' })} />
        <section className="glass" aria-label="Customer side">
          <div className="glass-sheen" aria-hidden="true" />
          <div className="asked">
            <span className="kicker">The customer asked</span>
            <p key={customer} className={customer ? 'is-new' : 'is-empty'}>{customer || 'nothing yet'}</p>
          </div>

          <div className="board" aria-live="polite">
            {calibration ? (
              'done' in calibration ? (
                <div className="slate" key="calib-done">
                  <span className="kicker">Calibrated</span>
                  <p className="caption">Your voice {Math.round(calibration.weights.audio * 100)}%, your lips {Math.round(calibration.weights.lips * 100)}%.</p>
                </div>
              ) : (
                <div className="slate" key={`calib-${calibration.index}`}>
                  <span className="kicker">Calibration {calibration.index} / {calibration.total} · {talkMode === 'tap' ? 'tap space' : 'hold space'}, read it aloud</span>
                  <p className="caption">{calibration.text}</p>
                  <div className="progress"><span style={{ width: `${(calibration.index / calibration.total) * 100}%` }} /></div>
                </div>
              )
            ) : pending ? (
              <div className="slate" key="pending" aria-busy="true">
                <span className="kicker">{stage}<span className="ellipsis" /></span>
                <p className="caption caption-pending">{pending.text || 'Understanding what you said'}</p>
                <div className="sweep" />
              </div>
            ) : ptt || partial ? (
              <div className="slate" key="listening">
                <span className="kicker">Listening</span>
                <p className="caption caption-live">{partial || <span className="caret" />}</p>
              </div>
            ) : sentence ? (
              <div className="slate" key={sentence.id}>
                <span className="kicker">
                  {sentence.mode === 'silent' ? 'Read from your lips' : sentence.mode === 'noisy' ? 'Heard through the noise' : 'You said'}
                </span>
                <p className="caption">
                  <SplitFlap words={words} runKey={sentence.id} />
                  {sentence.deleted.length > 0 && <del title="Removed as tic words">{sentence.deleted.join(' ')}</del>}
                </p>
                <div className="byline">
                  {held ? (
                    <span className="review">
                      Not sure about this one. <button type="button" onClick={confirm}>Speak it <kbd>↵</kbd></button>
                      <button type="button" onClick={retry}>Say again <kbd>R</kbd></button>
                    </span>
                  ) : (
                    <>
                      <span>{speaking ? 'speaking' : playback.phase === 'synthesizing' ? 'finding the voice' : 'said'}</span>
                      <span className="tone-anchor">
                        <button type="button" className="tone-word" onClick={() => setToneMenu(!toneMenu)} aria-expanded={toneMenu}>
                          {toneAdverb(sentenceTone)}
                        </button>
                        {toneMenu && (
                          <span className="tone-menu" role="menu">
                            <button role="menuitem" className={toneMode === 'auto' ? 'on' : ''} onClick={() => { setToneMode('auto'); setToneMenu(false) }}>from my face</button>
                            {tones.map((t) => (
                              <button key={t.id} role="menuitem" className={toneMode === t.id ? 'on' : ''}
                                onClick={() => { setToneMode(t.id); setToneMenu(false) }}>{t.adverb}</button>
                            ))}
                          </span>
                        )}
                      </span>
                      {sentence.timings?.total_backend !== undefined && <span className="faint">· {(sentence.timings.total_backend / 1000).toFixed(1)} s</span>}
                      {playback.fallback && <span className="faint">· browser voice</span>}
                    </>
                  )}
                </div>
              </div>
            ) : (
              <div className="slate" key="idle">
                <span className="kicker">Ready</span>
                <p className="caption caption-idle">{talkMode === 'tap' ? 'Tap space and speak, then simply pause.' : 'Hold space and speak, or simply mouth the words.'}</p>
              </div>
            )}
          </div>
        </section>
        </div>
      </main>

      <footer className="bar">
        <button className={`talk ${ptt ? 'is-on' : ''}`} disabled={!connected} aria-pressed={talkMode === 'tap' ? ptt : undefined}
          onPointerDown={(e) => {
            e.preventDefault()
            if (talkMode === 'tap') { toggle(); return }
            e.currentTarget.setPointerCapture(e.pointerId); begin()
          }}
          onPointerUp={() => { if (talkMode === 'hold') end() }} onPointerCancel={() => { if (talkMode === 'hold') end() }}
          onKeyDown={(e) => { if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) { e.preventDefault(); if (talkMode === 'tap') toggle(); else begin() } }}
          onKeyUp={(e) => { if (talkMode === 'hold' && (e.key === ' ' || e.key === 'Enter')) { e.preventDefault(); end() } }}>
          <Mic size={16} strokeWidth={1.6} />
          <Bars mode={mode} level={live?.level ?? 0} analyser={player.readAnalyser} />
          <span>{ptt ? (talkMode === 'tap' ? 'pause or tap to send' : 'release to send') : talkMode === 'tap' ? 'tap to talk' : 'hold space'}</span>
        </button>
        {busy && <button type="button" className="icon" aria-label="Stop speaking" onClick={stop}><Square size={13} /></button>}
        <input className="type" aria-label="Type a sentence to speak" placeholder="or type it…" value={text} maxLength={textLimit}
          onChange={(e) => setText(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter' && !e.nativeEvent.isComposing) speakTyped() }} />
      </footer>

      <div className={`toast ${notice ? 'is-shown' : ''}`} role="status">{notice}</div>
    </div>
  )
}
