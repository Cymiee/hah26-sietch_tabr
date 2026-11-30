import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'
import type { CSSProperties } from 'react'
import { Check, ChevronLeft, ChevronRight, Square, Volume2 } from 'lucide-react'
import { Stage } from './Stage'
import { PaletteFilter } from './PaletteFilter'
import { backendUrl, useRecognition } from './recognition'
import type { Live, Sentence } from './recognition'
import { SpeechOutput } from './speech'
import { emotions, neutralEmotion, textLimit, voices } from './voice'
import type { VoiceId } from './voice'

export function App() {
  const [player] = useState(() => new SpeechOutput())
  const playback = useSyncExternalStore(player.subscribe, player.getSnapshot)
  const [open, setOpen] = useState(true)
  const [voiceId, setVoice] = useState<VoiceId>('alba')
  const [emotionVector, setEmotion] = useState(neutralEmotion)
  const [text, setText] = useState('')
  const [sentence, setSentence] = useState<Sentence | null>(null)
  const [partial, setPartial] = useState('')
  const [live, setLive] = useState<Live | null>(null)
  const [customer, setCustomer] = useState('')
  const [tic, setTic] = useState('')
  const [calibration, setCalibration] = useState('')
  const [camera, setCamera] = useState(true)
  const [filtered, setFiltered] = useState(false)
  const [ptt, setPtt] = useState(false)
  const [audioError, setAudioError] = useState('')
  const [stutterFilter, setStutterFilter] = useState(false)
  const [sensitivity, setSensitivity] = useState(4)
  const [health, setHealth] = useState<{ asr_employee?: { connected: boolean }; vsr?: { ready: boolean }; llm?: { configured: boolean } } | null>(null)
  const outputEpoch = useRef(0)
  const down = useRef(false)
  const seen = useRef(new Set<number>())
  const selection = useRef({ voiceId, emotionVector })
  const sendRef = useRef<(message: object) => boolean>(() => false)
  const timer = useRef<number | undefined>(undefined)
  selection.current = { voiceId, emotionVector }
  const speaking = playback.phase === 'speaking'
  const busy = playback.phase !== 'idle'

  const saySentence = useCallback((message: string, id?: number) => {
    const attempt = outputEpoch.current
    void player.enable().then(() => {
      if (attempt !== outputEpoch.current) return
      player.enqueue({
        text: message, ...selection.current,
        onStarted: id === undefined ? undefined : () => sendRef.current({ type: 'audio_started', id, t: Date.now() }),
      })
    }).catch(() => setAudioError('Select Speak to enable browser audio.'))
  }, [player])

  const { connected, send } = useRecognition((event) => {
    if (event.type === 'live') {
      setLive(event)
      if (event.profile) { setStutterFilter(event.profile.stutter_filter); setSensitivity(event.profile.tic_sensitivity) }
    }
    else if (event.type === 'partial') setPartial(event.text)
    else if (event.type === 'customer') setCustomer(event.text)
    else if (event.type === 'tic') {
      setTic(`Possible ${event.source} tic detected`)
      window.clearTimeout(timer.current)
      timer.current = window.setTimeout(() => setTic(''), 4500)
    } else if (event.type === 'calib_prompt') {
      setCalibration(`${event.index}/${event.total}  ·  ${event.text}`)
    } else if (event.type === 'calib_done') {
      setCalibration('Calibration complete')
    } else if (event.type === 'sentence' && !seen.current.has(event.id)) {
      seen.current.add(event.id)
      setPartial('')
      if (!event.text.trim()) return
      setSentence(event)
      setText(event.text)
      if (event.auto_speak && event.text.length <= textLimit) saySentence(event.text, event.id)
    }
  })
  sendRef.current = send

  useEffect(() => {
    if (!connected) { down.current = false; setPtt(false); setLive(null); return }
    const abort = new AbortController()
    const check = () => fetch(`${backendUrl}/health`, { signal: abort.signal }).then((response) => response.json()).then(setHealth).catch(() => undefined)
    void check()
    const interval = window.setInterval(check, 10000)
    return () => { abort.abort(); window.clearInterval(interval); if (down.current) send({ type: 'ptt_up' }); down.current = false }
  }, [connected, send])
  useEffect(() => () => { outputEpoch.current++; window.clearTimeout(timer.current); player.close() }, [player])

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
  useEffect(() => {
    function keydown(event: KeyboardEvent) {
      if (event.code !== 'Space' || event.repeat || event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement || event.target instanceof HTMLButtonElement) return
      event.preventDefault()
      begin()
    }
    function keyup(event: KeyboardEvent) { if (event.code === 'Space' && down.current) { event.preventDefault(); end() } }
    window.addEventListener('keydown', keydown)
    window.addEventListener('keyup', keyup)
    return () => { window.removeEventListener('keydown', keydown); window.removeEventListener('keyup', keyup) }
  })

  function stop() { outputEpoch.current++; player.stop() }
  function speak() {
    const message = text.trim()
    if (!message || message.length > textLimit || busy) return
    if (sentence && !sentence.auto_speak) send({ type: 'confirm', id: sentence.id })
    saySentence(message, sentence?.id)
    setSentence((current) => current ? { ...current, auto_speak: true } : null)
  }
  function retry() {
    if (!sentence) return
    send({ type: 'retry', id: sentence.id })
    setSentence(null)
    setText('')
  }
  const held = sentence && !sentence.auto_speak
  const displayWords = sentence?.text.split(' ') ?? []
  const filteredWords = sentence?.deleted ?? []

  return (
    <main className="workstation" aria-label="Speech workstation">
      <PaletteFilter />
      <Stage camera={camera && connected ? `${backendUrl}/video` : null} filtered={filtered} tracking={live?.tracking}
        active={speaking || ptt} inputLevel={ptt && !speaking ? live?.level ?? 0 : 0} analyser={() => speaking ? player.readAnalyser() : undefined} />
      <div className="brand"><img src="/equivox.jpg" alt="Equivox" width={1280} height={640} /></div>
      <div className="live-status" role="status">
        <span>{connected ? (live?.face ? 'Face tracked' : 'Face not detected') : 'Backend disconnected'}</span>
        {connected && health && <span>Lips {health.vsr?.ready ? 'ready' : 'unavailable'} · Voice {health.asr_employee?.connected ? 'ready' : 'unavailable'} · Fusion {health.llm?.configured ? 'ready' : 'unavailable'}</span>}
        {connected && live?.weights && <span>Voice {Math.round(live.weights.audio * 100)}% · Lips {Math.round(live.weights.lips * 100)}%</span>}
        {tic && <strong>{tic}</strong>}
        {customer && <span>Customer · {customer}</span>}
        {calibration && <span>{calibration}</span>}
      </div>
      <aside className="drawer" aria-label="Speech controls">
        <button type="button" className="drawer-toggle" aria-expanded={open} aria-controls="speech-controls"
          aria-label={open ? 'Collapse speech controls' : 'Expand speech controls'} onClick={() => setOpen(!open)}>
          {open ? <ChevronRight size={15} strokeWidth={1.45} /> : <ChevronLeft size={15} strokeWidth={1.45} />}
        </button>
        <div id="speech-controls" className="drawer-content" hidden={!open}>
          <fieldset className="voices"><legend>Voice</legend>
            {voices.map((voice) => <label key={voice.id} className="voice-choice">
              <input type="radio" name="voice" value={voice.id} checked={voiceId === voice.id} onChange={() => setVoice(voice.id)} />
              <span>{voice.name}</span>{voiceId === voice.id && <Check size={15} aria-hidden="true" />}
            </label>)}
          </fieldset>
          <fieldset className="emotions"><legend>Emotion</legend>
            {emotions.map((emotion, index) => {
              const value = Math.round(emotionVector[index] * 100)
              return <div className="emotion" key={emotion}>
                <label htmlFor={`emotion-${emotion}`}>{emotion}</label>
                <input type="range" id={`emotion-${emotion}`} min={0} max={100} step={5} value={value}
                  style={{ '--level': `${value}%` } as CSSProperties} aria-valuetext={`${value} percent`}
                  onChange={(event) => setEmotion((mix) => mix.map((previous, i) => i === index ? Number(event.target.value) / 100 : previous))} />
                <output htmlFor={`emotion-${emotion}`}>{value}</output>
              </div>
            })}
          </fieldset>
          <div className="settings">
            <label><input type="checkbox" checked={camera} onChange={(event) => setCamera(event.target.checked)} /> Camera preview</label>
            <label><input type="checkbox" checked={filtered} onChange={(event) => setFiltered(event.target.checked)} /> Camera filter</label>
            <label><input type="checkbox" checked={stutterFilter} onChange={(event) => { setStutterFilter(event.target.checked); send({ type: 'profile', data: { stutter_filter: event.target.checked } }) }} /> Filter disfluencies</label>
            <label className="sensitivity">Tic sensitivity <input type="range" min={2} max={10} value={sensitivity} onChange={(event) => { const value = Number(event.target.value); setSensitivity(value); send({ type: 'profile', data: { tic_sensitivity: value } }) }} /> {sensitivity}</label>
            <button disabled={!connected} onClick={() => send({ type: 'calib_start' })}>Calibrate</button>
          </div>
        </div>
      </aside>
      <div className="composer-dock">
        {partial && <div className="transcript" aria-live="polite">{partial}</div>}
        {sentence && <div className="transcript" aria-live="polite">
          <div>{displayWords.map((word, i) => <span key={i} className={sentence.unsure?.includes(i) ? 'uncertain' : ''}>{word} </span>)}
            {filteredWords.length > 0 && <del> {filteredWords.join(' ')}</del>}
          </div>
          {held && <div className="review-actions"><span>Review before speaking</span><button onClick={retry}>Retry</button></div>}
        </div>}
        {(playback.error || audioError || busy) && <p className="composer-status" role="status">{playback.error || audioError || (speaking ? 'Speaking' : 'Generating')}</p>}
        <div className="composer">
          <input aria-label="Text to speak" value={text} maxLength={Math.max(textLimit, text.length)} placeholder="Type to speak"
            onChange={(event) => setText(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.nativeEvent.isComposing) speak() }} />
          {busy ? <button type="button" title="Stop" aria-label="Stop" onClick={stop}><Square size={15} /></button>
            : <button type="button" title={held ? 'Confirm and speak' : 'Speak'} aria-label={held ? 'Confirm and speak' : 'Speak'} disabled={!text.trim() || text.trim().length > textLimit} onClick={speak}><Volume2 size={17} /></button>}
        </div>
        <button className={`push-to-talk ${ptt ? 'recording' : ''}`} disabled={!connected}
          onPointerDown={(event) => { event.preventDefault(); event.currentTarget.setPointerCapture(event.pointerId); begin() }}
          onPointerUp={end} onPointerCancel={end} onKeyDown={(event) => { if ((event.key === ' ' || event.key === 'Enter') && !event.repeat) { event.preventDefault(); begin() } }}
          onKeyUp={(event) => { if (event.key === ' ' || event.key === 'Enter') { event.preventDefault(); end() } }}>
          {ptt ? 'Listening · release to send' : 'Hold to speak · Space'}
        </button>
      </div>
    </main>
  )
}
