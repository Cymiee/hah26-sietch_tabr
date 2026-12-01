import { createVoiceAnalyser } from './audioAnalysis'
import { backendUrl } from './recognition'
import { indexTTSVoices, voices } from './voice'
import type { VoiceId } from './voice'

export type Provider = 'indextts' | 'gemini' | 'browser'
type SpeechState = { phase: 'idle' | 'synthesizing' | 'speaking'; provider?: Provider; fallback?: boolean }
type SpeechJob = { text: string; voiceId: VoiceId; emotionVector: number[]; tone?: string; onStarted?: () => void }

// Voices, in order of preference:
//  1. IndexTTS 2.5 on Modal (frontend/server/app.py): expressive, uses the tone's emotion vector. Used once a
//     warm-up call has succeeded; needs a Modal login.
//  2. Gemini TTS voices streamed through the backend (backend/tts.py), via OpenRouter with the tone as a delivery
//     instruction (or the Gemini API directly); first audio in ~1 s, played chunk by chunk as it arrives.
//  3. The browser's own voice, so the counter is never left in silence.
const INDEXTTS_DEADLINE_MS = 6000
// Streaming playback without artefacts: the context runs at the TTS sample rate (no per-chunk resampling, which
// clicks at every join), and the ~50 ms network chunks are merged into larger, sample-contiguous blocks.
const TTS_RATE = 24000
const START_BUFFER_S = 0.25 // audio collected before playback starts (absorbs network jitter)
const BLOCK_S = 0.2 // later audio is scheduled in blocks of at least this length

/** A system voice for the chosen output voice: its listed look-alikes first (premium / enhanced versions of the same
 *  name preferred), else the most natural English voice installed. The plain default is the robotic last resort. */
function browserVoiceFor(voiceId: VoiceId, all: SpeechSynthesisVoice[]): SpeechSynthesisVoice | undefined {
  const english = all.filter((v) => v.lang.toLowerCase().startsWith('en'))
  const quality = (v: SpeechSynthesisVoice) => (/natural|neural|premium|enhanced|siri/i.test(v.name) ? 0 : 1)
  const wanted = voices.find((v) => v.id === voiceId)?.browser ?? []
  for (const name of wanted) {
    const match = english.filter((v) => v.name.toLowerCase().startsWith(name.toLowerCase())).sort((a, b) => quality(a) - quality(b))
    if (match.length) return match[0]
  }
  const rank = (v: SpeechSynthesisVoice) => {
    const name = v.name.toLowerCase()
    if (quality(v) === 0) return 0
    if (name.startsWith('google') && /uk english|us english/.test(name)) return 1
    if (/samantha|serena|daniel|karen|moira|tessa|ava|zoe/.test(name)) return 2
    return 3
  }
  return english.sort((a, b) => rank(a) - rank(b))[0]
}

export class SpeechOutput {
  private state: SpeechState = { phase: 'idle' }
  private listeners = new Set<() => void>()
  private queue: SpeechJob[] = []
  private context?: AudioContext
  private analyser?: AnalyserNode
  private abort?: AbortController
  private sources: AudioBufferSourceNode[] = []
  private draining = false
  private indexTTS: boolean | null = null // null = not probed yet

  getSnapshot = () => this.state

  subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => { this.listeners.delete(listener) }
  }

  private update(state: SpeechState) {
    this.state = state
    this.listeners.forEach((listener) => listener())
  }

  async enable() {
    if (!this.context) {
      this.context = new AudioContext({ latencyHint: 'interactive', sampleRate: TTS_RATE })
      this.analyser = createVoiceAnalyser(this.context)
      this.analyser.connect(this.context.destination)
    }
    if (this.context.state !== 'running') await this.context.resume()
    if (this.indexTTS === null) this.probeIndexTTS()
    window.speechSynthesis?.getVoices() // Chrome loads the voice list lazily; ask early so the fallback can choose
  }

  /** One warm-up call decides whether the IndexTTS worker is reachable (it also warms its GPU). */
  private probeIndexTTS() {
    this.indexTTS = false
    fetch('/api/tts/warm', { method: 'POST', signal: AbortSignal.timeout(30000) })
      .then((r) => { this.indexTTS = r.ok })
      .catch(() => { this.indexTTS = false })
  }

  readAnalyser = () => this.analyser

  enqueue(job: SpeechJob) {
    this.queue.push({ ...job, emotionVector: [...job.emotionVector] })
    void this.playNext()
  }

  stop() {
    this.queue = []
    this.abort?.abort()
    this.stopSources()
    window.speechSynthesis?.cancel()
    this.update({ phase: 'idle' })
  }

  close() {
    this.stop()
    if (this.context) void this.context.close().catch(() => undefined)
    this.context = undefined
    this.analyser = undefined
  }

  private stopSources() {
    for (const s of this.sources) { try { s.stop() } catch { /* already stopped */ } }
    this.sources = []
  }

  private until(seconds: number, signal: AbortSignal) {
    return new Promise<void>((resolve) => {
      const id = window.setTimeout(resolve, Math.max(0, seconds * 1000))
      signal.addEventListener('abort', () => { window.clearTimeout(id); resolve() })
    })
  }

  /** IndexTTS returns a complete WAV. */
  private async playIndexTTS(job: SpeechJob, signal: AbortSignal): Promise<boolean> {
    const { context, analyser } = this
    if (!context || !analyser) return false
    const response = await fetch('/api/tts/speak', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: job.text, voiceId: job.voiceId, emotionVector: job.emotionVector }),
      signal: AbortSignal.any([signal, AbortSignal.timeout(INDEXTTS_DEADLINE_MS)]),
    })
    if (!response.ok) return false
    const buffer = await context.decodeAudioData(await response.arrayBuffer())
    if (signal.aborted) return true
    const source = context.createBufferSource()
    source.buffer = buffer
    source.connect(analyser)
    this.sources = [source]
    source.start()
    job.onStarted?.()
    this.update({ phase: 'speaking', provider: 'indextts' })
    await this.until(buffer.duration, signal)
    return true
  }

  /** Gemini TTS: raw 16-bit PCM streamed from the backend; each chunk is scheduled the moment it arrives. */
  private async playGeminiStream(job: SpeechJob, signal: AbortSignal): Promise<boolean> {
    const { context, analyser } = this
    if (!context || !analyser) return false
    const response = await fetch(`${backendUrl}/tts/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: job.text, voice: job.voiceId, tone: job.tone ?? 'neutral' }),
      signal,
    })
    if (!response.ok || !response.body) return false
    const rate = Number(response.headers.get('X-Sample-Rate')) || TTS_RATE
    const reader = response.body.getReader()
    let carry: Uint8Array | null = null
    let pending: Int16Array[] = []
    let pendingLen = 0
    let at = 0
    let started = false
    this.sources = []
    const flush = () => {
      if (!pendingLen) return
      const buffer = context.createBuffer(1, pendingLen, rate)
      const channel = buffer.getChannelData(0)
      let o = 0
      for (const part of pending) { for (let i = 0; i < part.length; i++) channel[o++] = part[i] / 32768 }
      pending = []
      pendingLen = 0
      const source = context.createBufferSource()
      source.buffer = buffer
      source.connect(analyser)
      if (!started || at < context.currentTime + 0.01) at = context.currentTime + 0.03 // start, or recover from underrun
      source.start(at)
      at += buffer.duration // next block starts exactly where this one ends (sample-contiguous)
      this.sources.push(source)
      if (!started) {
        started = true
        window.setTimeout(() => job.onStarted?.(), 30) // report when sound actually begins
        this.update({ phase: 'speaking', provider: 'gemini' })
      }
    }
    for (;;) {
      const { value, done } = await reader.read()
      if (signal.aborted) break
      if (done) { flush(); break }
      let bytes = value
      if (carry) { const merged = new Uint8Array(carry.length + bytes.length); merged.set(carry); merged.set(bytes, carry.length); bytes = merged }
      const even = bytes.length - (bytes.length % 2)
      carry = even < bytes.length ? bytes.slice(even) : null
      if (even === 0) continue
      const pcm = new Int16Array(bytes.slice(0, even).buffer) // copy -> aligned buffer
      pending.push(pcm)
      pendingLen += pcm.length
      if (pendingLen >= rate * (started ? BLOCK_S : START_BUFFER_S)) flush()
    }
    if (started) await this.until(at - context.currentTime, signal)
    return started
  }

  private speakWithBrowser(job: SpeechJob, signal: AbortSignal): Promise<void> {
    return new Promise((resolve) => {
      const synth = window.speechSynthesis
      if (!synth || signal.aborted) return resolve()
      const utterance = new SpeechSynthesisUtterance(job.text)
      const voice = browserVoiceFor(job.voiceId, synth.getVoices())
      if (voice) { utterance.voice = voice; utterance.lang = voice.lang }
      utterance.pitch = voices.find((v) => v.id === job.voiceId)?.pitch ?? 1 // keeps voices distinct if they share one
      utterance.onstart = () => { job.onStarted?.(); this.update({ phase: 'speaking', provider: 'browser', fallback: true }) }
      utterance.onend = () => resolve()
      utterance.onerror = () => resolve()
      signal.addEventListener('abort', () => { synth.cancel(); resolve() })
      synth.cancel()
      synth.speak(utterance)
    })
  }

  private async playNext() {
    if (this.draining) return
    const job = this.queue.shift()
    if (!job) return
    this.draining = true
    const request = new AbortController()
    this.abort = request
    let provider: Provider = 'browser'
    try {
      this.update({ phase: 'synthesizing' })
      let played = false
      if (this.indexTTS && indexTTSVoices.has(job.voiceId)) {
        played = await this.playIndexTTS(job, request.signal).catch(() => false)
        if (played) provider = 'indextts'
      }
      if (!played && !request.signal.aborted) {
        played = await this.playGeminiStream(job, request.signal).catch(() => false)
        if (played) provider = 'gemini'
      }
      if (!played && !request.signal.aborted) await this.speakWithBrowser(job, request.signal)
      if (!request.signal.aborted) this.update({ phase: 'idle', provider, fallback: provider === 'browser' })
    } finally {
      this.stopSources()
      this.abort = undefined
      this.draining = false
      void this.playNext()
    }
  }
}
