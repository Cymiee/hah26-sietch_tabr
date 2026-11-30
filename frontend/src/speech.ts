import { createVoiceAnalyser } from './audioAnalysis'
import { backendUrl } from './recognition'
import type { VoiceId } from './voice'

export type Provider = 'indextts' | 'gemini' | 'browser'
type SpeechState = { phase: 'idle' | 'synthesizing' | 'speaking'; provider?: Provider; fallback?: boolean }
type SpeechJob = { text: string; voiceId: VoiceId; emotionVector: number[]; onStarted?: () => void }

// Voices, in order of preference:
//  1. IndexTTS 2.5 on Modal (frontend/server/app.py): expressive, uses the tone's emotion vector. Used once a
//     warm-up call has succeeded; needs a Modal login.
//  2. Gemini TTS streamed through the backend (backend/tts.py): plain delivery, first audio in ~0.7 s, played
//     chunk by chunk as it arrives.
//  3. The browser's own voice, so the counter is never left in silence.
const INDEXTTS_DEADLINE_MS = 6000
const STREAM_LEAD_S = 0.08 // small buffer before the first chunk plays, absorbs network jitter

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
      this.context = new AudioContext({ latencyHint: 'interactive' })
      this.analyser = createVoiceAnalyser(this.context)
      this.analyser.connect(this.context.destination)
    }
    if (this.context.state !== 'running') await this.context.resume()
    if (this.indexTTS === null) this.probeIndexTTS()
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
      body: JSON.stringify({ text: job.text, voice: job.voiceId }),
      signal,
    })
    if (!response.ok || !response.body) return false
    const rate = Number(response.headers.get('X-Sample-Rate')) || 24000
    const reader = response.body.getReader()
    let carry: Uint8Array | null = null
    let at = 0
    let started = false
    this.sources = []
    for (;;) {
      const { value, done } = await reader.read()
      if (done || signal.aborted) break
      let bytes = value
      if (carry) { const merged = new Uint8Array(carry.length + bytes.length); merged.set(carry); merged.set(bytes, carry.length); bytes = merged }
      const even = bytes.length - (bytes.length % 2)
      carry = even < bytes.length ? bytes.slice(even) : null
      if (even === 0) continue
      const pcm = new Int16Array(bytes.slice(0, even).buffer) // copy -> aligned buffer
      const buffer = context.createBuffer(1, pcm.length, rate)
      const channel = buffer.getChannelData(0)
      for (let i = 0; i < pcm.length; i++) channel[i] = pcm[i] / 32768
      const source = context.createBufferSource()
      source.buffer = buffer
      source.connect(analyser)
      at = Math.max(at, context.currentTime + (started ? 0.01 : STREAM_LEAD_S))
      source.start(at)
      at += buffer.duration
      this.sources.push(source)
      if (!started) {
        started = true
        window.setTimeout(() => job.onStarted?.(), STREAM_LEAD_S * 1000) // report when sound actually begins
        this.update({ phase: 'speaking', provider: 'gemini' })
      }
    }
    if (started) await this.until(at - context.currentTime, signal)
    return started
  }

  private speakWithBrowser(job: SpeechJob, signal: AbortSignal): Promise<void> {
    return new Promise((resolve) => {
      const synth = window.speechSynthesis
      if (!synth || signal.aborted) return resolve()
      const utterance = new SpeechSynthesisUtterance(job.text)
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
      if (this.indexTTS) {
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
