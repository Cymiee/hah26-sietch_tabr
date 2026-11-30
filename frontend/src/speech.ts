import { createVoiceAnalyser } from './audioAnalysis'
import type { VoiceId } from './voice'

type SpeechState = { phase: 'idle' | 'synthesizing' | 'speaking'; error?: string; fallback?: boolean }
type SpeechJob = { text: string; voiceId: VoiceId; emotionVector: number[]; onStarted?: () => void }

// If IndexTTS (Modal) fails or has not answered by then, speak with the browser's own voice instead,
// so the counter is never left in silence (e.g. a cold GPU start or no Modal login on this machine).
const TTS_DEADLINE_MS = 6000

export class SpeechOutput {
  private state: SpeechState = { phase: 'idle' }
  private listeners = new Set<() => void>()
  private queue: SpeechJob[] = []
  private context?: AudioContext
  private analyser?: AnalyserNode
  private abort?: AbortController
  private source?: AudioBufferSourceNode
  private draining = false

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
  }

  readAnalyser = () => this.analyser

  enqueue(job: SpeechJob) {
    this.queue.push({ ...job, emotionVector: [...job.emotionVector] })
    void this.playNext()
  }

  stop() {
    this.queue = []
    this.abort?.abort()
    this.source?.stop()
    window.speechSynthesis?.cancel()
    this.update({ phase: 'idle' })
  }

  close() {
    this.stop()
    if (this.context) void this.context.close().catch(() => undefined)
    this.context = undefined
    this.analyser = undefined
  }

  private async synthesize(job: SpeechJob, signal: AbortSignal): Promise<AudioBuffer> {
    const { context } = this
    if (!context || context.state !== 'running') throw new Error('Browser audio is not enabled yet.')
    const deadline = AbortSignal.timeout(TTS_DEADLINE_MS)
    const response = await fetch('/api/tts/speak', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: job.text, voiceId: job.voiceId, emotionVector: job.emotionVector }),
      signal: AbortSignal.any([signal, deadline]),
    })
    if (!response.ok) throw new Error('Voice service unavailable')
    return context.decodeAudioData(await response.arrayBuffer())
  }

  private speakWithBrowser(job: SpeechJob, signal: AbortSignal): Promise<void> {
    return new Promise((resolve) => {
      const synth = window.speechSynthesis
      if (!synth || signal.aborted) return resolve()
      const utterance = new SpeechSynthesisUtterance(job.text)
      utterance.rate = 1.0
      utterance.onstart = () => { job.onStarted?.(); this.update({ phase: 'speaking', fallback: true }) }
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
    try {
      this.update({ phase: 'synthesizing' })
      let buffer: AudioBuffer | null = null
      try {
        buffer = await this.synthesize(job, request.signal)
      } catch {
        if (request.signal.aborted) return
      }
      if (request.signal.aborted) return
      if (!buffer || !this.context || !this.analyser) {
        await this.speakWithBrowser(job, request.signal)
      } else {
        const source = this.context.createBufferSource()
        source.buffer = buffer
        source.connect(this.analyser)
        this.source = source
        const ended = new Promise<void>((resolve) => { source.onended = () => resolve() })
        source.start()
        job.onStarted?.()
        this.update({ phase: 'speaking' })
        await ended
      }
      if (!request.signal.aborted) this.update({ phase: 'idle', fallback: !buffer })
    } finally {
      this.source?.disconnect()
      this.source = undefined
      this.abort = undefined
      this.draining = false
      void this.playNext()
    }
  }
}
