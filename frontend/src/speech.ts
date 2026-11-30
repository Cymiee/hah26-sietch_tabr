import { createVoiceAnalyser } from './audioAnalysis'
import type { VoiceId } from './voice'

type SpeechState = { phase: 'idle' | 'synthesizing' | 'speaking'; error?: string }
type SpeechJob = { text: string; voiceId: VoiceId; emotionVector: number[]; onStarted?: () => void }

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
    this.update({ phase: 'idle' })
  }

  close() {
    this.stop()
    if (this.context) void this.context.close().catch(() => undefined)
    this.context = undefined
    this.analyser = undefined
  }

  private async playNext() {
    if (this.draining) return
    const job = this.queue.shift()
    if (!job) return
    this.draining = true
    const request = new AbortController()
    this.abort = request
    try {
      const { context, analyser } = this
      if (!context || !analyser || context.state !== 'running') {
        throw new Error('Press Speak to enable browser audio.')
      }
      this.update({ phase: 'synthesizing' })
      const response = await fetch('/api/tts/speak', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: job.text, voiceId: job.voiceId, emotionVector: job.emotionVector }),
        signal: request.signal,
      })
      if (!response.ok) {
        const result = await response.json().catch(() => null)
        throw new Error(result?.detail ?? 'Speech could not be generated. Try again.')
      }
      const buffer = await context.decodeAudioData(await response.arrayBuffer())
      if (request.signal.aborted) return
      const source = context.createBufferSource()
      source.buffer = buffer
      source.connect(analyser)
      this.source = source
      const ended = new Promise<void>((resolve) => { source.onended = () => resolve() })
      source.start()
      job.onStarted?.()
      this.update({ phase: 'speaking' })
      await ended
      if (!request.signal.aborted) this.update({ phase: 'idle' })
    } catch (error) {
      if (!request.signal.aborted) {
        this.update({ phase: 'idle', error: error instanceof Error ? error.message : 'Speech could not be played.' })
      }
    } finally {
      this.source?.disconnect()
      this.source = undefined
      this.abort = undefined
      this.draining = false
      void this.playNext()
    }
  }
}
