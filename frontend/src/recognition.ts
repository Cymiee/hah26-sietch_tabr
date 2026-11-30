import { useCallback, useEffect, useRef, useState } from 'react'
import type { Emotion } from './voice'

export type Point = [number, number]
export type Provenance = 'audio' | 'lips' | 'both' | 'bank' | 'none'
export type Sentence = {
  type: 'sentence'
  id: number
  text: string
  unsure: number[]
  deleted: string[]
  auto_speak: boolean
  confidence: number
  mode?: 'voiced' | 'silent' | 'noisy'
  weights?: { audio: number; lips: number }
  provenance?: Provenance[]
  emotion?: Emotion
  timings?: Record<string, number>
}
export type Live = {
  type: 'live'
  face: boolean
  level: number
  ptt: boolean
  weights: { audio: number; lips: number }
  emotion?: Emotion
  activity?: { voice: boolean; mouth: boolean }
  tracking?: { head: Point[]; lips: Point[] } | null
  profile?: { stutter_filter: boolean; tic_sensitivity: number }
}
export type Health = {
  camera?: { ok: boolean }
  asr_employee?: { connected: boolean }
  vsr?: { ready: boolean }
  llm?: { configured: boolean }
}
type Event = Live | Sentence | { type: 'tic'; source: string; severity: number } |
  { type: 'partial'; text: string } |
  { type: 'customer'; text: string } | { type: 'calib_prompt'; index: number; total: number; text: string } |
  { type: 'calib_done'; weights: { audio: number; lips: number } }

export const backendUrl = (import.meta.env.VITE_RECOGNITION_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')

export function useRecognition(onEvent: (event: Event) => void) {
  const [connected, setConnected] = useState(false)
  const socket = useRef<WebSocket | null>(null)
  const handler = useRef(onEvent)
  handler.current = onEvent
  useEffect(() => {
    let stopped = false
    let retry = 0
    function connect() {
      const url = new URL('/ws', backendUrl)
      url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
      const ws = new WebSocket(url)
      socket.current = ws
      ws.onopen = () => setConnected(true)
      ws.onmessage = (message) => {
        try { handler.current(JSON.parse(message.data) as Event) } catch { /* Ignore malformed messages. */ }
      }
      ws.onclose = () => {
        setConnected(false)
        if (!stopped) retry = window.setTimeout(connect, 1000)
      }
      ws.onerror = () => ws.close()
    }
    connect()
    return () => { stopped = true; window.clearTimeout(retry); socket.current?.close(); socket.current = null }
  }, [])
  const send = useCallback((message: object) => {
    if (socket.current?.readyState !== WebSocket.OPEN) return false
    socket.current.send(JSON.stringify(message))
    return true
  }, [])
  return { connected, send }
}
