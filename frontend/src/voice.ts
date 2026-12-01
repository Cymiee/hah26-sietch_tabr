// IndexTTS emotion vector order (8 values in 0..1).
export const emotions = ['Happy', 'Angry', 'Sad', 'Afraid', 'Disgusted', 'Melancholic', 'Surprised', 'Calm'] as const

// Output voices. Each is an ElevenLabs voice (backend/tts.py ELEVENLABS_VOICES: alice, george, matilda, chris, lily)
// and a Gemini TTS voice for the fallback (`gemini`); alba and rowan also have IndexTTS reference
// recordings (frontend/server/app.py). `browser` lists similar system voices for the offline fallback, best first.
export const voices = [
  { id: 'alba', name: 'Alba', gemini: 'Kore', browser: ['Google UK English Female', 'Serena', 'Kate', 'Samantha'], pitch: 1 },
  { id: 'rowan', name: 'Rowan', gemini: 'Charon', browser: ['Google UK English Male', 'Daniel', 'Arthur', 'Oliver'], pitch: 0.9 },
  { id: 'sana', name: 'Sana', gemini: 'Sulafat', browser: ['Google US English', 'Samantha', 'Ava', 'Allison', 'Susan'], pitch: 1.05 },
  { id: 'idris', name: 'Idris', gemini: 'Achird', browser: ['Rishi', 'Aaron', 'Alex', 'Tom', 'Evan', 'Fred'], pitch: 0.95 },
  { id: 'mira', name: 'Mira', gemini: 'Aoede', browser: ['Karen', 'Moira', 'Tessa', 'Zoe', 'Catherine'], pitch: 1.1 },
] as const

export const indexTTSVoices: ReadonlySet<string> = new Set(['alba', 'rowan'])

export type VoiceId = (typeof voices)[number]['id']

// Speaking tones. "Auto" picks one of these from the employee's face (backend/expression.py).
export const tones = [
  { id: 'neutral', label: 'Neutral', adverb: 'plainly', vector: [0, 0, 0, 0, 0, 0, 0, 0.25] },
  { id: 'warm', label: 'Warm', adverb: 'warmly', vector: [0.5, 0, 0, 0, 0, 0, 0, 0.25] },
  { id: 'apologetic', label: 'Apologetic', adverb: 'apologetically', vector: [0, 0, 0.35, 0, 0, 0.2, 0, 0.2] },
  { id: 'firm', label: 'Firm', adverb: 'firmly', vector: [0, 0.3, 0, 0, 0, 0, 0, 0.3] },
  { id: 'urgent', label: 'Urgent', adverb: 'urgently', vector: [0, 0, 0, 0.2, 0, 0, 0.35, 0] },
] as const

export type ToneId = (typeof tones)[number]['id']
export type Emotion = { tone: ToneId; intensity: number }

/** Emotion vector for a tone; intensity (0.4-1 from the face) scales the expressive part, not the calm part. */
export function toneVector(tone: ToneId, intensity = 1): number[] {
  const preset = tones.find((t) => t.id === tone) ?? tones[0]
  const scale = tone === 'neutral' ? 1 : Math.max(0.4, Math.min(1, intensity))
  return preset.vector.map((value, i) => (i === 7 ? value : value * scale))
}

export const toneLabel = (tone: ToneId) => tones.find((t) => t.id === tone)?.label ?? 'Neutral'
export const toneAdverb = (tone: ToneId) => tones.find((t) => t.id === tone)?.adverb ?? 'plainly'
export const textLimit = 2000
