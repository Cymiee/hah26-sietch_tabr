// IndexTTS emotion vector order (8 values in 0..1).
export const emotions = ['Happy', 'Angry', 'Sad', 'Afraid', 'Disgusted', 'Melancholic', 'Surprised', 'Calm'] as const

export const voices = [
  { id: 'alba', name: 'Alba' },
  { id: 'rowan', name: 'Rowan' },
] as const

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
export const textLimit = 480
