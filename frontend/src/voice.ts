export const emotions = ['Happy', 'Angry', 'Sad', 'Afraid', 'Disgusted', 'Melancholic', 'Surprised', 'Calm'] as const

export const voices = [
  { id: 'alba', name: 'Alba' },
  { id: 'rowan', name: 'Rowan' },
] as const

export type VoiceId = (typeof voices)[number]['id']
export const neutralEmotion = () => emotions.map(() => 0)
export const textLimit = 480
