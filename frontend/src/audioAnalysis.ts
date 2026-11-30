export const analysisSize = 512

export function createVoiceAnalyser(context: AudioContext) {
  const analyser = context.createAnalyser()
  analyser.fftSize = analysisSize
  analyser.smoothingTimeConstant = 0.30
  return analyser
}
