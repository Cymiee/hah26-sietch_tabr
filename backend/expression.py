"""Speaking tone from the face: chooses the voice's emotion without the employee touching a control.

MediaPipe already gives 52 blendshapes per frame. Four expression features are read from them:

    smile  = mouth smile (+ cheek raise)                -> "warm"
    frown  = mouth frown + inner-brow raise (sad brows)  -> "apologetic"
    tense  = brow lowering + nose sneer + lip press      -> "firm"
    alert  = eye widening + outer-brow raise             -> "urgent"

Each feature is compared with the employee's *own neutral face*: an exponential moving average
learned only while they are not speaking, so a resting frown or a permanent smile is not mistaken
for emotion. Mouth-opening channels are not used (speech moves them). Features are averaged over a
window (a sentence, or the last ~1.5 s for the live readout), which smooths out articulation.

The output is a tone label and an intensity in [0, 1]; the frontend maps it to the TTS emotion
controls. The employee can always override it with a tone button.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.schema import FaceFrame

TONES = ("warm", "apologetic", "firm", "urgent")
_FEATURE_TONE = {"smile": "warm", "frown": "apologetic", "tense": "firm", "alert": "urgent"}
# Rise above the personal neutral face needed before a tone is reported (blendshape units).
_THRESHOLD = {"smile": 0.12, "frown": 0.08, "tense": 0.10, "alert": 0.12}


def _avg(b: dict[str, float], *keys: str) -> float:
    return sum(b.get(k, 0.0) for k in keys) / len(keys)


def features(face: FaceFrame) -> dict[str, float]:
    b = face.blendshapes
    brow_outer = _avg(b, "browOuterUpLeft", "browOuterUpRight")
    return {
        "smile": _avg(b, "mouthSmileLeft", "mouthSmileRight") + 0.3 * _avg(b, "cheekSquintLeft", "cheekSquintRight"),
        "frown": 0.6 * _avg(b, "mouthFrownLeft", "mouthFrownRight") + 0.4 * max(0.0, b.get("browInnerUp", 0.0) - brow_outer),
        "tense": 0.5 * _avg(b, "browDownLeft", "browDownRight") + 0.3 * _avg(b, "noseSneerLeft", "noseSneerRight")
        + 0.2 * _avg(b, "mouthPressLeft", "mouthPressRight"),
        "alert": 0.5 * _avg(b, "eyeWideLeft", "eyeWideRight") + 0.5 * brow_outer,
    }


@dataclass
class ExpressionEstimator:
    alpha: float = 0.02  # baseline adaptation per idle frame (~5 s at 10 fps idle tracking)
    baseline: dict[str, float] | None = None
    idle_frames: int = 0
    _last: dict = field(default_factory=dict)

    def observe(self, face: FaceFrame, idle: bool) -> None:
        """Feed every tracked frame; only idle (not speaking) frames update the neutral face."""
        if not (face.found and idle and face.blendshapes):
            return
        f = features(face)
        if self.baseline is None:
            self.baseline = dict(f)
        else:
            for k, v in f.items():
                self.baseline[k] += self.alpha * (v - self.baseline[k])
        self.idle_frames += 1

    def estimate(self, faces: list[FaceFrame]) -> dict:
        """Tone over a window of frames: {"tone", "intensity", "scores"}."""
        found = [features(f) for f in faces if f.found and f.blendshapes]
        if not found:
            return {"tone": "neutral", "intensity": 0.0, "scores": {}}
        mean = {k: sum(f[k] for f in found) / len(found) for k in found[0]}
        base = self.baseline or {k: 0.0 for k in mean}
        # how many thresholds above the personal neutral face each feature is
        ratio = {k: (mean[k] - base.get(k, 0.0)) / _THRESHOLD[k] for k in mean}
        best = max(ratio, key=ratio.get)  # type: ignore[arg-type]
        scores = {_FEATURE_TONE[k]: round(max(0.0, v), 2) for k, v in ratio.items()}
        if ratio[best] < 1.0:
            return {"tone": "neutral", "intensity": 0.0, "scores": scores}
        intensity = min(1.0, 0.4 + 0.3 * (ratio[best] - 1.0))
        return {"tone": _FEATURE_TONE[best], "intensity": round(intensity, 2), "scores": scores}
