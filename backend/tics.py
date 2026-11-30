"""Motor-tic detection from head pose and upper-face blendshapes.

Method (per frame, computed during capture):
  1. Each channel's value gets a 3-frame median filter (removes one-frame
     landmark glitches but preserves the sharp edge of a real jerk), then
     speed = |x[i] - x[i-2]| / (t[i] - t[i-2]). The two-frame span means a
     real step (a tic can complete within one 33 ms frame) lights up two
     consecutive frames. Head angles are unwrapped first.
  2. Each channel's speed is z-scored against the employee's calibration
     baseline, recorded *while they read sentences aloud*, so normal expressive
     speech is "normal". Baselines are robust and tail-aware:
     centre = median, scale = max(1.4826 * MAD, (P99 - median) / 2.33), so the
     employee's own 99th-percentile speaking motion maps to z ~ 2.3 (< k).
  3. head score = max z over yaw/pitch/roll; face score = max z over 13
     upper-face channels (mouth/jaw/smile excluded: speech moves them).
  4. A tic = score > k (``tic_sensitivity``, default 4) for >= 2 consecutive
     frames. Severity = peak / k. Same-source intervals < 100 ms apart merge.
  5. Blinks are normal: an eyeBlink spike only counts if the same eye's squint
     is also elevated (a hard squeeze), or if >= 3 blinks occur within 1 s.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backend.schema import FaceFrame, TicInterval

HEAD_CHANNELS = ("yaw", "pitch", "roll")
FACE_CHANNELS = (
    "eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekSquintLeft", "cheekSquintRight", "noseSneerLeft", "noseSneerRight",
)
CHANNELS = HEAD_CHANNELS + FACE_CHANNELS
_BLINK_PAIRS = (("eyeBlinkLeft", "eyeSquintLeft"), ("eyeBlinkRight", "eyeSquintRight"))

# Uncalibrated defaults (speed units: deg/s for head, blendshape-units/s for face), set from a real
# recording of normal behaviour on the demo laptop (yaw up to 69 deg/s, squint up to 2.4/s) so that
# normal motion stays below k = 4 while a tic jerk (150-400 deg/s) or a hard squeeze (~9/s) is far above.
# Replaced by the employee's own numbers after calibration.
_DEFAULT_MEAN = {**{c: 8.0 for c in HEAD_CHANNELS}, **{c: 0.3 for c in FACE_CHANNELS}}
_DEFAULT_STD = {**{c: 18.0 for c in HEAD_CHANNELS}, **{c: 0.9 for c in FACE_CHANNELS}}
_MIN_STD = {**{c: 3.0 for c in HEAD_CHANNELS}, **{c: 0.15 for c in FACE_CHANNELS}}


@dataclass
class Baseline:
    mean: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_MEAN))
    std: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_STD))
    calibrated: bool = False

    def to_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std, "calibrated": self.calibrated}

    @classmethod
    def from_dict(cls, d: dict | None) -> Baseline:
        if not d:
            return cls()
        return cls(mean={**_DEFAULT_MEAN, **d.get("mean", {})}, std={**_DEFAULT_STD, **d.get("std", {})},
                   calibrated=bool(d.get("calibrated", False)))


# ------------------------------------------------------------------------ signals
def _median3(x: np.ndarray) -> np.ndarray:
    if len(x) < 3:
        return x.copy()
    padded = np.concatenate([x[:1], x, x[-1:]])
    return np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)


def channel_values(faces: list[FaceFrame]) -> dict[str, np.ndarray]:
    vals: dict[str, np.ndarray] = {
        "yaw": np.array([f.yaw for f in faces], dtype=np.float64),
        "pitch": np.array([f.pitch for f in faces], dtype=np.float64),
        "roll": np.array([f.roll for f in faces], dtype=np.float64),
    }
    for c in FACE_CHANNELS:
        vals[c] = np.array([f.blendshapes.get(c, 0.0) for f in faces], dtype=np.float64)
    return vals


def channel_speeds(faces: list[FaceFrame]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(times, {channel: filtered speed}) - speed is 0 where the face is missing."""
    t = np.array([f.t for f in faces], dtype=np.float64)
    found = np.array([f.found for f in faces], dtype=bool)
    n = len(faces)
    speeds: dict[str, np.ndarray] = {}
    if n == 0:
        return t, {c: np.zeros(0) for c in CHANNELS}
    lag = np.maximum(np.arange(n) - 2, 0)  # index i-2 (clamped)
    dt = np.clip(t - t[lag], 1 / 120, None)
    # speed is only defined where frames i, i-1 and i-2 were all tracked
    valid = found & found[lag] & found[np.maximum(np.arange(n) - 1, 0)] & (np.arange(n) >= 2)
    for c, x in channel_values(faces).items():
        if c in HEAD_CHANNELS:
            x = np.degrees(np.unwrap(np.radians(x)))  # wrap-safe before filtering
        x = _median3(x)
        speeds[c] = np.where(valid, np.abs(x - x[lag]) / dt, 0.0)
    return t, speeds


def fit_baseline(face_sequences: list[list[FaceFrame]]) -> Baseline:
    """Robust per-channel speed statistics from calibration utterances."""
    pooled: dict[str, list[np.ndarray]] = {c: [] for c in CHANNELS}
    for faces in face_sequences:
        found = np.array([f.found for f in faces], dtype=bool)
        _, sp = channel_speeds(faces)
        for c in CHANNELS:
            pooled[c].append(sp[c][found])
    mean, std = {}, {}
    for c in CHANNELS:
        x = np.concatenate(pooled[c]) if pooled[c] else np.zeros(0)
        if x.size < 10:
            mean[c], std[c] = _DEFAULT_MEAN[c], _DEFAULT_STD[c]
            continue
        med = float(np.median(x))
        mad = float(np.median(np.abs(x - med))) * 1.4826
        tail = (float(np.percentile(x, 99)) - med) / 2.33
        mean[c], std[c] = med, max(mad, tail, _MIN_STD[c])
    return Baseline(mean=mean, std=std, calibrated=True)


# ------------------------------------------------------------------------- scores
def _blink_onsets(t: np.ndarray, blink: np.ndarray, thr: float = 0.5) -> np.ndarray:
    above = blink > thr
    rising = above & ~np.concatenate([[False], above[:-1]])
    return t[rising]


def _rapid_blink_mask(t: np.ndarray, blink: np.ndarray, count: int = 3, window: float = 1.0) -> np.ndarray:
    """True for frames inside a 1 s window that contains >= 3 blink onsets."""
    onsets = _blink_onsets(t, blink)
    mask = np.zeros(len(t), dtype=bool)
    for i in range(len(onsets) - count + 1):
        if onsets[i + count - 1] - onsets[i] <= window:
            mask |= (t >= onsets[i] - 0.1) & (t <= onsets[i + count - 1] + 0.3)
    return mask


def tic_scores(faces: list[FaceFrame], baseline: Baseline, k: float = 4.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(times, head score, face score) - each score is the max channel z-score."""
    t, sp = channel_speeds(faces)
    if len(t) == 0:
        return t, np.zeros(0), np.zeros(0)
    z = {c: (sp[c] - baseline.mean[c]) / baseline.std[c] for c in CHANNELS}

    vals = channel_values(faces)
    rapid = _rapid_blink_mask(t, np.maximum(vals["eyeBlinkLeft"], vals["eyeBlinkRight"]))
    for blink_c, squint_c in _BLINK_PAIRS:
        squeeze = z[squint_c] > k / 2
        z[blink_c] = np.where(squeeze | rapid, z[blink_c], 0.0)

    head = np.max(np.stack([z[c] for c in HEAD_CHANNELS]), axis=0)
    face = np.max(np.stack([z[c] for c in FACE_CHANNELS]), axis=0)
    return t, head, face


def _runs(score: np.ndarray, k: float, min_frames: int) -> list[tuple[int, int]]:
    above = score > k
    runs, start = [], None
    for i, a in enumerate(above):
        if a and start is None:
            start = i
        elif not a and start is not None:
            if i - start >= min_frames:
                runs.append((start, i - 1))
            start = None
    if start is not None and len(above) - start >= min_frames:
        runs.append((start, len(above) - 1))
    return runs


def merge_intervals(intervals: list[TicInterval], gap: float = 0.1) -> list[TicInterval]:
    out: list[TicInterval] = []
    for iv in sorted(intervals, key=lambda i: (i.source, i.t0)):
        last = out[-1] if out else None
        if last is not None and last.source == iv.source and iv.t0 - last.t1 < gap:
            last.t1 = max(last.t1, iv.t1)
            last.severity = max(last.severity, iv.severity)
        else:
            out.append(TicInterval(iv.t0, iv.t1, iv.severity, iv.source))
    return sorted(out, key=lambda i: i.t0)


def detect_tics(faces: list[FaceFrame], baseline: Baseline | None = None, k: float = 4.0,
                min_frames: int = 2, merge_gap: float = 0.1) -> list[TicInterval]:
    baseline = baseline or Baseline()
    t, head, face = tic_scores(faces, baseline, k)
    found: list[TicInterval] = []
    for source, score in (("head", head), ("face", face)):
        for a, b in _runs(score, k, min_frames):
            # interval spans from the frame before the first fast frame to the last fast frame
            t0 = float(t[max(a - 1, 0)])
            found.append(TicInterval(t0, float(t[b]), round(float(score[a : b + 1].max()) / k, 2), source))  # type: ignore[arg-type]
    return merge_intervals(found, merge_gap)


def tic_fraction(intervals: list[TicInterval], t0: float, t1: float) -> float:
    """Fraction of [t0, t1] covered by tics (union of intervals)."""
    if t1 <= t0:
        return 0.0
    clipped = sorted((max(i.t0, t0), min(i.t1, t1)) for i in intervals if i.t1 > t0 and i.t0 < t1)
    covered, cur_a, cur_b = 0.0, None, None
    for a, b in clipped:
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                covered += cur_b - cur_a  # type: ignore[operator]
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        covered += cur_b - cur_a  # type: ignore[operator]
    return covered / (t1 - t0)


class LiveTicDetector:
    """Feeds on live FaceFrames; returns newly finished tic intervals.

    Re-runs ``detect_tics`` over a short sliding window (cheap: ~60 frames x 16
    channels) and reports each interval once, after it has ended.
    """

    def __init__(self, baseline: Baseline | None = None, k: float = 4.0, window_s: float = 2.0) -> None:
        self.baseline = baseline or Baseline()
        self.k = k
        self.window_s = window_s
        self._frames: list[FaceFrame] = []
        self._emitted_until = -1.0
        self.history: list[TicInterval] = []

    def update(self, face: FaceFrame) -> list[TicInterval]:
        self._frames.append(face)
        cutoff = face.t - self.window_s
        while self._frames and self._frames[0].t < cutoff:
            self._frames.pop(0)
        new = []
        for iv in detect_tics(self._frames, self.baseline, self.k):
            finished = iv.t1 < face.t - 0.05
            if finished and iv.t0 > self._emitted_until:
                new.append(iv)
                self._emitted_until = iv.t1
        self.history.extend(new)
        self.history = [iv for iv in self.history if iv.t1 > face.t - 60]
        return new

    def intervals(self, t0: float, t1: float) -> list[TicInterval]:
        return [iv for iv in self.history if iv.t1 > t0 and iv.t0 < t1]
