"""Per-utterance signal quality -> effective modality weights.

Audio quality
  * ``asr_conf``    mean ASR word confidence (0 when no words)
  * ``snr_db``      speech level vs. noise floor of the employee mic
                    (90th vs. 10th percentile of 50 ms RMS frames)
  * ``av_sync``     audio-visual synchrony: max Pearson correlation between the
                    mouth-opening track and the mic loudness envelope within
                    +/-200 ms lag. High = the voice we hear comes from the lips
                    we see; low with loud audio = someone else / crowd noise.
Lip quality
  * ``face_frac``   fraction of frames with a tracked face
  * ``tic_frac``    fraction of the utterance inside motor tics
  * ``lip_conf``    top-1 hypothesis per-token confidence
  * ``lip_margin``  posterior gap between the top-2 hypotheses

Effective weights (documented, deliberately simple)::

    q_audio = asr_conf * s(snr_db; 8 dB, 3) * (0.5 + 0.5 * sync)     (0 if no words)
    q_lips  = face_frac * (1 - tic_frac) * (0.4 + 0.6 * lip_conf)    (x0.1 if the top hypothesis loops one word)
    w_audio = P_audio * q_audio / (P_audio * q_audio + P_lips * q_lips)

where ``s`` is a logistic, ``sync = clip(av_sync / 0.4, 0, 1)`` (0.5 when not
measurable) and ``P_*`` are the employee's calibrated profile weights.
The detected speaking ``mode`` (voiced / silent / noisy) is reported too.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

from backend.schema import FaceFrame, Hypothesis, TicInterval, Word
from backend.tics import tic_fraction


@dataclass
class Quality:
    asr_conf: float = 0.0
    asr_words: int = 0
    snr_db: float = 0.0
    speech_rms: float = 0.0
    av_sync: float | None = None
    face_frac: float = 0.0
    tic_frac: float = 0.0
    lip_conf: float = 0.0
    lip_margin: float = 0.0
    mouth_activity: float = 0.0
    lips_degenerate: bool = False
    mode: str = "voiced"
    w_audio: float = 0.5
    w_lips: float = 0.5

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}

    @property
    def weights(self) -> dict[str, float]:
        return {"audio": round(self.w_audio, 2), "lips": round(self.w_lips, 2)}


def _frame_rms(audio: np.ndarray, sr: int, hop_s: float) -> np.ndarray:
    hop = max(1, int(sr * hop_s))
    x = audio.astype(np.float32) / 32768.0
    n = len(x) // hop
    if n == 0:
        return np.zeros(0)
    return np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)


def snr_estimate(audio: np.ndarray, sr: int) -> tuple[float, float]:
    """(snr_db, speech_rms) from the spread of 50 ms frame energies."""
    rms = _frame_rms(audio, sr, 0.05)
    if rms.size < 4:
        return 0.0, 0.0
    noise, speech = np.percentile(rms, 10), np.percentile(rms, 90)
    return float(20 * math.log10((speech + 1e-6) / (noise + 1e-6))), float(speech)


def av_sync(mouth_open: np.ndarray, audio: np.ndarray, sr: int, fps: float = 25.0,
            max_lag_s: float = 0.2) -> float | None:
    """Max lagged correlation between mouth opening and audio loudness (None if undefined)."""
    env = _frame_rms(audio, sr, 1.0 / fps)
    n = min(len(env), len(mouth_open))
    if n < 10:
        return None
    m = np.asarray(mouth_open[:n], dtype=np.float64)
    e = np.log(env[:n] + 1e-4)
    if m.std() < 1e-4 or e.std() < 1e-4:
        return None
    best = -1.0
    max_lag = int(max_lag_s * fps)
    for lag in range(-max_lag, max_lag + 1):
        a = m[max(0, lag): n + min(0, lag)]
        b = e[max(0, -lag): n - max(0, lag)]
        if len(a) >= 8 and a.std() > 1e-6 and b.std() > 1e-6:
            best = max(best, float(np.corrcoef(a, b)[0, 1]))
    return best


def mouth_activity(faces: list[FaceFrame]) -> float:
    """Mean absolute frame-to-frame change of mouth opening (visual articulation energy)."""
    m = np.array([f.mouth_open for f in faces if f.found])
    return float(np.mean(np.abs(np.diff(m)))) if m.size > 2 else 0.0


def active_span(faces: list[FaceFrame], margin_s: float = 0.3, fps: float = 25.0) -> tuple[int, int]:
    """Visual voice-activity: [first, last) frame indices where the mouth is articulating."""
    m = np.array([f.mouth_open if f.found else np.nan for f in faces], dtype=np.float64)
    if np.isnan(m).all() or len(m) < 10:
        return 0, len(faces)
    m = np.nan_to_num(m, nan=float(np.nanmedian(m)))
    motion = np.abs(np.diff(m, prepend=m[0]))
    thr = max(np.percentile(motion, 60), 0.004)
    active = np.where(motion > thr)[0]
    if active.size == 0:
        return 0, len(faces)
    pad = int(margin_s * fps)
    return max(0, int(active[0]) - pad), min(len(faces), int(active[-1]) + pad + 1)


def degenerate(text: str) -> bool:
    """A lip-reading failure mode: one word looping ("wah wah wah wah ..."). Such output is not evidence."""
    toks = text.split()
    return len(toks) >= 5 and Counter(toks).most_common(1)[0][1] / len(toks) >= 0.5


def _logistic(x: float, mid: float, scale: float) -> float:
    return 1.0 / (1.0 + math.exp(-(x - mid) / scale))


def assess(words: list[Word], audio: np.ndarray, sr: int, faces: list[FaceFrame], hyps: list[Hypothesis],
           tics: list[TicInterval], t0: float, t1: float, profile_weights: dict[str, float] | None = None) -> Quality:
    q = Quality()
    q.asr_words = len(words)
    q.asr_conf = float(np.mean([w.confidence for w in words])) if words else 0.0
    q.snr_db, q.speech_rms = snr_estimate(audio, sr)
    q.face_frac = float(np.mean([f.found for f in faces])) if faces else 0.0
    q.tic_frac = tic_fraction(tics, t0, t1)
    if hyps:
        q.lip_conf = hyps[0].token_conf
        q.lip_margin = hyps[0].prob - (hyps[1].prob if len(hyps) > 1 else 0.0)
    q.mouth_activity = mouth_activity(faces)
    if faces and audio.size:
        q.av_sync = av_sync(np.array([f.mouth_open for f in faces]), audio, sr)

    # Speaking mode
    if not words and q.mouth_activity > 0.004:
        q.mode = "silent"
    elif q.snr_db < 10 and q.speech_rms > 0.02:
        q.mode = "noisy"
    else:
        q.mode = "voiced"

    sync = 0.5 if q.av_sync is None else min(1.0, max(0.0, q.av_sync / 0.4))
    q_audio = 0.0 if not words else q.asr_conf * _logistic(q.snr_db, 8.0, 3.0) * (0.5 + 0.5 * sync)
    q_lips = 0.0 if not hyps else q.face_frac * (1.0 - q.tic_frac) * (0.4 + 0.6 * q.lip_conf)
    if hyps and degenerate(hyps[0].text):
        q.lips_degenerate = True
        q_lips *= 0.1
    p = profile_weights or {"audio": 0.6, "lips": 0.4}
    a, lw = p.get("audio", 0.6) * q_audio, p.get("lips", 0.4) * q_lips
    if a + lw <= 1e-9:
        q.w_audio, q.w_lips = (0.5, 0.5)
    else:
        q.w_audio, q.w_lips = a / (a + lw), lw / (a + lw)
    return q
