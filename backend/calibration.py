"""Two-minute personal calibration (10 sentences read aloud).

For each prompted sentence the employee holds push-to-talk and reads it. Then:

* per-pathway word error rate against the known text: audio-only (ASR) and
  lips-only (lip-reader top-1). The more accurate pathway gets more weight:
  ``acc = max(0.05, 1 - WER)``, ``w_audio = acc_audio / (acc_audio + acc_lips)``.
  For someone whose voice is hard for ASR (dysarthria), this automatically
  shifts trust towards the lips - and vice versa.
* the motor-tic detector baseline (robust per-channel speed statistics)
  is fitted on the full-rate face track recorded while they spoke, so their
  normal expressive movement is never flagged as a tic.

Results are saved to ``profiles/<name>.json``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import jiwer

from backend.config import SETTINGS
from backend.profile import Profile
from backend.schema import FaceFrame, Hypothesis, Word
from backend.textnorm import normalize
from backend.tics import fit_baseline


def load_sentences() -> list[str]:
    path = SETTINGS.data_dir / "calibration_sentences.txt"
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref), normalize(hyp)
    if not r:
        return 0.0 if not h else 1.0
    return float(jiwer.wer(r, h if h else "<empty>"))


@dataclass
class Session:
    sentences: list[str]
    index: int = 0
    audio_hyps: list[str] = field(default_factory=list)
    lip_hyps: list[str] = field(default_factory=list)
    face_tracks: list[list[FaceFrame]] = field(default_factory=list)
    last_text: str = ""

    @property
    def done(self) -> bool:
        return self.index >= len(self.sentences)

    @property
    def current_text(self) -> str:
        return self.sentences[self.index] if not self.done else ""

    def prompt(self) -> dict:
        return {"type": "calib_prompt", "index": self.index + 1, "total": len(self.sentences), "text": self.current_text}

    def add(self, asr_words: list[Word], hyps: list[Hypothesis], faces: list[FaceFrame]) -> None:
        self.last_text = self.current_text
        self.audio_hyps.append(" ".join(w.text for w in asr_words))
        self.lip_hyps.append(hyps[0].text if hyps else "")
        self.face_tracks.append(faces)
        self.index += 1

    def finish(self, profile: Profile) -> dict:
        refs = self.sentences[: len(self.audio_hyps)]
        audio_wer = sum(wer(r, h) for r, h in zip(refs, self.audio_hyps)) / max(1, len(refs))
        observed = [(r, h) for r, h in zip(refs, self.lip_hyps) if h]
        lips_wer = sum(wer(r, h) for r, h in observed) / len(observed) if observed else None
        # A pathway is only re-weighted if it was actually observed: no face in view (wrong camera,
        # employee out of frame) says nothing about how readable their lips are.
        if lips_wer is not None and len(observed) >= len(refs) / 2:
            acc_a, acc_l = max(0.05, 1 - audio_wer), max(0.05, 1 - lips_wer)
            profile.weights = {"audio": round(acc_a / (acc_a + acc_l), 2), "lips": round(acc_l / (acc_a + acc_l), 2)}
        tracks = [t for t in self.face_tracks if t and sum(f.found for f in t) >= 10]
        if tracks:
            profile.baseline = fit_baseline(tracks).to_dict()
        profile.calibration = {
            "date": time.strftime("%Y-%m-%d %H:%M"),
            "sentences": len(refs),
            "lip_clips_observed": len(observed),
            "audio_wer": round(audio_wer, 3),
            "lips_wer": None if lips_wer is None else round(lips_wer, 3),
        }
        return {"audio_wer": round(audio_wer, 3), "lips_wer": None if lips_wer is None else round(lips_wer, 3),
                "lip_clips_observed": len(observed)}
