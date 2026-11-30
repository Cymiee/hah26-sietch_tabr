"""Plain data types shared across the pipeline.

Kept dependency-free (stdlib + numpy) so pure modules such as ``cleanup``,
``tics`` and ``align`` can be unit-tested without cameras, models or keys.
All times are seconds on the ``time.monotonic()`` clock unless stated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np

Source = Literal["audio", "lips", "both", "bank", "fallback"]


@dataclass
class Word:
    """One recognised word with its time span and recogniser confidence."""

    text: str
    start: float | None = None
    end: float | None = None
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Hypothesis:
    """One n-best entry from the lip reader.

    ``score`` is the raw beam-search log score; ``prob`` is the share of
    probability mass within the n-best list (softmax over scores), and
    ``token_conf`` is exp(mean per-token log-prob), an absolute 0-1 confidence.
    """

    text: str
    score: float
    prob: float = 0.0
    token_conf: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TicInterval:
    t0: float
    t1: float
    severity: float
    source: Literal["head", "face"]

    def overlaps(self, start: float | None, end: float | None, pad: float = 0.0) -> bool:
        if start is None or end is None:
            return False
        return start < self.t1 + pad and end > self.t0 - pad

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FaceFrame:
    """Per-frame output of the face tracker."""

    t: float
    found: bool
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    blendshapes: dict[str, float] = field(default_factory=dict)
    # 4 stable points in pixels (right eye, left eye, nose base, mouth centre),
    # matching the Auto-AVSR mean-face reference used for mouth cropping.
    keypoints: np.ndarray | None = None
    overlay: dict | None = None
    # Lip aperture normalised by inter-ocular distance (for AV sync / visual VAD).
    mouth_open: float = 0.0


@dataclass
class Utterance:
    """Everything captured between push-to-talk down and up."""

    id: int
    t0: float
    t1: float
    frames: list[np.ndarray]  # BGR frames resampled to 25 fps
    frame_times: list[float]
    faces: list[FaceFrame]  # aligned 1:1 with frames
    audio: np.ndarray  # int16 mono, employee mic, 16 kHz
    sample_rate: int = 16_000
    wall_t1_ms: int = 0  # epoch ms of ptt_up (for end-to-end latency vs. frontend)

    @property
    def duration(self) -> float:
        return max(0.0, self.t1 - self.t0)
