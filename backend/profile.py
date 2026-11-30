"""Employee profile: personal settings + calibrated parameters (profiles/<name>.json)."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

from backend.cleanup import parse_lexicon
from backend.config import SETTINGS
from backend.tics import Baseline

log = logging.getLogger(__name__)


@dataclass
class Profile:
    name: str = "default"
    # Set by the employee (frontend "profile" message)
    lexicon: list[dict] = field(default_factory=list)  # [{"word": "hey", "mode": "always" | "tic_only"}]
    stutter_filter: bool = False  # off by default: changing someone's speech is their choice
    tic_sensitivity: float = 4.0  # k in the tic detector (higher = fewer detections)
    voice: str = ""
    tone: str = "professional"
    auto_speak_threshold: float = SETTINGS.auto_speak_threshold
    # Set by calibration
    weights: dict[str, float] = field(default_factory=lambda: {"audio": 0.6, "lips": 0.4})
    baseline: dict = field(default_factory=dict)  # tic-detector speed baseline
    calibration: dict = field(default_factory=dict)  # measured per-pathway WER etc.

    @property
    def tic_baseline(self) -> Baseline:
        return Baseline.from_dict(self.baseline)

    def update_from_frontend(self, data: dict) -> None:
        """Apply a websocket ``profile`` message; unknown keys are ignored."""
        if "lexicon" in data:
            parse_lexicon(data["lexicon"])  # validates modes, raises on bad input
            self.lexicon = [{"word": str(e.get("word", "")), "mode": e.get("mode", "always")} for e in data["lexicon"]]
        if "stutter_filter" in data:
            self.stutter_filter = bool(data["stutter_filter"])
        if "tic_sensitivity" in data:
            self.tic_sensitivity = min(12.0, max(1.5, float(data["tic_sensitivity"])))
        for key in ("voice", "tone"):
            if key in data:
                setattr(self, key, str(data[key]))
        if "auto_speak_threshold" in data:
            self.auto_speak_threshold = min(1.0, max(0.0, float(data["auto_speak_threshold"])))

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, directory: Path = SETTINGS.profiles_dir) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, name: str = SETTINGS.default_profile, directory: Path = SETTINGS.profiles_dir) -> "Profile":
        path = directory / f"{name}.json"
        if not path.exists():
            return cls(name=name)
        data = json.loads(path.read_text())
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)
