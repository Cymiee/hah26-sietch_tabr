"""Central configuration.

Values come from environment variables (loaded from ``.env`` at the repo root)
with sensible defaults, so every module reads one ``SETTINGS`` object instead of
calling ``os.environ`` directly. Secrets are never logged: ``Settings.redacted()``
is what gets printed or written to disk.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
# override=True: the project's .env wins over variables already in the environment. Editors (e.g. the VS Code
# Python extension) copy .env into a terminal when it opens; a later edit of .env must not be shadowed by that
# stale copy (this happened: CAMERA_INDEX=0 from an old .env selected the wrong camera).
load_dotenv(ROOT / ".env", override=True)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    return float(raw) if raw else default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_SECRET_FIELDS = {"assemblyai_api_key", "openrouter_api_key", "llm_api_key"}


@dataclass(frozen=True)
class Settings:
    # ---- paths -------------------------------------------------------------
    root: Path = ROOT
    data_dir: Path = ROOT / "data"
    profiles_dir: Path = ROOT / "profiles"
    utterances_dir: Path = ROOT / "utterances"
    results_dir: Path = ROOT / "eval" / "results"
    models_dir: Path = ROOT / "models"
    chaplin_dir: Path = ROOT / "third_party" / "chaplin"

    # ---- capture -----------------------------------------------------------
    camera_index: int = -1  # -1 = auto (see capture.Camera.run)
    camera_name: str = ""  # macOS: open the camera whose name contains this, e.g. "FaceTime" (via ffmpeg)
    camera_width: int = 640
    camera_height: int = 480
    employee_mic: str = ""  # device index or name substring; "" = system default
    customer_mic: str = ""  # "" = disabled unless set
    sample_rate: int = 16_000  # AssemblyAI pcm_s16le at 16 kHz
    audio_block_ms: int = 50  # AssemblyAI accepts 50-1000 ms chunks
    max_utterance_s: float = 120.0  # safety cap only: a turn lasts until push-to-talk ends
    lip_max_s: float = 15.0  # longer turns are voice-only (raw video for lip reading is kept for ~24 s)
    video_fps: float = 25.0  # Auto-AVSR / LRS3 models are trained on 25 fps video

    # ---- lip reading (Auto-AVSR VSR via Chaplin) ----------------------------
    vsr_device: str = "auto"  # auto | cpu | mps | cuda
    vsr_beam_size: int = 5
    vsr_nbest: int = 5
    vsr_lm_weight: float = 0.0  # RNN-LM off by default: +0.37 s; the fusion LLM does LM correction
    vsr_ctc_weight: float = 0.1

    # ---- speech recognition --------------------------------------------------
    assemblyai_api_key: str = ""
    openrouter_api_key: str = ""
    openrouter_asr_model: str = "assemblyai/universal-3-6-pro"
    openrouter_asr_timeout_s: float = 6.0
    # Employee speech recognition: "auto" | "streaming" | "openrouter". auto = AssemblyAI streaming when its key
    # is set (the turn is finalised ~0.25 s after release), else OpenRouter, which uploads and transcribes the
    # whole clip only after release (on the critical path).
    asr_mode: str = "auto"
    asr_finalize_timeout_s: float = 0.8
    customer_context_ttl_s: float = 30.0

    # ---- fusion LLM ----------------------------------------------------------
    llm_provider: str = "openai_compat"
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_api_key: str = ""
    llm_fallback_models: tuple[str, ...] = ()  # same provider; tried on 429 / 503 (rate limit, overload)
    llm_timeout_s: float = 2.0
    llm_max_tokens: int = 160

    # ---- decision layer ------------------------------------------------------
    auto_speak_threshold: float = 0.7
    snap_enabled: bool = True
    snap_threshold: float = 88.0
    default_profile: str = "default"

    # ---- server --------------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8000
    live_hz: float = 10.0

    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> Settings:
        openrouter_key = _env("OPENROUTER_API_KEY")
        llm_provider = _env("LLM_PROVIDER") or cls.llm_provider
        llm_base_url = _env("LLM_BASE_URL") or (OPENROUTER_BASE_URL if openrouter_key else cls.llm_base_url)
        use_openrouter_fusion = llm_provider == "openai_compat" and llm_base_url.rstrip("/") == OPENROUTER_BASE_URL
        return cls(
            camera_index=-1 if _env("CAMERA_INDEX").lower() in ("", "auto") else _env_int("CAMERA_INDEX", -1),
            camera_name=_env("CAMERA_NAME"),
            camera_width=_env_int("CAMERA_WIDTH", 640),
            camera_height=_env_int("CAMERA_HEIGHT", 480),
            employee_mic=_env("EMPLOYEE_MIC"),
            customer_mic=_env("CUSTOMER_MIC"),
            max_utterance_s=_env_float("MAX_UTTERANCE_S", cls.max_utterance_s),
            lip_max_s=_env_float("LIP_MAX_S", cls.lip_max_s),
            vsr_device=_env("VSR_DEVICE", "auto"),
            vsr_beam_size=_env_int("VSR_BEAM_SIZE", 5),
            vsr_nbest=_env_int("VSR_NBEST", 5),
            assemblyai_api_key=_env("ASSEMBLYAI_API_KEY"),
            openrouter_api_key=openrouter_key,
            openrouter_asr_model=_env("OPENROUTER_ASR_MODEL") or cls.openrouter_asr_model,
            openrouter_asr_timeout_s=_env_float("OPENROUTER_ASR_TIMEOUT_S", cls.openrouter_asr_timeout_s),
            asr_mode=(_env("ASR_MODE") or "auto").lower(),
            llm_provider=llm_provider,
            llm_base_url=llm_base_url,
            llm_model=_env("LLM_MODEL") or (f"google/{cls.llm_model}" if use_openrouter_fusion else cls.llm_model),
            llm_api_key=_env("LLM_API_KEY") or (openrouter_key if use_openrouter_fusion else ""),
            llm_fallback_models=tuple(m.strip() for m in _env("LLM_FALLBACK_MODELS").split(",") if m.strip()),
            llm_timeout_s=_env_float("LLM_TIMEOUT_S", 3.5 if use_openrouter_fusion else cls.llm_timeout_s),
            auto_speak_threshold=_env_float("AUTO_SPEAK_THRESHOLD", 0.7),
            snap_enabled=_env_bool("SNAP_ENABLED", True),
            snap_threshold=_env_float("SNAP_THRESHOLD", 88.0),
            default_profile=_env("PROFILE", "default"),
            host=_env("HOST", "127.0.0.1"),
            port=_env_int("PORT", 8000),
        )

    # Model files (downloaded by scripts/download_models.py, never committed)
    @property
    def vsr_model_path(self) -> Path:
        return self.models_dir / "vsr" / "LRS3_V_WER19.1" / "model.pth"

    @property
    def vsr_model_conf(self) -> Path:
        return self.models_dir / "vsr" / "LRS3_V_WER19.1" / "model.json"

    @property
    def lm_model_path(self) -> Path:
        return self.models_dir / "lm" / "lm_en_subword" / "model.pth"

    @property
    def lm_model_conf(self) -> Path:
        return self.models_dir / "lm" / "lm_en_subword" / "model.json"

    @property
    def face_model_path(self) -> Path:
        return self.models_dir / "mediapipe" / "face_landmarker.task"

    @property
    def employee_asr(self) -> str:
        """Which employee speech-recognition path the engine uses: "streaming" or "openrouter"."""
        if self.asr_mode == "openrouter" and self.openrouter_api_key:
            return "openrouter"
        if self.asr_mode == "streaming" or self.assemblyai_api_key or not self.openrouter_api_key:
            return "streaming"
        return "openrouter"

    def redacted(self) -> dict:
        """Settings as a JSON-safe dict with secrets masked."""
        out = {}
        for key, value in asdict(self).items():
            if key in _SECRET_FIELDS:
                out[key] = "set" if value else "missing"
            elif isinstance(value, Path):
                out[key] = str(value.relative_to(ROOT)) if value.is_relative_to(ROOT) else str(value)
            else:
                out[key] = value
        return out


SETTINGS = Settings.from_env()
