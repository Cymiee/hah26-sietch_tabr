"""Streaming text-to-speech with Gemini TTS, mounted by the server at /tts.

    POST /tts/stream   {"text": "...", "voice": "alba" | "rowan"}
    ->  raw PCM, signed 16-bit little-endian, mono, 24 kHz, streamed as it is generated

Measured on the demo laptop (gemini-3.8-flash-lite-tts): first audio after ~0.7 s, versus
3-4 s when waiting for the complete clip, so the frontend plays the chunks as they arrive.

Staying natural under free-tier limits
  * Model chain. Each Gemini TTS model has its own quota. When one answers 429/503 the next is
    tried, and the exhausted model is skipped for a while (an hour for a daily limit, a minute
    otherwise). Without this the frontend fell back to the browser's robotic voice.
  * Audio cache. A completed clip is kept in memory and on disk (cache/tts/, git-ignored), keyed by
    voice + normalised text, so a repeated sentence plays at once and costs no quota.

The sentence is sent as plain text. Style directions in the text ("Say warmly: ...", "[warmly]")
were tested and are sometimes read aloud by these models, and they reject system instructions, so
tone is not passed here. The emotional voice is IndexTTS on Modal (frontend/server/app.py), which
the frontend prefers whenever it is reachable; this endpoint is the fast, always-available path.
The API key stays on the server.

    python -m backend.tts "Sentence one." "Sentence two."   # pre-fill the cache (e.g. demo lines)
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import time

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.config import ROOT, SETTINGS

log = logging.getLogger(__name__)
router = APIRouter(prefix="/tts", tags=["tts"])

MODELS = [m.strip() for m in os.environ.get(
    "TTS_MODELS", os.environ.get("TTS_MODEL", "gemini-3.8-flash-lite-tts")
    + ",gemini-3.8-flash-tts,gemini-2.5-flash-preview-tts").split(",") if m.strip()]
VOICES = {"alba": os.environ.get("TTS_VOICE_ALBA", "Kore"), "rowan": os.environ.get("TTS_VOICE_ROWAN", "Charon")}
SAMPLE_RATE = 24_000
CACHE_DIR = ROOT / "cache" / "tts"
_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent"
_client: httpx.AsyncClient | None = None
_resting: dict[str, float] = {}  # model -> monotonic time until which it is skipped
_memory: dict[str, bytes] = {}
_MEMORY_MAX = 200


class Unavailable(Exception):
    """The model is rate limited or overloaded; try the next one."""


def _api_key() -> str:
    """GEMINI_API_KEY, else TTS_API_KEY, else the fusion LLM key when that is a Gemini key."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("TTS_API_KEY") or ""
    if not key and "generativelanguage.googleapis.com" in SETTINGS.llm_base_url:
        key = SETTINGS.llm_api_key
    return key


def _http() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=5.0), limits=httpx.Limits(keepalive_expiry=120))
    return _client


# ------------------------------------------------------------------ cache
def cache_key(text: str, voice: str) -> str:
    """Same voice + same words (ignoring case and spacing) -> same clip."""
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha1(f"{VOICES.get(voice, VOICES['alba'])}|{norm}".encode()).hexdigest()


def cache_get(key: str) -> bytes | None:
    if key in _memory:
        return _memory[key]
    path = CACHE_DIR / f"{key}.pcm"
    if path.exists():
        _memory[key] = path.read_bytes()
        return _memory[key]
    return None


def cache_put(key: str, pcm: bytes) -> None:
    if len(pcm) < SAMPLE_RATE // 5:  # under 0.1 s: a broken clip, not worth keeping
        return
    if len(_memory) >= _MEMORY_MAX:
        _memory.pop(next(iter(_memory)))
    _memory[key] = pcm
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / f"{key}.pcm").write_bytes(pcm)
    except OSError as exc:
        log.debug("TTS cache write failed: %s", exc)


# ------------------------------------------------------------------ models
def available_models() -> list[str]:
    now = time.monotonic()
    return [m for m in MODELS if _resting.get(m, 0.0) <= now]


def _rest(model: str, detail: str) -> None:
    daily = "per day" in detail.lower() or "perday" in detail.lower()
    _resting[model] = time.monotonic() + (3600 if daily else 60)
    log.warning("TTS model %s unavailable (%s limit); trying the next one", model, "daily" if daily else "short-term")


async def _pcm_chunks(model: str, text: str, voice: str):
    body = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": VOICES.get(voice, VOICES["alba"])}}},
        },
    }
    async with _http().stream("POST", _URL.format(model=model), params={"alt": "sse"},
                              headers={"x-goog-api-key": _api_key()}, json=body) as resp:
        if resp.status_code != 200:
            detail = (await resp.aread()).decode(errors="replace").replace(_api_key(), "[key]")
            if resp.status_code in (429, 500, 503):
                _rest(model, detail)
                raise Unavailable(f"{model}: HTTP {resp.status_code}")
            raise HTTPException(502, f"Gemini TTS HTTP {resp.status_code}: {detail[:200]}")
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            for part in json.loads(line[5:]).get("candidates", [{}])[0].get("content", {}).get("parts", []):
                data = part.get("inlineData", {}).get("data")
                if data:
                    yield base64.b64decode(data)


async def _open_stream(text: str, voice: str):
    """(model, first chunk, rest) from the first model in the chain that answers."""
    errors = []
    for model in available_models():
        chunks = _pcm_chunks(model, text, voice)
        try:
            return model, await anext(chunks), chunks
        except Unavailable as exc:
            errors.append(str(exc))
        except StopAsyncIteration:
            errors.append(f"{model}: no audio")
        except httpx.HTTPError as exc:
            errors.append(f"{model}: {type(exc).__name__}")
    raise HTTPException(502, "Gemini TTS unavailable: " + ("; ".join(errors) or "all models resting"))


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=480)
    voice: str = "alba"


def _response(body, source: str) -> StreamingResponse:
    return StreamingResponse(body, media_type=f"audio/L16; rate={SAMPLE_RATE}; channels=1",
                             headers={"Cache-Control": "no-store", "X-Sample-Rate": str(SAMPLE_RATE),
                                      "X-TTS-Source": source})


@router.post("/stream")
async def stream(req: SpeakRequest) -> StreamingResponse:
    if not _api_key():
        raise HTTPException(503, "No Gemini key for TTS (set GEMINI_API_KEY or TTS_API_KEY)")
    text = req.text.strip()
    key = cache_key(text, req.voice)
    if (pcm := cache_get(key)) is not None:
        step = SAMPLE_RATE  # 0.5 s of 16-bit audio per chunk

        async def cached():
            for i in range(0, len(pcm), step):
                yield pcm[i:i + step]
        return _response(cached(), "cache")

    # Wait for the first chunk before answering, so a failure is a proper HTTP error the
    # frontend can fall back from (not a 200 with an empty body).
    model, first, chunks = await _open_stream(text, req.voice)

    async def body():
        parts = [first]
        yield first
        async for chunk in chunks:
            parts.append(chunk)
            yield chunk
        cache_put(key, b"".join(parts))  # only complete clips are cached

    return _response(body(), model)


async def keep_warm() -> None:
    """Open / refresh the TLS connection (model metadata request, no generation quota)."""
    if not _api_key() or not (models := available_models()):
        return
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{models[0]}"
        await _http().get(url, headers={"x-goog-api-key": _api_key()})
    except httpx.HTTPError as exc:
        log.debug("TTS keep-warm failed: %s", exc)


@router.get("/health")
async def health() -> dict:
    return {"provider": "gemini", "models": MODELS, "available": available_models(),
            "configured": bool(_api_key()), "voices": VOICES, "cached_clips": len(_memory)}


async def _precache(lines: list[str], voice: str) -> None:
    for text in lines:
        key = cache_key(text, voice)
        if cache_get(key) is not None:
            print(f"  cached already  {text}")
            continue
        try:
            model, first, chunks = await _open_stream(text, voice)
            pcm = first + b"".join([c async for c in chunks])
            cache_put(key, pcm)
            print(f"  {len(pcm) / 2 / SAMPLE_RATE:4.1f} s  {model:30s} {text}")
        except HTTPException as exc:
            print(f"  failed  {text}: {exc.detail}")


if __name__ == "__main__":
    import argparse
    import asyncio

    ap = argparse.ArgumentParser(description="Pre-fill the TTS cache so these sentences play instantly.")
    ap.add_argument("sentences", nargs="+")
    ap.add_argument("--voice", default="alba", choices=sorted(VOICES))
    args = ap.parse_args()
    asyncio.run(_precache(args.sentences, args.voice))
