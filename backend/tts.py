"""Streaming text-to-speech, mounted by the server at /tts.

    POST /tts/stream   {"text": "...", "voice": "alba" | "rowan" | "sana" | "idris" | "mira", "tone": "neutral" | ...}
    ->  raw PCM, signed 16-bit little-endian, mono, 24 kHz, streamed as it is generated

Routes, tried in order (each "provider:model"; override with TTS_MODELS):
  1. ElevenLabs Flash v2.5, then Turbo v2.5, through OpenRouter /audio/speech (OPENROUTER_API_KEY):
     natural voices, first audio in ~1.3 s, about $0.04 per 1000 characters. ElevenLabs takes no
     style instructions, so the tone sets the speaking pace (slower when apologetic, quicker when urgent).
  2. Gemini TTS directly (GEMINI_API_KEY), free tier: plain delivery (this API reads style directions
     in the text aloud and rejects system instructions). Gemini through OpenRouter ("openrouter:google/...")
     is supported too, with the tone as a delivery instruction.
When a route answers 429/402/5xx the next is tried, and the failing route is skipped for a while
(an hour for a daily limit, five minutes when out of credits, a minute otherwise). Without this the
frontend fell back to the browser's robotic voice whenever a quota ran out.

Finished clips are cached in memory and on disk (cache/tts/, git-ignored), keyed by provider voice,
tone and normalised text, so a repeated sentence plays at once and costs nothing. Pre-fill it with

    python -m backend.tts "Sentence one." "Sentence two." [--voice sana] [--tone warm]

The API keys stay on the server. The expressive IndexTTS voice on Modal (frontend/server/app.py) is
still preferred by the frontend whenever it is reachable.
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



def _openrouter_key() -> str:
    return os.environ.get("OPENROUTER_API_KEY") or SETTINGS.openrouter_api_key


def _default_routes() -> str:
    routes = []
    if _openrouter_key():
        routes += ["openrouter:elevenlabs/eleven-flash-v2.5", "openrouter:elevenlabs/eleven-turbo-v2.5"]
    routes += ["gemini:" + os.environ.get("TTS_MODEL", "gemini-3.8-flash-lite-tts"),
               "gemini:gemini-3.8-flash-tts", "gemini:gemini-2.5-flash-preview-tts"]
    return ",".join(routes)


MODELS = [m.strip() for m in os.environ.get("TTS_MODELS", _default_routes()).split(",") if m.strip()]
TONES = {  # delivery instruction per tone (Gemini through OpenRouter)
    "neutral": "Speak clearly and naturally, like a friendly, helpful metro ticket-counter assistant.",
    "warm": "Speak warmly and kindly, with a gentle smile in the voice.",
    "apologetic": "Speak apologetically and sympathetically, softly and sincerely.",
    "firm": "Speak firmly and calmly, clear and confident.",
    "urgent": "Speak with urgency: quickly, clearly and alert.",
}
TONE_SPEED = {"neutral": 1.0, "warm": 0.97, "apologetic": 0.92, "firm": 0.98, "urgent": 1.1}  # ElevenLabs
_OPENROUTER_SPEECH = "https://openrouter.ai/api/v1/audio/speech"
VOICES = {  # frontend voice id -> Gemini prebuilt voice (frontend/src/voice.ts)
    "alba": os.environ.get("TTS_VOICE_ALBA", "Kore"),
    "rowan": os.environ.get("TTS_VOICE_ROWAN", "Charon"),
    "sana": os.environ.get("TTS_VOICE_SANA", "Sulafat"),
    "idris": os.environ.get("TTS_VOICE_IDRIS", "Achird"),
    "mira": os.environ.get("TTS_VOICE_MIRA", "Aoede"),
}
ELEVENLABS_VOICES = {  # same five characters, ElevenLabs premade voices
    "alba": "alice", "rowan": "george", "sana": "matilda", "idris": "chris", "mira": "lily",
}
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
def family(route: str) -> str:
    return "elevenlabs" if "elevenlabs/" in route else "gemini"


def voice_name(fam: str, voice: str) -> str:
    table = ELEVENLABS_VOICES if fam == "elevenlabs" else VOICES
    return table.get(voice, table["alba"])


def cache_key(text: str, voice: str, tone: str = "neutral", fam: str = "gemini") -> str:
    """Same provider voice + tone + words (ignoring case and spacing) -> same clip."""
    norm = re.sub(r"\s+", " ", text.strip().lower())
    tone = tone if tone in TONES else "neutral"
    tag = "" if tone == "neutral" else f"{tone}|"  # neutral Gemini keeps the original key, so older clips stay valid
    prefix = "" if fam == "gemini" else f"{fam}:"
    return hashlib.sha1(f"{prefix}{voice_name(fam, voice)}|{tag}{norm}".encode()).hexdigest()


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
    low = detail.lower()
    if "per day" in low or "perday" in low:
        why, seconds = "daily limit", 3600
    elif "credit" in low or "billing" in low:
        why, seconds = "out of credits", 300  # re-checked soon, so topping up takes effect without a restart
    else:
        why, seconds = "short-term limit", 60
    _resting[model] = time.monotonic() + seconds
    log.warning("TTS route %s unavailable (%s); trying the next one", model, why)


async def _pcm_chunks(route: str, text: str, voice: str, tone: str = "neutral"):
    provider, _, model = route.partition(":") if ":" in route else ("gemini", "", route)
    if provider == "openrouter":
        async for chunk in _openrouter_chunks(route, model, text, voice, tone):
            yield chunk
        return
    async for chunk in _gemini_chunks(route, model, text, voice):
        yield chunk


async def _openrouter_chunks(route: str, model: str, text: str, voice: str, tone: str):
    body = {"model": model, "input": text, "voice": voice_name(family(route), voice), "response_format": "pcm"}
    if family(route) == "elevenlabs":
        body["speed"] = TONE_SPEED.get(tone, 1.0)
    else:
        body["instructions"] = TONES.get(tone, TONES["neutral"])
    async with _http().stream("POST", _OPENROUTER_SPEECH, json=body,
                              headers={"Authorization": f"Bearer {_openrouter_key()}"}) as resp:
        if resp.status_code != 200:
            detail = (await resp.aread()).decode(errors="replace").replace(_openrouter_key(), "[key]")
            _rest(route, detail if resp.status_code != 402 else "credit")
            raise Unavailable(f"{route}: HTTP {resp.status_code} {detail[:120]}")
        rate = re.search(r"rate=(\d+)", resp.headers.get("content-type", ""))
        if rate and int(rate.group(1)) != SAMPLE_RATE:  # the stream to the browser is fixed at 24 kHz
            raise Unavailable(f"{route}: {rate.group(1)} Hz audio")
        async for chunk in resp.aiter_bytes():
            if chunk:
                yield chunk


async def _gemini_chunks(route: str, model: str, text: str, voice: str):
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
                _rest(route, detail)
                raise Unavailable(f"{route}: HTTP {resp.status_code}")
            raise HTTPException(502, f"Gemini TTS HTTP {resp.status_code}: {detail[:200]}")
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            for part in json.loads(line[5:]).get("candidates", [{}])[0].get("content", {}).get("parts", []):
                data = part.get("inlineData", {}).get("data")
                if data:
                    yield base64.b64decode(data)


async def _open_stream(text: str, voice: str, tone: str = "neutral"):
    """(route, first chunk, rest) from the first route in the chain that answers."""
    errors = []
    for model in available_models():
        chunks = _pcm_chunks(model, text, voice, tone)
        try:
            return model, await anext(chunks), chunks
        except Unavailable as exc:
            errors.append(str(exc))
        except StopAsyncIteration:
            errors.append(f"{model}: no audio")
        except httpx.HTTPError as exc:
            errors.append(f"{model}: {type(exc).__name__}")
    raise HTTPException(502, "TTS unavailable: " + ("; ".join(errors) or "all models resting"))


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    voice: str = "alba"
    tone: str = "neutral"


async def _replay(pcm: bytes):
    step = SAMPLE_RATE  # 0.5 s of 16-bit audio per chunk
    for i in range(0, len(pcm), step):
        yield pcm[i:i + step]


def _response(body, source: str) -> StreamingResponse:
    return StreamingResponse(body, media_type=f"audio/L16; rate={SAMPLE_RATE}; channels=1",
                             headers={"Cache-Control": "no-store", "X-Sample-Rate": str(SAMPLE_RATE),
                                      "X-TTS-Source": source})


@router.post("/stream")
async def stream(req: SpeakRequest) -> StreamingResponse:
    if not (_api_key() or _openrouter_key()):
        raise HTTPException(503, "No key for TTS (set OPENROUTER_API_KEY or GEMINI_API_KEY)")
    text = req.text.strip()
    routes = available_models() or MODELS
    if (pcm := cache_get(cache_key(text, req.voice, req.tone, family(routes[0])))) is not None:
        return _response(_replay(pcm), "cache")

    # Wait for the first chunk before answering, so a failure is a proper HTTP error the
    # frontend can fall back from (not a 200 with an empty body).
    try:
        model, first, chunks = await _open_stream(text, req.voice, req.tone)
    except HTTPException:
        # Every route is down: the same sentence from another provider or tone beats the robotic voice.
        for fam in ("elevenlabs", "gemini"):
            for other in [req.tone, *TONES]:
                if (pcm := cache_get(cache_key(text, req.voice, other, fam))) is not None:
                    return _response(_replay(pcm), "cache")
        raise
    key = cache_key(text, req.voice, req.tone, family(model))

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
    if not (models := available_models()):
        return
    try:
        if models[0].startswith("openrouter:"):
            if _openrouter_key():
                await _http().get("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {_openrouter_key()}"})
        elif _api_key():
            model = models[0].partition(":")[2] or models[0]
            await _http().get(f"https://generativelanguage.googleapis.com/v1beta/models/{model}",
                              headers={"x-goog-api-key": _api_key()})
    except httpx.HTTPError as exc:
        log.debug("TTS keep-warm failed: %s", exc)


@router.get("/health")
async def health() -> dict:
    return {"models": MODELS, "available": available_models(), "configured": bool(_api_key() or _openrouter_key()),
            "voices": {"elevenlabs": ELEVENLABS_VOICES, "gemini": VOICES}, "cached_clips": len(_memory)}


async def _precache(lines: list[str], voice: str, tone: str) -> None:
    fam = family((available_models() or MODELS)[0])
    for text in lines:
        if cache_get(cache_key(text, voice, tone, fam)) is not None:
            print(f"  cached already  {text}")
            continue
        try:
            model, first, chunks = await _open_stream(text, voice, tone)
            pcm = first + b"".join([c async for c in chunks])
            cache_put(cache_key(text, voice, tone, family(model)), pcm)
            print(f"  {len(pcm) / 2 / SAMPLE_RATE:4.1f} s  {model:30s} {text}")
        except HTTPException as exc:
            print(f"  failed  {text}: {exc.detail}")


if __name__ == "__main__":
    import argparse
    import asyncio

    ap = argparse.ArgumentParser(description="Pre-fill the TTS cache so these sentences play instantly.")
    ap.add_argument("sentences", nargs="+")
    ap.add_argument("--voice", default="alba", choices=sorted(VOICES))
    ap.add_argument("--tone", default="neutral", choices=list(TONES))
    args = ap.parse_args()
    asyncio.run(_precache(args.sentences, args.voice, args.tone))
