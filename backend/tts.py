"""Streaming text-to-speech with Gemini TTS, mounted by the server at /tts.

    POST /tts/stream   {"text": "...", "voice": "alba" | "rowan"}
    ->  raw PCM, signed 16-bit little-endian, mono, 24 kHz, streamed as it is generated

Measured on the demo laptop (gemini-3.8-flash-lite-tts): first audio after ~0.7 s, versus
3-4 s when waiting for the complete clip, so the frontend plays the chunks as they arrive.

The sentence is sent as plain text. Style directions in the text ("Say warmly: ...", "[warmly]")
were tested and are sometimes read aloud by this model, and it rejects system instructions, so
tone is not passed here. The emotional voice is IndexTTS on Modal (frontend/server/app.py), which
the frontend prefers whenever it is reachable; this endpoint is the fast, always-available path.
The API key stays on the server.
"""

from __future__ import annotations

import base64
import json
import logging
import os

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.config import SETTINGS

log = logging.getLogger(__name__)
router = APIRouter(prefix="/tts", tags=["tts"])

MODEL = os.environ.get("TTS_MODEL", "gemini-3.8-flash-lite-tts")
VOICES = {"alba": os.environ.get("TTS_VOICE_ALBA", "Kore"), "rowan": os.environ.get("TTS_VOICE_ROWAN", "Charon")}
SAMPLE_RATE = 24_000
_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent"
_client: httpx.AsyncClient | None = None


def _api_key() -> str:
    """GEMINI_API_KEY, else TTS_API_KEY, else the fusion LLM key when that is a Gemini key."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("TTS_API_KEY") or ""
    if not key and "generativelanguage.googleapis.com" in SETTINGS.llm_base_url:
        key = SETTINGS.llm_api_key
    return key


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=480)
    voice: str = "alba"


async def _pcm_chunks(text: str, voice: str):
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=5.0), limits=httpx.Limits(keepalive_expiry=120))
    body = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": VOICES.get(voice, VOICES["alba"])}}},
        },
    }
    async with _client.stream("POST", _URL.format(model=MODEL), params={"alt": "sse"},
                              headers={"x-goog-api-key": _api_key()}, json=body) as resp:
        if resp.status_code != 200:
            detail = (await resp.aread()).decode(errors="replace").replace(_api_key(), "[key]")[:200]
            raise HTTPException(502, f"Gemini TTS HTTP {resp.status_code}: {detail}")
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            for part in json.loads(line[5:]).get("candidates", [{}])[0].get("content", {}).get("parts", []):
                data = part.get("inlineData", {}).get("data")
                if data:
                    yield base64.b64decode(data)


@router.post("/stream")
async def stream(req: SpeakRequest) -> StreamingResponse:
    if not _api_key():
        raise HTTPException(503, "No Gemini key for TTS (set GEMINI_API_KEY or TTS_API_KEY)")
    chunks = _pcm_chunks(req.text.strip(), req.voice)
    # Wait for the first chunk before answering, so a failure is a proper HTTP error the
    # frontend can fall back from (not a 200 with an empty body).
    try:
        first = await anext(chunks)
    except StopAsyncIteration:
        raise HTTPException(502, "Gemini TTS returned no audio") from None
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Gemini TTS unreachable: {type(exc).__name__}") from exc

    async def body():
        yield first
        async for chunk in chunks:
            yield chunk

    return StreamingResponse(body(), media_type=f"audio/L16; rate={SAMPLE_RATE}; channels=1",
                             headers={"Cache-Control": "no-store", "X-Sample-Rate": str(SAMPLE_RATE)})


async def keep_warm() -> None:
    """Open / refresh the TLS connection (model list request, no generation quota)."""
    global _client
    if not _api_key():
        return
    if _client is None:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=5.0), limits=httpx.Limits(keepalive_expiry=120))
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}"
        await _client.get(url, headers={"x-goog-api-key": _api_key()})
    except httpx.HTTPError as exc:
        log.debug("TTS keep-warm failed: %s", exc)


@router.get("/health")
async def health() -> dict:
    return {"provider": "gemini", "model": MODEL, "configured": bool(_api_key()), "voices": VOICES}
