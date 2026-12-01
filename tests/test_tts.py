"""TTS: model chain past rate-limited models, and the clip cache (no network)."""

import asyncio

import pytest

from backend import tts


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(tts, "_memory", {})
    monkeypatch.setattr(tts, "_resting", {})
    monkeypatch.setattr(tts, "MODELS", ["lite", "flash", "old"])


def test_cache_key_ignores_case_and_spacing_but_not_voice():
    assert tts.cache_key("Have a safe journey.", "alba") == tts.cache_key("  have a  SAFE journey. ", "alba")
    assert tts.cache_key("Have a safe journey.", "alba") != tts.cache_key("Have a safe journey.", "rowan")


def test_tone_changes_the_clip():
    assert tts.cache_key("Sorry for the delay.", "alba", "apologetic") != tts.cache_key("Sorry for the delay.", "alba")
    assert tts.cache_key("Sorry for the delay.", "alba", "made-up") == tts.cache_key("Sorry for the delay.", "alba")


def test_providers_cache_separately():
    assert tts.cache_key("Have a safe journey.", "alba", fam="elevenlabs") != tts.cache_key("Have a safe journey.", "alba")
    assert tts.family("openrouter:elevenlabs/eleven-flash-v2.5") == "elevenlabs"
    assert tts.family("gemini:gemini-3.8-flash-tts") == tts.family("openrouter:google/gemini-3.8-flash-tts") == "gemini"


def test_cache_round_trip_survives_memory_loss():
    pcm = b"\x01\x00" * tts.SAMPLE_RATE
    tts.cache_put("k", pcm)
    tts._memory.clear()
    assert tts.cache_get("k") == pcm


def test_tiny_clip_is_not_cached():
    tts.cache_put("k", b"\x00\x00" * 10)
    assert tts.cache_get("k") is None


def test_rate_limited_model_is_skipped(monkeypatch):
    calls = []

    async def fake(model, text, voice, tone="neutral"):
        calls.append(model)
        if model == "lite":
            tts._rest(model, "Generate content requests per day limit exceeded")
            raise tts.Unavailable(model)
        yield b"\x00\x00" * 100

    monkeypatch.setattr(tts, "_pcm_chunks", fake)
    model, first, _ = asyncio.run(tts._open_stream("hello", "alba"))
    assert model == "flash" and first
    assert tts.available_models() == ["flash", "old"]  # the daily-limited model rests
    asyncio.run(tts._open_stream("hello", "alba"))
    assert calls == ["lite", "flash", "flash"]
