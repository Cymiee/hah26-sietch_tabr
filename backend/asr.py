"""AssemblyAI streaming speech recognition (v3 Universal-Streaming API), two sessions.

Verified against the current docs (Nov 2026): endpoint ``wss://streaming.assemblyai.com/v3/ws``,
``Authorization: <key>`` header, binary 16 kHz pcm_s16le chunks of 20-1000 ms,
``{"type": "ForceEndpoint"}`` ends a turn immediately, word times are ms from
the start of the audio stream.

* **Employee session** - ``mode=manual`` on ``assemblyai-stt-3-7-realtime-agent``:
  turns end *only* when we send ForceEndpoint at push-to-talk release, so there
  is no silence-detection wait and no turn split mid-sentence. Audio is sent
  only while the key is held (+250 ms pre-roll). ``voice_focus=near-field``
  suppresses background voices on the headset mic; ``keyterms_prompt`` biases
  recognition towards station names and fare terms.
* **Customer session** - automatic turn detection on the counter mic; the last
  finished turn within 30 s becomes the fusion context. Turns that overlap the
  employee's push-to-talk or the TTS playback, or that repeat the last spoken
  sentence (speaker echo), are ignored. The employee's last spoken sentence is
  pushed as ``agent_context`` so follow-up questions are recognised in context.

Both sessions reconnect automatically with backoff.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import time
import urllib.parse
import wave
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx
from rapidfuzz import fuzz

from backend.config import OPENROUTER_BASE_URL, SETTINGS
from backend.schema import Word

log = logging.getLogger(__name__)

URL = "wss://streaming.assemblyai.com/v3/ws"
MODEL = "assemblyai-stt-3-7-realtime-agent"
DOMAIN_PROMPT = ("A Dubai Metro ticket counter. Staff and customers talk about Nol cards, top-ups, balances in "
                 "dirhams, fare zones, platforms, the Red Line and Green Line, stations, transfers and timings.")


@dataclass
class _Segment:
    stream_ms: float  # position in the audio stream where this segment starts
    wall_t: float  # monotonic time of the first sample


@dataclass
class Turn:
    order: int
    transcript: str
    words: list[Word]
    end_of_turn: bool
    received_at: float = field(default_factory=time.monotonic)


class OpenRouterTranscriber:
    """Transcribe one push-to-talk WAV and map word times to the capture clock."""

    def __init__(self) -> None:
        self.model = SETTINGS.openrouter_asr_model
        self.last_error: str | None = None
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {SETTINGS.openrouter_api_key}"},
            timeout=SETTINGS.openrouter_asr_timeout_s,
        )

    async def transcribe(self, pcm: bytes, sample_rate: int, t0: float) -> Turn | None:
        if not pcm:
            return None
        audio = io.BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        try:
            payload = {
                "model": self.model,
                "input_audio": {"data": base64.b64encode(audio.getvalue()).decode("ascii"), "format": "wav"},
                "language": "en",
                "response_format": "verbose_json",
                "timestamp_granularities": ["word"],
            }
            response = await self.client.post(f"{OPENROUTER_BASE_URL}/audio/transcriptions", json=payload)
            response.raise_for_status()
            data = response.json()
            text = data["text"].strip()
            words = [
                Word(
                    text=word["word"],
                    start=t0 + float(word["start"]),
                    end=t0 + float(word["end"]),
                    confidence=float(word.get("confidence", 1.0)),
                )
                for word in (data.get("words") or [])
                if word.get("word")
            ]
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            self.last_error = (
                f"HTTP {exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
            )
            log.warning("OpenRouter speech recognition failed: %s", self.last_error)
            return None
        self.last_error = None
        return Turn(order=0, transcript=text, words=words or [Word(token) for token in text.split()], end_of_turn=True)

    async def close(self) -> None:
        await self.client.aclose()


class StreamingSession:
    """One persistent AssemblyAI websocket with auto-reconnect and a stream->wall-clock map."""

    def __init__(self, name: str, params: dict[str, str], on_turn: Callable[[Turn], Awaitable[None] | None] | None = None,
                 api_key: str | None = None, sample_rate: int = SETTINGS.sample_rate) -> None:
        self.name = name
        self.params = {"sample_rate": str(sample_rate), "encoding": "pcm_s16le", "speech_model": MODEL, **params}
        self.api_key = api_key if api_key is not None else SETTINGS.assemblyai_api_key
        self.sample_rate = sample_rate
        self.on_turn = on_turn
        self.connected = False
        self.session_id: str | None = None
        self.server_config: dict = {}
        self.last_error: str | None = None
        self.latest_turn: Turn | None = None
        self._queue: asyncio.Queue[tuple[bytes, float] | None] = asyncio.Queue(maxsize=400)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ws = None
        self._task: asyncio.Task | None = None
        self._closing = False
        self._eot_waiters: list[asyncio.Future] = []
        self._segments: list[_Segment] = []
        self._sent_ms = 0.0
        self._last_wall_end: float | None = None

    # ------------------------------------------------------------------ lifecycle
    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def start(self) -> None:
        if not self.enabled:
            self.last_error = "ASSEMBLYAI_API_KEY missing"
            log.warning("%s ASR disabled: %s", self.name, self.last_error)
            return
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.create_task(self._run(), name=f"asr-{self.name}")

    async def _run(self) -> None:
        from websockets.asyncio.client import connect

        backoff = 0.5
        while not self._closing:
            url = f"{URL}?{urllib.parse.urlencode(self.params)}"
            try:
                async with connect(url, additional_headers={"Authorization": self.api_key}, open_timeout=5,
                                   max_size=2**22) as ws:
                    self._ws = ws
                    self._reset_timeline()
                    sender = asyncio.create_task(self._send_loop(ws))
                    try:
                        await self._recv_loop(ws)
                    finally:
                        sender.cancel()
                        self.connected = False
                        self._ws = None
                backoff = 0.5
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.connected = False
                self.last_error = f"{type(exc).__name__}: {exc}"
                log.warning("%s ASR connection error: %s (retry in %.1fs)", self.name, self.last_error, backoff)
            if not self._closing:
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 5.0)

    async def _recv_loop(self, ws) -> None:
        async for raw in ws:
            if isinstance(raw, bytes):
                continue
            msg = json.loads(raw)
            kind = msg.get("type")
            if kind == "Begin":
                self.connected = True
                self.session_id = msg.get("id")
                self.server_config = msg.get("configuration", {}) or {}
                log.info("%s ASR session %s model=%s mode=%s", self.name, self.session_id,
                         self.server_config.get("model"), self.server_config.get("mode"))
            elif kind == "Turn":
                turn = Turn(order=int(msg.get("turn_order", 0)), transcript=msg.get("transcript", "") or "",
                            words=self._words(msg.get("words") or []), end_of_turn=bool(msg.get("end_of_turn")))
                self.latest_turn = turn
                if getattr(self, "on_update", None) is not None:
                    self.on_update(turn)
                if turn.end_of_turn:
                    for fut in self._eot_waiters:
                        if not fut.done():
                            fut.set_result(turn)
                    self._eot_waiters.clear()
                    if self.on_turn is not None:
                        res = self.on_turn(turn)
                        if asyncio.iscoroutine(res):
                            asyncio.create_task(res)
            elif kind == "Error":
                self.last_error = f"{msg.get('error_code')}: {msg.get('error')}"
                log.error("%s ASR error %s", self.name, self.last_error)
            elif kind == "Termination":
                break

    async def _send_loop(self, ws) -> None:
        while True:
            item = await self._queue.get()
            if item is None:
                continue
            pcm, wall_t = item
            ms = len(pcm) / 2 / self.sample_rate * 1000
            # start a new timeline segment when there is a gap in what we send
            if self._last_wall_end is None or abs(wall_t - self._last_wall_end) > 0.03:
                self._segments.append(_Segment(stream_ms=self._sent_ms, wall_t=wall_t))
            await ws.send(pcm)
            self._sent_ms += ms
            self._last_wall_end = wall_t + ms / 1000

    def _reset_timeline(self) -> None:
        self._segments.clear()
        self._sent_ms = 0.0
        self._last_wall_end = None

    def _locate(self, stream_ms: float) -> tuple[float | None, int]:
        """Stream position -> (monotonic wall time, index of the sent-audio segment)."""
        idx = -1
        for i, seg in enumerate(self._segments):
            if seg.stream_ms <= stream_ms:
                idx = i
            else:
                break
        if idx < 0:
            return None, -1
        seg = self._segments[idx]
        return seg.wall_t + (stream_ms - seg.stream_ms) / 1000, idx

    def _words(self, raw_words: list[dict]) -> list[Word]:
        out = []
        for w in raw_words:
            if not w.get("text"):
                continue
            start, s_idx = self._locate(float(w.get("start", 0)))
            end, e_idx = self._locate(float(w.get("end", 0)))
            # The first word of a turn can be stamped from the end of the previous turn, i.e. across a
            # push-to-talk gap; clamp it to the start of the audio segment it actually ends in.
            if end is not None and e_idx >= 0 and s_idx != e_idx:
                start = self._segments[e_idx].wall_t
            out.append(Word(text=w["text"], start=start, end=end, confidence=float(w.get("confidence", 1.0))))
        return out

    # ------------------------------------------------------------------ audio in
    def push(self, pcm: bytes, wall_t: float) -> None:
        """Thread-safe: called from the sounddevice callback thread."""
        if self._loop is None or not self.enabled or not pcm:
            return
        min_bytes = int(self.sample_rate * 0.02) * 2  # the API closes the session on chunks < 20 ms
        if len(pcm) < min_bytes:
            pcm = pcm + b"\x00" * (min_bytes - len(pcm))

        def _put() -> None:
            if self._queue.full():
                self._queue.get_nowait()  # drop oldest rather than block the audio thread
            self._queue.put_nowait((pcm, wall_t))

        self._loop.call_soon_threadsafe(_put)

    def push_chunks(self, pcm: bytes, wall_t: float, chunk_ms: int = 100) -> None:
        """Push a long buffer (e.g. pre-roll) as 20-1000 ms chunks."""
        step = int(self.sample_rate * chunk_ms / 1000) * 2
        for i in range(0, len(pcm), step):
            self.push(pcm[i : i + step], wall_t + i / 2 / self.sample_rate)

    # --------------------------------------------------------------- control msgs
    async def _send_json(self, payload: dict) -> bool:
        ws = self._ws
        if ws is None:
            return False
        try:
            await ws.send(json.dumps(payload))
            return True
        except Exception as exc:
            self.last_error = f"send failed: {exc}"
            return False

    async def force_endpoint(self, timeout: float = SETTINGS.asr_finalize_timeout_s) -> Turn | None:
        """End the current turn now and wait for its final transcript.

        Waits for queued audio to be sent first. On timeout, returns the latest
        partial turn (better than nothing) or None.
        """
        if not self.connected:
            return None
        deadline = time.monotonic() + timeout
        while not self._queue.empty() and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._eot_waiters.append(fut)
        if not await self._send_json({"type": "ForceEndpoint"}):
            return None
        try:
            return await asyncio.wait_for(fut, max(0.05, deadline - time.monotonic()))
        except TimeoutError:
            log.warning("%s ASR finalise timed out; using latest partial", self.name)
            return self.latest_turn

    async def update(self, **config) -> bool:
        return await self._send_json({"type": "UpdateConfiguration", **config})

    async def close(self) -> None:
        self._closing = True
        await self._send_json({"type": "Terminate"})
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, 1.5)
            except (TimeoutError, asyncio.CancelledError, Exception):
                self._task.cancel()


def employee_params(keyterms: list[str]) -> dict[str, str]:
    return {
        "mode": "manual",
        "voice_focus": "near-field",
        "keyterms_prompt": json.dumps(keyterms),
        "prompt": DOMAIN_PROMPT,
        "language_codes": json.dumps(["en"]),
    }


def customer_params(keyterms: list[str]) -> dict[str, str]:
    return {
        "mode": "balanced",
        "keyterms_prompt": json.dumps(keyterms),
        "prompt": DOMAIN_PROMPT,
        "language_codes": json.dumps(["en"]),
    }


class CustomerContext:
    """Keeps the customer's last question, with overlap and echo rejection."""

    def __init__(self, ttl_s: float = SETTINGS.customer_context_ttl_s) -> None:
        self.ttl_s = ttl_s
        self.text = ""
        self.t = 0.0
        self._blocked: list[tuple[float, float]] = []  # employee PTT / TTS playback windows
        self._spoken: list[str] = []

    def block(self, t0: float, t1: float) -> None:
        self._blocked.append((t0, t1))
        self._blocked = self._blocked[-20:]

    def spoke(self, sentence: str) -> None:
        self._spoken = (self._spoken + [sentence])[-5:]

    def accept(self, turn: Turn) -> bool:
        text = turn.transcript.strip()
        if len(text.split()) < 2:
            return False
        times = [w.start for w in turn.words if w.start is not None] + [w.end for w in turn.words if w.end is not None]
        if times:
            a, b = min(times), max(times)
            overlap = sum(max(0.0, min(b, y) - max(a, x)) for x, y in self._blocked)
            if overlap > 0.5 * max(b - a, 1e-3):
                return False  # mostly the employee or our own speaker
        if any(fuzz.token_set_ratio(text.lower(), s.lower()) >= 80 for s in self._spoken):
            return False  # echo of the TTS output
        self.text, self.t = text, time.monotonic()
        return True

    def current(self) -> str:
        return self.text if self.text and time.monotonic() - self.t <= self.ttl_s else ""
