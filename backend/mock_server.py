"""Mock VoiceBridge backend for frontend development: same /ws contract, no camera, models or API keys.

    python -m backend.mock_server              # ws://localhost:8000/ws  ·  http://localhost:8000/debug
    python -m backend.mock_server --port 8001  # alongside a real server

Behaves like the real server from the frontend's point of view:
  * ``live`` at 10 Hz (weights drift; the "crowd noise" scenario swings them to the lips)
  * ``customer`` questions every ~25 s
  * every ``ptt_down``/``ptt_up`` pair returns the next scripted ``sentence`` after ~1.8 s,
    cycling through the six demo scenarios (normal, silent mouthing, crowd noise, tic word,
    stutter filter, low confidence -> held for confirmation)
  * ``tic`` events during push-to-talk in the tic scenario
  * ``calib_start`` -> ten ``calib_prompt`` messages (one per push-to-talk) -> ``calib_done``
Only dependency: fastapi + uvicorn (pip install fastapi "uvicorn[standard]").
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import random
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, RedirectResponse

from backend import webapp

log = logging.getLogger("voicebridge.mock")

SCENARIOS = [
    {"label": "normal", "emotion": {"tone": "warm", "intensity": 0.5},
     "text": "Platform two, take the Red Line towards Centrepoint.", "deleted": [], "unsure": [],
     "confidence": 0.91, "mode": "voiced", "weights": {"audio": 0.62, "lips": 0.38},
     "provenance": ["both", "both", "both", "both", "both", "both", "both", "both"]},
    {"label": "silent mouthing", "emotion": {"tone": "neutral", "intensity": 0.0},
     "text": "Platform three, next train in five minutes.", "deleted": [], "unsure": [1],
     "confidence": 0.78, "mode": "silent", "weights": {"audio": 0.0, "lips": 1.0},
     "provenance": ["lips", "lips", "lips", "lips", "lips", "lips", "lips"]},
    {"label": "crowd noise", "emotion": {"tone": "neutral", "intensity": 0.0},
     "text": "Your Nol card has twelve dirhams left.", "deleted": [], "unsure": [],
     "confidence": 0.84, "mode": "noisy", "weights": {"audio": 0.27, "lips": 0.73},
     "provenance": ["both", "lips", "lips", "both", "lips", "both", "both"]},
    {"label": "tic word", "emotion": {"tone": "firm", "intensity": 0.45},
     "text": "Change at BurJuman for the Green Line.", "deleted": ["hey"], "unsure": [],
     "confidence": 0.88, "mode": "voiced", "weights": {"audio": 0.58, "lips": 0.42}, "tic": True,
     "provenance": ["both", "both", "audio", "both", "both", "both", "both"]},
    {"label": "stutter filter", "emotion": {"tone": "neutral", "intensity": 0.0},
     "text": "The platform for the airport is on the left.", "deleted": [], "unsure": [],
     "confidence": 0.86, "mode": "voiced", "weights": {"audio": 0.66, "lips": 0.34},
     "provenance": ["both", "audio", "both", "both", "audio", "both", "both", "both", "both"]},
    {"label": "low confidence", "emotion": {"tone": "apologetic", "intensity": 0.5},
     "text": "Please take the lift to platform four.", "deleted": [], "unsure": [3, 6],
     "confidence": 0.55, "mode": "voiced", "weights": {"audio": 0.51, "lips": 0.49},
     "provenance": ["both", "both", "both", "none", "both", "both", "lips"]},
]
CUSTOMER_QUESTIONS = ["Which platform for Union?", "How much is left on my Nol card?", "How do I get to the airport?",
                      "Is the Green Line running?", "Where is the lift?"]
CALIBRATION = ["Your Nol card has twelve dirhams left.", "Platform three, next train in five minutes.",
               "Change at BurJuman for the Green Line.", "Get off at Burj Khalifa Dubai Mall station.",
               "The metro closes at midnight tonight.", "Please top up your Nol card.", "Sorry for the delay.",
               "The lift is next to the escalator.", "This trip is two zones.",
               "Lost items are kept at the customer service office."]

clients: set[WebSocket] = set()


class State:
    def __init__(self) -> None:
        self.next_id = 1
        self.scenario = 0
        self.ptt = False
        self.ptt_since = 0.0
        self.ptt_up_ms: dict[int, int] = {}
        self.calib_index: int | None = None
        self.profile: dict = {}


state = State()


async def broadcast(msg: dict) -> None:
    for ws in list(clients):
        try:
            await ws.send_json(msg)
        except Exception:
            clients.discard(ws)


async def live_loop() -> None:
    t0 = time.monotonic()
    while True:
        await asyncio.sleep(0.1)
        t = time.monotonic() - t0
        sc = SCENARIOS[state.scenario % len(SCENARIOS)]
        talking = state.ptt and time.monotonic() - state.ptt_since < 2.0
        if state.ptt and sc["label"] in ("crowd noise", "silent mouthing"):
            lips = sc["weights"]["lips"]
        else:
            lips = 0.4 + 0.05 * math.sin(t / 3)
        await broadcast({"type": "live", "weights": {"audio": round(1 - lips, 2), "lips": round(lips, 2)}, "face": True,
                         "level": round(0.02 + (0.05 if state.ptt else 0.0) + random.random() * 0.01, 4),
                         "av_sync": round(0.45 + random.random() * 0.1, 2) if state.ptt else None, "ptt": state.ptt,
                         "emotion": sc["emotion"] if state.ptt else {"tone": "neutral", "intensity": 0.0},
                         # speech activity: "talks" for the first 2 s of each turn, so tap-to-talk auto-stops
                         "activity": {"voice": talking, "mouth": talking}})


async def customer_loop() -> None:
    i = 0
    await asyncio.sleep(3)
    while True:
        if clients and not state.ptt:
            await broadcast({"type": "customer", "text": CUSTOMER_QUESTIONS[i % len(CUSTOMER_QUESTIONS)]})
            i += 1
        await asyncio.sleep(25)


async def tic_during_ptt() -> None:
    await asyncio.sleep(0.8)
    if state.ptt:
        t = time.monotonic()
        await broadcast({"type": "tic", "t0": round(t - 0.25, 3), "t1": round(t, 3), "severity": 2.1, "source": "head"})


async def on_ptt_up() -> None:
    uid = state.next_id
    state.next_id += 1
    state.ptt_up_ms[uid] = int(time.time() * 1000)
    if state.calib_index is not None:
        await asyncio.sleep(0.6)
        state.calib_index += 1
        if state.calib_index < len(CALIBRATION):
            await broadcast({"type": "calib_prompt", "index": state.calib_index + 1, "total": len(CALIBRATION),
                             "text": CALIBRATION[state.calib_index]})
        else:
            state.calib_index = None
            await broadcast({"type": "calib_done", "weights": {"audio": 0.55, "lips": 0.45}, "audio_wer": 0.08,
                             "lips_wer": 0.31, "lip_clips_observed": 10})
        return
    sc = SCENARIOS[state.scenario % len(SCENARIOS)]
    state.scenario += 1
    asr, vsr, llm = random.randint(200, 450), random.randint(700, 820), random.randint(550, 1100)
    await asyncio.sleep((max(asr, vsr) + llm) / 1000)
    await broadcast({
        "type": "sentence", "id": uid, "text": sc["text"], "deleted": sc["deleted"], "unsure": sc["unsure"],
        "confidence": sc["confidence"], "auto_speak": sc["confidence"] >= 0.7,
        "timings": {"asr": asr, "vsr": vsr, "llm": llm, "fusion": llm + 15, "total_backend": max(asr, vsr) + llm + 20},
        "weights": sc["weights"], "mode": sc["mode"], "provenance": sc["provenance"], "emotion": sc["emotion"],
    })
    log.info("sent scenario %r (id %d)", sc["label"], uid)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    tasks = [asyncio.create_task(live_loop()), asyncio.create_task(customer_loop())]
    log.info("MOCK VoiceBridge backend ready: ws://localhost:8000/ws  (debug page: http://localhost:8000/debug)")
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


app = FastAPI(title="VoiceBridge mock backend", lifespan=lifespan)
webapp.configure(app)


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse("/debug")


@app.get("/debug", response_class=HTMLResponse)
async def debug_page() -> str:
    return webapp.debug_page()


@app.get("/health")
async def health() -> dict:
    return {"mock": True, "camera": {"ok": True, "name": "mock", "fps": 30.0}, "asr_employee": {"connected": True},
            "vsr": {"ready": True, "device": "mock"}, "llm": {"configured": True, "model": "mock"}}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    clients.add(ws)
    try:
        while True:
            msg = await ws.receive_json()
            kind = msg.get("type")
            if kind == "ptt_down":
                state.ptt = True
                state.ptt_since = time.monotonic()
                if SCENARIOS[state.scenario % len(SCENARIOS)].get("tic") and state.calib_index is None:
                    asyncio.create_task(tic_during_ptt())
            elif kind == "ptt_up" and state.ptt:
                state.ptt = False
                asyncio.create_task(on_ptt_up())
            elif kind == "audio_started":
                sent = state.ptt_up_ms.pop(int(msg.get("id", -1)), None)
                if sent:
                    log.info("sentence %s end-to-end (release -> first audio): %d ms", msg["id"], int(msg["t"]) - sent)
            elif kind == "profile":
                state.profile.update(msg.get("data") or {})
                log.info("profile: %s", state.profile)
            elif kind == "calib_start":
                state.calib_index = 0
                await broadcast({"type": "calib_prompt", "index": 1, "total": len(CALIBRATION), "text": CALIBRATION[0]})
            elif kind in ("confirm", "retry"):
                log.info("%s %s", kind, msg.get("id"))
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)


if __name__ == "__main__":
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="Mock VoiceBridge backend (same /ws contract, scripted demo data)")
    ap.add_argument("--port", type=int, default=8000)
    port = ap.parse_args().port
    uvicorn.run("backend.mock_server:app", host="127.0.0.1", port=port, log_level="info")
