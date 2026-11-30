"""VoiceBridge backend server.

    python -m backend.server            # http://127.0.0.1:8000/debug

Endpoints
  WS  /ws       the frontend contract (see README "Websocket contract")
  GET /debug    single-page debug harness (hold Space to talk; browser TTS)
  GET /health   device / model / API status as JSON
  /tts/...      teammates' TTS router, mounted automatically if backend/tts.py exists
  /app          built frontend (frontend/dist), if present

For frontend development without camera, models or API keys: python -m backend.mock_server
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse

from backend import webapp
from backend.config import SETTINGS
from backend.engine import Engine

log = logging.getLogger("voicebridge")

clients: set[WebSocket] = set()
engine: Engine | None = None


async def broadcast(msg: dict) -> None:
    dead = []
    for ws in list(clients):
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)


def emit(msg: dict) -> None:
    """Engine callback (always invoked on the event-loop thread)."""
    asyncio.get_running_loop().create_task(broadcast(msg))


async def live_loop() -> None:
    period = 1.0 / SETTINGS.live_hz
    ticks = 0
    while True:
        await asyncio.sleep(period)
        ticks += 1
        if engine is not None and ticks % int(45 * SETTINGS.live_hz) == 1:
            asyncio.create_task(engine.llm.keep_warm())  # keep the LLM and TTS TLS connections open
            if importlib.util.find_spec("backend.tts") is not None:
                from backend import tts

                asyncio.create_task(tts.keep_warm())
        if clients and engine is not None:
            try:
                await broadcast(engine.live())
            except Exception:
                log.exception("live update failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log.info("settings: %s", {k: v for k, v in SETTINGS.redacted().items() if k != "extra"})
    engine = Engine(emit=emit)
    await engine.start()
    task = asyncio.create_task(live_loop())
    log.info("VoiceBridge ready: open http://%s:%d/debug", SETTINGS.host, SETTINGS.port)
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        try:
            await asyncio.wait_for(engine.stop(), timeout=5)
        except TimeoutError:
            log.warning("engine did not stop within 5 s; exiting anyway")


app = FastAPI(title="VoiceBridge backend", lifespan=lifespan)
webapp.configure(app)  # CORS for local dev origins, backend/tts.py router, frontend/dist at /app


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse("/debug")


@app.get("/debug", response_class=HTMLResponse)
async def debug_page() -> str:
    return webapp.debug_page()


@app.get("/video")
async def video() -> StreamingResponse:
    async def frames():
        import cv2
        last_timestamp = 0.0
        while True:
            latest = engine.camera.buffer.latest() if engine else None
            if latest and latest[0] > last_timestamp:
                last_timestamp, frame = latest
                ok, encoded = await asyncio.to_thread(cv2.imencode, ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n"
            await asyncio.sleep(1 / 20)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


def mouth_jpeg(frame, keypoints) -> bytes | None:
    """Grayscale mouth crop, about what the lip reader sees (it uses an aligned 88x88 crop)."""
    import cv2
    import numpy as np

    kp = np.asarray(keypoints, dtype=np.float32)
    size = float(np.linalg.norm(kp[0] - kp[1])) * 1.15  # scale with the inter-ocular distance
    if size < 8:
        return None
    cx, cy = kp[3]
    h, w = frame.shape[:2]
    x0, y0 = int(max(0, cx - size / 2)), int(max(0, cy - size / 2))
    x1, y1 = int(min(w, cx + size / 2)), int(min(h, cy + size / 2))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    crop = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return encoded.tobytes() if ok else None


@app.get("/mouth")
async def mouth() -> StreamingResponse:
    """MJPEG stream of the mouth region (the frontend's "lip view" inset)."""
    async def frames():
        last = 0.0
        while True:
            cam = engine.camera.buffer.latest() if engine else None
            face = engine.faces.buffer.latest() if engine else None
            if cam and face and cam[0] > last and face[1].found and face[1].keypoints is not None:  # type: ignore[union-attr]
                last = cam[0]
                jpg = await asyncio.to_thread(mouth_jpeg, cam[1], face[1].keypoints)  # type: ignore[union-attr]
                if jpg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(1 / 15)
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/health")
async def health() -> dict:
    return engine.status() if engine else {"ready": False}


async def _handle(ws: WebSocket, msg: dict) -> None:
    assert engine is not None
    kind = msg.get("type")
    if kind == "ptt_down":
        engine.ptt_down()
    elif kind == "ptt_up":
        asyncio.create_task(engine.ptt_up())  # don't block the receive loop
    elif kind == "audio_started":
        e2e = engine.audio_started(int(msg["id"]), int(msg["t"]))
        if e2e is not None:
            log.info("sentence %s end-to-end (release -> first audio): %d ms", msg["id"], e2e)
    elif kind in ("confirm", "retry"):
        engine.log_event({"id": msg.get("id"), "event": kind})
    elif kind == "profile":
        engine.set_profile(msg.get("data") or {})
    elif kind == "calib_start":
        await broadcast(engine.start_calibration())
    else:
        log.warning("unknown message type %r", kind)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    clients.add(ws)
    try:
        while True:
            msg = await ws.receive_json()
            try:
                await _handle(ws, msg)
            except (KeyError, ValueError, TypeError) as exc:
                log.warning("bad message %s: %s", msg, exc)
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)


def main() -> None:
    import os

    import uvicorn

    uvicorn.run("backend.server:app", host=SETTINGS.host, port=SETTINGS.port, log_level="info",
                timeout_graceful_shutdown=3)
    # Utterances are saved synchronously before this point. A worker thread blocked in a device
    # driver must never keep the process (and the camera) alive after the server has stopped.
    os._exit(0)


if __name__ == "__main__":
    main()
