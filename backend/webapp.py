"""Web setup shared by the real server (server.py) and the mock server (mock_server.py).

* CORS for local development origins, so a frontend dev server (e.g. Vite on :5173) can call
  HTTP endpoints such as /health or the TTS route. WebSockets are not subject to CORS.
* The teammates' TTS router: ``backend/tts.py`` exposing ``router`` (a FastAPI APIRouter) is
  mounted automatically if the file exists.
* A built frontend in ``frontend/dist`` is served at ``/app`` (build with base path ``/app/``).
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import ROOT

log = logging.getLogger("voicebridge")
STATIC = Path(__file__).parent / "static"
FRONTEND_DIST = ROOT / "frontend" / "dist"
LOCAL_ORIGINS = r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?"


def configure(app: FastAPI) -> None:
    app.add_middleware(CORSMiddleware, allow_origin_regex=LOCAL_ORIGINS, allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["X-Sample-Rate", "X-TTS-Source"])

    if importlib.util.find_spec("backend.tts") is not None:
        try:
            from backend import tts  # type: ignore[attr-defined]

            app.include_router(tts.router)
            log.info("TTS router mounted from backend/tts.py")
        except Exception as exc:  # a broken optional module must not take the backend down
            log.error("backend/tts.py present but failed to load: %s", exc)

    if FRONTEND_DIST.is_dir():
        app.mount("/app", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
        log.info("frontend served at /app from %s", FRONTEND_DIST)


def debug_page() -> str:
    return (STATIC / "debug.html").read_text()
