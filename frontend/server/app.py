"""Local browser bridge for the deployed Mimesa IndexTTS 2.5 worker."""
from __future__ import annotations

import asyncio
from contextlib import suppress
import logging
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from time import perf_counter
import wave

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import modal
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent
VOICES = {"alba": ROOT / "voices/alba.wav", "rowan": ROOT / "voices/rowan.wav"}
MAX_TEXT = 480
EXPECTED_MODEL = "index-tts-2.5"
app = FastAPI(title="Relay", docs_url=None, redoc_url=None, openapi_url=None)
log = logging.getLogger("uvicorn.error")


class SpeechRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT)
    voiceId: str
    emotionVector: list[float] = Field(min_length=8, max_length=8)

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Text cannot be blank.")
        return value

    @field_validator("emotionVector", mode="before")
    @classmethod
    def check_vector(cls, value: object) -> object:
        if not isinstance(value, list) or any(
            type(number) not in (int, float) or not 0 <= number <= 1
            for number in value
        ):
            raise ValueError("Emotion intensities must be numbers between 0 and 1.")
        return value


def local_request(request: Request) -> None:
    origin = request.headers.get("origin")
    host = request.headers.get("host")
    if host and host.split(":")[0] not in {"localhost", "127.0.0.1"}:
        raise HTTPException(403, "Open Relay on localhost.")
    if origin and origin not in {f"http://{host}", f"https://{host}"}:
        raise HTTPException(403, "Open the Relay workstation to use speech output.")


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, _exception: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": "Enter valid text and eight emotion values."})


@lru_cache
def get_worker():
    app_name = os.getenv("RELAY_MODAL_APP", "mimesa-index-tts-l4")
    environment = os.getenv("RELAY_MODAL_ENVIRONMENT") or None
    worker_class = modal.Cls.from_name(app_name, "IndexTTSWorker", environment_name=environment)
    # Use a separate single-container pool for interactive speech and short warm gaps.
    return worker_class.with_options(max_containers=1, scaledown_window=30)()


@lru_cache
def reference(voice_id: str) -> bytes:
    return VOICES[voice_id].read_bytes()


def speech_error(error: Exception) -> HTTPException:
    log.warning("IndexTTS request failed (%s)", type(error).__name__)
    if isinstance(error, (TimeoutError, modal.exception.TimeoutError)):
        return HTTPException(504, "IndexTTS is taking longer than expected. Try again.")
    return HTTPException(503, "IndexTTS is unavailable. Check the Modal connection and try again.")


async def run_worker(request: Request, method, *args):
    call = await asyncio.wait_for(method.spawn.aio(*args), timeout=15)
    result = asyncio.create_task(call.get.aio(timeout=105))
    try:
        while not result.done():
            await asyncio.wait((result,), timeout=0.3)
            if not result.done() and await request.is_disconnected():
                raise HTTPException(499, "Speech request cancelled.")
        return result.result()
    except (TimeoutError, modal.exception.TimeoutError, HTTPException, asyncio.CancelledError):
        with suppress(Exception):
            await asyncio.wait_for(call.cancel.aio(), timeout=4)
        raise
    finally:
        if not result.done():
            result.cancel()


@app.post("/api/tts/warm", dependencies=[Depends(local_request)])
async def warm(request: Request):
    try:
        result = await run_worker(request, get_worker().warm)
        if result.get("status") != "ready" or result.get("model") != EXPECTED_MODEL:
            raise RuntimeError("Unexpected worker model or status.")
        return {"model": result["model"], "runtime": result.get("runtime"), "gpu": result.get("gpu")}
    except HTTPException:
        raise
    except Exception as error:
        raise speech_error(error) from error


@app.post("/api/tts/speak", dependencies=[Depends(local_request)])
async def speak(body: SpeechRequest, request: Request):
    if body.voiceId not in VOICES:
        raise HTTPException(422, "Choose an available output voice.")
    try:
        worker = get_worker()
        started = perf_counter()
        audio = await run_worker(
            request, worker.synthesize, body.text, reference(body.voiceId), "", "vector", body.emotionVector, False
        )
        with wave.open(BytesIO(audio), "rb") as wav:
            if wav.getnframes() <= 0:
                raise ValueError("The worker returned empty audio.")
        elapsed = (perf_counter() - started) * 1000
        return Response(
            audio,
            media_type="audio/wav",
            headers={"Cache-Control": "no-store", "Server-Timing": f"modal;dur={elapsed:.0f}"},
        )
    except HTTPException:
        raise
    except Exception as error:
        raise speech_error(error) from error


dist = ROOT.parent / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="workstation")
