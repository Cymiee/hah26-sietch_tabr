"""VoiceBridge runtime: owns devices, models and sessions; turns push-to-talk into sentences.

Used by both the websocket server (server.py) and the terminal mode (cli.py).
Everything per-frame (face tracking, head pose, blendshapes, tic detection)
runs *during* speech in background threads; after release only ASR
finalisation and lip reading run (concurrently), then fusion.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from backend import calibration
from backend.asr import CustomerContext, OpenRouterTranscriber, StreamingSession, Turn, customer_params, employee_params
from backend.capture import Camera, FaceWorker, MicStream, Recorder, save_utterance
from backend.config import SETTINGS
from backend.expression import ExpressionEstimator
from backend.fusion import LLMClient, keyterms
from backend.pipeline import Layers, TurnInputs, decide
from backend.profile import Profile
from backend.quality import active_span, av_sync
from backend.schema import FaceFrame, Hypothesis, TicInterval, Utterance, Word
from backend.tics import LiveTicDetector

log = logging.getLogger(__name__)

PREROLL_S = 0.25


@dataclass
class Pending:
    """Bookkeeping for a sentence until the frontend reports audio playback."""

    id: int
    ptt_up_wall_ms: int
    timings: dict = field(default_factory=dict)
    text: str = ""


class Engine:
    def __init__(self, profile_name: str = SETTINGS.default_profile, emit: Callable[[dict], None] | None = None,
                 use_customer_mic: bool = True) -> None:
        self.profile = Profile.load(profile_name)
        self.emit = emit or (lambda msg: None)
        self.loop: asyncio.AbstractEventLoop | None = None
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="vb")

        self.camera = Camera()
        self.expression = ExpressionEstimator()
        self.tics = LiveTicDetector(self.profile.tic_baseline, k=self.profile.tic_sensitivity)
        self.faces = FaceWorker(self.camera, on_face=self._on_face)
        self.employee_mic = MicStream(SETTINGS.employee_mic, "employee", on_block=self._on_employee_block)
        self.customer_mic = MicStream(SETTINGS.customer_mic, "customer", on_block=self._on_customer_block) \
            if (use_customer_mic and SETTINGS.customer_mic) else None
        self.recorder = Recorder(self.camera, self.faces, self.employee_mic)

        kt = keyterms()
        # Streaming AssemblyAI is preferred (finalised ~0.25 s after release); OpenRouter batch transcription is
        # the fallback when it is the only key (see Settings.employee_asr).
        self.openrouter_asr = OpenRouterTranscriber() if SETTINGS.employee_asr == "openrouter" else None
        log.info("employee speech recognition: %s", SETTINGS.employee_asr)
        self.asr_employee = StreamingSession("employee", employee_params(kt))
        self.asr_employee.on_update = self._on_employee_turn
        self.asr_customer = StreamingSession("customer", customer_params(kt), on_turn=self._on_customer_turn)
        self.customer = CustomerContext()
        self.llm = LLMClient()
        self.lip_reader = None
        self.vsr_error: str | None = None

        self._ptt_open = False
        self._last_release = float("-inf")  # monotonic time of the last push-to-talk release
        self._noise_floor = 0.01  # employee-mic RMS between turns (for speech-activity detection)
        self._last_pushed_t = 0.0
        self.pending: dict[int, Pending] = {}
        self.calib: calibration.Session | None = None
        self.busy = False

    # ----------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.camera.start()
        self.faces.start()
        self.employee_mic.start()
        if self.customer_mic is not None:
            self.customer_mic.start()
        if self.openrouter_asr is None:
            self.asr_employee.start()
        if self.customer_mic is not None:
            self.asr_customer.start()
        await self.loop.run_in_executor(self.pool, self._load_vsr)

    def _load_vsr(self) -> None:
        try:
            from backend.vsr import LipReader

            reader = LipReader().load()
            warm = reader.warmup()
            self.lip_reader = reader
            log.info("lip reader ready (warm-up %.2fs); pre-compiling length buckets in background", warm)
            self.pool.submit(lambda: log.info("lip reader buckets warm in %.1fs", reader.warm_buckets()))
        except Exception as exc:  # the system still works audio-only
            self.vsr_error = f"{type(exc).__name__}: {exc}"
            log.error("lip reader unavailable: %s", self.vsr_error)

    async def stop(self) -> None:
        self.camera.stop()
        self.faces.stop()
        self.employee_mic.stop()
        if self.customer_mic is not None:
            self.customer_mic.stop()
        employee_asr = self.openrouter_asr or self.asr_employee
        await asyncio.gather(employee_asr.close(), self.asr_customer.close(), self.llm.aclose(),
                             return_exceptions=True)
        self.pool.shutdown(wait=False, cancel_futures=True)

    def status(self) -> dict:
        if self.openrouter_asr is None:
            speech = {"connected": self.asr_employee.connected, "error": self.asr_employee.last_error,
                      "model": self.asr_employee.server_config.get("model")}
        else:
            speech = {"connected": self.openrouter_asr.last_error is None, "error": self.openrouter_asr.last_error,
                      "model": self.openrouter_asr.model, "provider": "openrouter"}
        return {
            "camera": {"ok": self.camera.ok, "name": self.camera.name, "fps": round(self.camera.fps, 1),
                       "error": self.camera.error},
            "face_ms": round(self.faces.ms_per_frame, 1),
            "employee_mic": self.employee_mic.error or "ok",
            "customer_mic": (self.customer_mic.error or "ok") if self.customer_mic else "disabled",
            "asr_employee": speech,
            "asr_customer": {"connected": self.asr_customer.connected, "error": self.asr_customer.last_error},
            "vsr": {"ready": self.lip_reader is not None, "error": self.vsr_error,
                    "device": str(self.lip_reader.device) if self.lip_reader else None},
            "llm": {"configured": self.llm.configured, "provider": self.llm.provider, "model": self.llm.model},
            "profile": self.profile.name,
            "calibrating": self.calib is not None,
        }

    # ------------------------------------------------------------ thread -> loop
    def _emit_threadsafe(self, msg: dict) -> None:
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self.emit, msg)

    def _on_face(self, face: FaceFrame) -> None:  # face thread
        self.expression.observe(face, idle=not self._ptt_open)
        for iv in self.tics.update(face):
            # Only tics while the employee is talking matter (and are shown); head turns between
            # turns - looking at the customer, the screen - are normal behaviour.
            if self._in_ptt_window(iv.t0, iv.t1):
                self._emit_threadsafe({"type": "tic", "t0": round(iv.t0, 3), "t1": round(iv.t1, 3),
                                       "severity": iv.severity, "source": iv.source})

    def _in_ptt_window(self, t0: float, t1: float, margin: float = 0.1) -> bool:
        """Does [t0, t1] overlap the current or the last push-to-talk window?"""
        start = self.recorder.t0 - margin
        end = time.monotonic() if self._ptt_open else self._last_release + margin
        return t1 >= start and t0 <= end

    def _on_employee_block(self, pcm: bytes, t: float) -> None:  # audio thread
        if self.openrouter_asr is None and self._ptt_open and t > self._last_pushed_t:
            self.asr_employee.push(pcm, t)
            self._last_pushed_t = t

    def _on_customer_block(self, pcm: bytes, t: float) -> None:  # audio thread
        self.asr_customer.push(pcm, t)

    def _on_customer_turn(self, turn: Turn) -> None:
        if self.customer.accept(turn):
            self.emit({"type": "customer", "text": self.customer.text})

    def _on_employee_turn(self, turn: Turn) -> None:
        if self._ptt_open:
            self.emit({"type": "partial", "text": turn.transcript})

    # ----------------------------------------------------------------- live state
    def live(self) -> dict:
        """~10 Hz meter: provisional modality weights from the last 2 s of signal."""
        now = time.monotonic()
        recent = [f for _, f in self.faces.buffer.window(now - 2.0, now)]
        face_now = bool(recent and recent[-1].found)  # type: ignore[union-attr]
        face_frac = float(np.mean([f.found for f in recent])) if recent else 0.0  # type: ignore[union-attr]
        noise = self.employee_mic.level
        sync = None
        if self._ptt_open and len(recent) > 20:
            audio = self.employee_mic.window(now - 2.0, now)
            sync = av_sync(np.array([f.mouth_open for f in recent]), audio, SETTINGS.sample_rate,  # type: ignore[union-attr]
                           fps=max(self.camera.fps, 1.0))
        p = self.profile.weights
        q_lips = face_frac * (1.0 - min(1.0, len(self.tics.intervals(now - 2, now)) * 0.25))
        q_audio = 1.0 if sync is None else 0.5 + 0.5 * min(1.0, max(0.0, sync / 0.4))
        a, lw = p["audio"] * q_audio, p["lips"] * q_lips
        tot = a + lw or 1.0
        activity = self._activity(noise, recent)  # type: ignore[arg-type]
        return {"type": "live", "weights": {"audio": round(a / tot, 2), "lips": round(lw / tot, 2)}, "face": face_now,
                "activity": activity,
                "level": round(float(noise), 4), "av_sync": None if sync is None else round(sync, 2),
                "ptt": self._ptt_open, "emotion": self.expression.estimate(recent[-15:]),  # type: ignore[arg-type]
                "tracking": recent[-1].overlay if face_now else None,
                "profile": {"stutter_filter": self.profile.stutter_filter, "tic_sensitivity": self.profile.tic_sensitivity}}

    def _activity(self, level: float, recent: list[FaceFrame]) -> dict[str, bool]:
        """Is the employee speaking right now - by voice, or by mouth movement (silent mouthing)?

        Used by the frontend's tap-to-talk mode to end a sentence after a pause. Voice = mic level above
        2.5x the room's noise floor (learned between turns); mouth = lip aperture changing over the
        last half second.
        """
        if not self._ptt_open:  # learn the room's noise floor between turns (fast down, slow up)
            self._noise_floor += (0.3 if level < self._noise_floor else 0.01) * (level - self._noise_floor)
        voice = level > max(0.012, 2.5 * self._noise_floor)
        now = time.monotonic()
        mouth_track = [f.mouth_open for f in recent if f.found and f.t >= now - 0.5]
        mouth = len(mouth_track) > 3 and float(np.mean(np.abs(np.diff(mouth_track)))) > 0.005
        return {"voice": bool(voice), "mouth": bool(mouth)}

    # ---------------------------------------------------------------- push-to-talk
    def ptt_down(self) -> int | None:
        if self._ptt_open:
            return self.recorder.active_id
        uid = self.recorder.ptt_down()
        t0 = self.recorder.t0
        # pre-roll: the first syllable often starts as the key goes down
        if self.openrouter_asr is None:
            for t, block in self.employee_mic.buffer.window(t0 - PREROLL_S, t0):
                self.asr_employee.push(block.tobytes(), t)  # type: ignore[union-attr]
                self._last_pushed_t = t
        self._ptt_open = True
        self.faces.mode = "full"
        if self.loop is not None and self.lip_reader is not None:
            self.loop.create_task(self._gpu_keep_warm())
        return uid

    async def _gpu_keep_warm(self, period_s: float = 0.25) -> None:
        """While the key is held, keep the GPU from clocking down before lip reading starts."""
        loop = asyncio.get_running_loop()
        while self._ptt_open and self.lip_reader is not None:
            await loop.run_in_executor(self.pool, self.lip_reader.ping)
            await asyncio.sleep(period_s)

    async def ptt_up(self, ref: str = "", extra_meta: dict | None = None, layers: Layers | None = None) -> dict | None:
        if not self._ptt_open:
            return None
        self._ptt_open = False
        self._last_release = time.monotonic()
        t_release = time.perf_counter()
        # Finalize the streaming session while capture finishes. OpenRouter uses the completed clip.
        asr_task = asyncio.create_task(self._finalize_asr()) if self.openrouter_asr is None else None
        utt = await asyncio.get_running_loop().run_in_executor(None, self.recorder.ptt_up)
        if utt is None:
            self.faces.mode = "idle"
            if asr_task is not None:
                asr_task.cancel()
            return None
        self.faces.mode = "paused"  # free CPU/GPU for lip reading (it no longer needs new frames)
        try:
            return await self._process(utt, t_release, asr_task, ref, extra_meta, layers)
        finally:
            if not self._ptt_open:
                self.faces.mode = "idle"

    async def _finalize_asr(self) -> tuple[Turn | None, int]:
        t = time.perf_counter()
        turn = await self.asr_employee.force_endpoint()
        return turn, int((time.perf_counter() - t) * 1000)

    async def _process(self, utt: Utterance, t_release: float, asr_task: asyncio.Task | None, ref: str,
                       extra_meta: dict | None, layers: Layers | None) -> dict | None:
        self.customer.block(utt.t0, utt.t1)
        if self.calib is not None:
            ref = ref or self.calib.current_text

        async def run_asr() -> tuple[list[Word], int]:
            if self.openrouter_asr is not None:
                start = time.perf_counter()
                pcm = utt.audio.astype("<i2", copy=False).tobytes()
                turn = await self.openrouter_asr.transcribe(pcm, utt.sample_rate, utt.t0)
                ms = int((time.perf_counter() - start) * 1000)
            else:
                assert asr_task is not None
                turn, ms = await asr_task
            words = [w for w in (turn.words if turn else []) if w.start is None or w.start <= utt.t1 + 0.3]
            return words, ms

        async def run_vsr() -> tuple[list[Hypothesis], int, str | None]:
            t = time.perf_counter()
            if self.lip_reader is None:
                return [], 0, self.vsr_error or "not loaded"
            if not utt.frames:
                return [], 0, f"turn longer than {SETTINGS.lip_max_s:.0f} s: voice only"
            if sum(f.found for f in utt.faces) < 10:
                return [], 0, "no face"
            a, b = active_span(utt.faces)
            if b - a < 15:
                a, b = 0, len(utt.faces)
            frames = utt.frames[a:b]
            kps = [f.keypoints if f.found else None for f in utt.faces[a:b]]
            try:
                hyps = await asyncio.get_running_loop().run_in_executor(self.pool, self.lip_reader.infer, frames, kps)
                return hyps, int((time.perf_counter() - t) * 1000), None
            except Exception as exc:
                log.warning("lip reading failed: %s", exc)
                return [], int((time.perf_counter() - t) * 1000), str(exc)

        (asr_words, asr_ms), (hyps, vsr_ms, vsr_err) = await asyncio.gather(run_asr(), run_vsr())
        tics = self.tics.intervals(utt.t0, utt.t1)

        if self.calib is not None:
            return await self._calibration_step(utt, asr_words, hyps)

        inp = TurnInputs(id=utt.id, t0=utt.t0, t1=utt.t1, asr_words=asr_words, lip_hyps=hyps, faces=utt.faces,
                         audio=utt.audio, sample_rate=utt.sample_rate, tics=tics,
                         customer_question=self.customer.current())
        t = time.perf_counter()
        result = await decide(inp, self.profile, self.llm, layers)
        fusion_ms = int((time.perf_counter() - t) * 1000)
        total_ms = int((time.perf_counter() - t_release) * 1000)
        timings = {"asr": asr_ms, "vsr": vsr_ms, "llm": result.fusion.get("llm_ms", 0), "fusion": fusion_ms,
                   "total_backend": total_ms}
        vsr_detail = dict(self.lip_reader.last_timing) if self.lip_reader else {}
        msg = result.to_message(timings)
        msg["emotion"] = self.expression.estimate(utt.faces)  # speaking tone from the face over this sentence
        self.emit(msg)

        self.pending[utt.id] = Pending(utt.id, utt.wall_t1_ms, timings, result.text)
        if result.text:
            self.customer.spoke(result.text)
        meta = {
            "asr_words": [w.to_dict() for w in asr_words], "lip_hyps": [h.to_dict() for h in hyps],
            "vsr_error": vsr_err, "emotion": msg["emotion"], "tics": [iv.to_dict() for iv in tics],
            "customer_question": inp.customer_question,
            "result": result.to_dict(), "timings": timings, "vsr_detail": vsr_detail, "ptt_up_wall_ms": utt.wall_t1_ms,
            "profile": {k: v for k, v in self.profile.to_dict().items() if k != "baseline"},
            "llm": {"provider": self.llm.provider, "model": self.llm.model}, **(extra_meta or {}),
        }
        asyncio.get_running_loop().run_in_executor(self.pool, self._persist, utt, ref, meta)
        return msg

    def _persist(self, utt: Utterance, ref: str, meta: dict) -> None:
        try:
            save_utterance(utt, ref=ref, extra_meta=meta)
            self.log_event({"id": utt.id, **meta["timings"], "text": meta["result"]["text"]})
        except Exception:
            log.exception("could not save utterance %s", utt.id)

    def log_event(self, row: dict) -> None:
        path = SETTINGS.results_dir / "latency.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps({"time": time.strftime("%H:%M:%S"), **row}) + "\n")

    def audio_started(self, uid: int, t_ms: int) -> int | None:
        """Frontend reports first TTS audio; returns end-to-end latency in ms."""
        p = self.pending.pop(uid, None)
        if p is None:
            return None
        e2e = int(t_ms - p.ptt_up_wall_ms)
        self.log_event({"id": uid, "event": "audio_started", "e2e_ms": e2e, **p.timings})
        return e2e

    # ---------------------------------------------------------------- profile
    def set_profile(self, data: dict) -> None:
        self.profile.update_from_frontend(data)
        self.tics.k = self.profile.tic_sensitivity
        self.profile.save()

    # -------------------------------------------------------------- calibration
    def start_calibration(self) -> dict:
        self.calib = calibration.Session(calibration.load_sentences())
        return self.calib.prompt()

    async def _calibration_step(self, utt: Utterance, asr_words: list[Word], hyps: list[Hypothesis]) -> dict:
        assert self.calib is not None
        face_track = [f for _, f in self.faces.buffer.window(utt.t0, utt.t1)]  # full-rate track for baselines
        self.calib.add(asr_words, hyps, face_track)  # type: ignore[arg-type]
        save_utterance(utt, ref=self.calib.last_text, extra_meta={"calibration": True,
                       "asr_words": [w.to_dict() for w in asr_words], "lip_hyps": [h.to_dict() for h in hyps]})
        if not self.calib.done:
            msg = self.calib.prompt()
        else:
            summary = self.calib.finish(self.profile)
            self.profile.save()
            self.tics.baseline = self.profile.tic_baseline
            self.calib = None
            msg = {"type": "calib_done", "weights": self.profile.weights, **summary}
        self.emit(msg)
        return msg

    def tic_intervals(self, t0: float, t1: float) -> list[TicInterval]:
        return self.tics.intervals(t0, t1)
