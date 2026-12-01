"""Camera + microphone capture, push-to-talk utterance cutting and saving.

Threads:
  * ``Camera``      - reads frames into a timestamped ring buffer.
  * ``FaceWorker``  - runs the Face Landmarker on the newest frame (never
                      queues up, so it cannot fall behind real time).
  * ``MicStream``   - sounddevice callback, 50 ms int16 blocks at 16 kHz,
                      optionally forwarded to a streaming ASR session.

Every sample and frame is stamped with ``time.monotonic()`` so audio, video,
face tracks and tic intervals share one clock.

CLI: ``python -m backend.capture --list-devices``
"""

from __future__ import annotations

import argparse
import bisect
import json
import logging
import re
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from backend.config import SETTINGS
from backend.schema import FaceFrame, Utterance

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- utils
class TimedBuffer:
    """Thread-safe ring buffer of (t, item), ordered by t."""

    def __init__(self, maxlen: int) -> None:
        self._items: deque[tuple[float, object]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def append(self, t: float, item: object) -> None:
        with self._lock:
            self._items.append((t, item))

    def window(self, t0: float, t1: float) -> list[tuple[float, object]]:
        with self._lock:
            return [(t, x) for t, x in self._items if t0 <= t <= t1]

    def latest(self) -> tuple[float, object] | None:
        with self._lock:
            return self._items[-1] if self._items else None

    def snapshot(self) -> list[tuple[float, object]]:
        with self._lock:
            return list(self._items)


def resolve_input_device(spec: str) -> int | None:
    """'' -> default input, '3' -> index 3, 'iPhone' -> first input whose name contains it."""
    import sounddevice as sd

    spec = (spec or "").strip()
    if not spec:
        return None
    if spec.isdigit():
        return int(spec)
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0 and spec.lower() in dev["name"].lower():
            return idx
    raise ValueError(f"No input device matching {spec!r}. Run: python -m backend.capture --list-devices")


def resample_nearest(times: list[float], t0: float, t1: float, fps: float) -> list[int]:
    """Indices into ``times`` nearest to a uniform ``fps`` grid over [t0, t1]."""
    if not times:
        return []
    n = max(1, int(round((t1 - t0) * fps)))
    out = []
    for k in range(n):
        target = t0 + k / fps
        i = bisect.bisect_left(times, target)
        if i == len(times) or i > 0 and abs(times[i - 1] - target) <= abs(times[i] - target):
            i -= 1
        out.append(i)
    return out


# -------------------------------------------------------------------------- camera
# ------------------------------------------------------------------ camera by name
BUILTIN_CAMERA_HINTS = ("facetime", "macbook", "built-in")  # names Apple uses for laptop cameras


def list_camera_names() -> list[str]:
    """macOS camera names in AVFoundation order (via ffmpeg); [] elsewhere or without ffmpeg."""
    if sys.platform != "darwin" or not shutil.which("ffmpeg"):
        return []
    out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True, timeout=10).stderr
    names, in_video = [], False
    for line in out.splitlines():
        if "AVFoundation video devices" in line:
            in_video = True
        elif "AVFoundation audio devices" in line:
            break
        elif in_video and (m := re.search(r"\[\d+\] (.+)$", line)):
            name = m.group(1).strip()
            if not name.startswith("Capture screen") and "Desk View" not in name:
                names.append(name)
    return names


def builtin_camera_name() -> str | None:
    for name in list_camera_names():
        if any(h in name.lower() for h in BUILTIN_CAMERA_HINTS):
            return name
    return None


class FfmpegCamera:
    """cv2.VideoCapture-like reader that opens an AVFoundation camera *by name* through ffmpeg.

    OpenCV numbers cameras differently from macOS and the order changes when an iPhone
    (Continuity Camera) connects, so "camera 0" is not a stable way to mean "the laptop camera".
    """

    def __init__(self, name: str, width: int, height: int, fps: int = 30) -> None:
        self.name, self.width, self.height = name, width, height
        self.frame_bytes = width * height * 3
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-framerate", str(fps),
               "-video_size", f"{width}x{height}", "-pixel_format", "uyvy422", "-i", name,
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=self.frame_bytes)

    def isOpened(self) -> bool:  # noqa: N802 (cv2.VideoCapture API)
        return self.proc.poll() is None

    def read(self) -> tuple[bool, np.ndarray | None]:
        assert self.proc.stdout is not None
        buf = bytearray()
        while len(buf) < self.frame_bytes:
            chunk = self.proc.stdout.read(self.frame_bytes - len(buf))
            if not chunk:
                return False, None
            buf.extend(chunk)
        return True, np.frombuffer(bytes(buf), dtype=np.uint8).reshape(self.height, self.width, 3)

    def error(self) -> str:
        if self.proc.poll() is None or self.proc.stderr is None:
            return ""
        return self.proc.stderr.read().decode(errors="replace").strip()[-300:]

    def release(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def _open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def find_camera(width: int, height: int, max_index: int = 4) -> int | None:
    """Pick the camera that sees a face; else the first one delivering real (non-black) frames.

    Device order is not stable on macOS: an iPhone Continuity Camera can appear as device 0 (black
    when idle, or pointing at the desk) and push the built-in camera to index 1, and OpenCV's order
    differs from ffmpeg's. "The camera that sees the employee's face" is what we actually want.
    """
    from backend.face import FaceTracker

    first_live: int | None = None
    for idx in range(max_index):
        cap = _open_camera(idx, width, height)
        try:
            if not cap.isOpened():
                continue
            frames = []
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and len(frames) < 8:
                ok, frame = cap.read()
                if ok and float(frame.mean()) > 1.0:
                    frames.append(frame)
            if not frames:
                continue
            if first_live is None:
                first_live = idx
            with FaceTracker() as tracker:
                if any(tracker.process(f, i / 30).found for i, f in enumerate(frames)):
                    log.info("camera %d sees a face", idx)
                    return idx
        finally:
            cap.release()
    if first_live is not None:
        log.warning("no camera sees a face right now; using camera %d", first_live)
    return first_live


class Camera(threading.Thread):
    def __init__(self, index: int = SETTINGS.camera_index, width: int = SETTINGS.camera_width,
                 height: int = SETTINGS.camera_height, seconds: float = 12.0) -> None:
        super().__init__(daemon=True, name="camera")
        self.index, self.width, self.height = index, width, height
        self.buffer = TimedBuffer(maxlen=int(seconds * 60))
        self.name = ""
        self._cap = None
        self.fps = 0.0
        self.ok = False
        self.error: str | None = None
        self._stop = threading.Event()
        self._new_frame = threading.Condition()

    def _open(self):
        """Selection order: CAMERA_NAME > CAMERA_INDEX > (auto) laptop camera by name > camera that sees a face."""
        name = None
        if SETTINGS.camera_name:
            name = next((n for n in list_camera_names() if SETTINGS.camera_name.lower() in n.lower()), None)
            if name is None:
                log.error("no camera named like %r; available: %s", SETTINGS.camera_name, list_camera_names())
        elif self.index < 0:
            name = builtin_camera_name()
        if name is not None:
            cap = FfmpegCamera(name, self.width, self.height)
            time.sleep(0.3)
            if cap.isOpened():
                self.name = name
                log.info("camera: %s (by name)", name)
                return cap
            log.error("could not open %r via ffmpeg: %s", name, cap.error())
        if self.index < 0:
            found = find_camera(self.width, self.height)
            if found is None:
                return None
            self.index = found
        self.name = f"index {self.index}"
        log.info("camera: OpenCV index %d", self.index)
        return _open_camera(self.index, self.width, self.height)

    def run(self) -> None:
        cap = self._cap = self._open()
        if cap is None or not cap.isOpened():
            self.error = "cannot open a camera (check macOS camera permission and CAMERA_NAME / CAMERA_INDEX)"
            log.error(self.error)
            return
        self.ok = True
        stamps: deque[float] = deque(maxlen=30)
        n_frames = 0
        while not self._stop.is_set():
            ok, frame = cap.read()
            t = time.monotonic()
            if not ok:
                time.sleep(0.01)
                continue
            n_frames += 1
            if n_frames % 30 == 0:  # macOS without camera permission delivers all-black frames
                black = float(frame.mean()) < 1.0
                if black and not self.error:
                    self.error = "camera frames are black - grant camera permission to this app (System Settings > Privacy)"
                    log.error(self.error)
                elif not black and self.error and "black" in self.error:
                    self.error = None
                self.ok = not black
            self.buffer.append(t, frame)
            stamps.append(t)
            if len(stamps) > 1:
                self.fps = (len(stamps) - 1) / (stamps[-1] - stamps[0])
            with self._new_frame:
                self._new_frame.notify_all()
        cap.release()

    def wait_frame(self, timeout: float = 0.2) -> bool:
        with self._new_frame:
            return self._new_frame.wait(timeout)

    def stop(self) -> None:
        self._stop.set()
        # Stop an ffmpeg reader right away (not when the thread next wakes): the server exits hard
        # after shutdown and must not leave a child process holding the camera.
        if isinstance(self._cap, FfmpegCamera):
            self._cap.release()


class FaceWorker(threading.Thread):
    """Tracks the face on the newest camera frame; results go to ``self.buffer``.

    Rate modes (set by the engine):
      * ``full``   - every frame, while push-to-talk is held (mouth crops + tic detection)
      * ``idle``   - ~10 fps between turns (live "face found" indicator)
      * ``paused`` - while a sentence is being decoded; face tracking competes with the
                     lip reader for CPU/GPU (measured: lip reading 0.85 s -> 1.2-2.1 s)
    """

    IDLE_PERIOD_S = 0.1

    def __init__(self, camera: Camera, on_face: Callable[[FaceFrame], None] | None = None) -> None:
        super().__init__(daemon=True, name="face")
        self.camera = camera
        self.on_face = on_face
        self.buffer = TimedBuffer(maxlen=60 * 130)  # landmarks only, so a 2-minute turn fits
        self.last_t = 0.0
        self.ms_per_frame = 0.0
        self.mode = "idle"
        self._stop = threading.Event()

    def run(self) -> None:
        from backend.face import FaceTracker

        tracker = FaceTracker()
        try:
            while not self._stop.is_set():
                if not self.camera.wait_frame(0.5) or self.mode == "paused":
                    continue
                latest = self.camera.buffer.latest()
                if latest is None or latest[0] <= self.last_t:
                    continue
                if self.mode == "idle" and latest[0] - self.last_t < self.IDLE_PERIOD_S:
                    continue
                t, frame = latest
                start = time.perf_counter()
                face = tracker.process(frame, t)  # type: ignore[arg-type]
                self.ms_per_frame = 0.9 * self.ms_per_frame + 0.1 * (time.perf_counter() - start) * 1000
                self.buffer.append(t, face)
                self.last_t = t
                if self.on_face:
                    self.on_face(face)
        finally:
            tracker.close()

    def wait_until(self, t: float, timeout: float = 0.15) -> None:
        deadline = time.monotonic() + timeout
        while self.last_t < t and time.monotonic() < deadline:
            time.sleep(0.005)

    def stop(self) -> None:
        self._stop.set()


# ---------------------------------------------------------------------------- mics
class MicStream:
    """One input device -> timestamped int16 blocks (+ optional live forwarding)."""

    def __init__(self, device_spec: str, name: str, on_block: Callable[[bytes, float], None] | None = None,
                 sample_rate: int = SETTINGS.sample_rate, block_ms: int = SETTINGS.audio_block_ms,
                 seconds: float = 130.0) -> None:
        self.name = name
        self.device_spec = device_spec
        self.sample_rate = sample_rate
        self.block = int(sample_rate * block_ms / 1000)
        self.on_block = on_block
        self.buffer = TimedBuffer(maxlen=int(seconds * 1000 / block_ms))
        self.level = 0.0  # smoothed RMS (0-1), for the live meter
        self.error: str | None = None
        self._stream = None

    def _callback(self, indata, frames, time_info, status) -> None:  # sounddevice thread
        t_end = time.monotonic()
        block = indata[:, 0].copy()
        t_start = t_end - frames / self.sample_rate
        self.buffer.append(t_start, block)
        rms = float(np.sqrt(np.mean((block.astype(np.float32) / 32768.0) ** 2)))
        self.level = 0.8 * self.level + 0.2 * rms
        if self.on_block is not None:
            try:
                self.on_block(block.tobytes(), t_start)
            except Exception:  # never let a consumer kill the audio thread
                log.exception("%s mic consumer failed", self.name)

    def start(self) -> MicStream:
        import sounddevice as sd

        try:
            self._stream = sd.InputStream(
                device=resolve_input_device(self.device_spec),
                channels=1,
                samplerate=self.sample_rate,
                dtype="int16",
                blocksize=self.block,
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:
            self.error = f"{self.name} mic unavailable: {exc}"
            log.error(self.error)
        return self

    def window(self, t0: float, t1: float) -> np.ndarray:
        blocks = []
        for timestamp, block in self.buffer.snapshot():
            if timestamp + self.block / self.sample_rate <= t0 or timestamp >= t1:
                continue
            start = max(0, round((t0 - timestamp) * self.sample_rate))
            end = round((t1 - timestamp) * self.sample_rate)
            blocks.append(block[start:end])  # type: ignore[index]
        if not blocks:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(blocks).astype(np.int16)

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()


# ------------------------------------------------------------------------ recorder
def next_utterance_id(root: Path = SETTINGS.utterances_dir) -> int:
    root.mkdir(parents=True, exist_ok=True)
    ids = [int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()]
    return max(ids, default=0) + 1


class Recorder:
    """Owns the capture threads and turns push-to-talk windows into Utterances."""

    def __init__(self, camera: Camera, faces: FaceWorker, mic: MicStream) -> None:
        self.camera, self.faces, self.mic = camera, faces, mic
        self._next_id = next_utterance_id()
        self.active_id: int | None = None
        self.t0 = 0.0

    def ptt_down(self) -> int:
        self.active_id = self._next_id
        self._next_id += 1
        self.t0 = time.monotonic()
        return self.active_id

    def ptt_up(self) -> Utterance | None:
        if self.active_id is None:
            return None
        t1 = time.monotonic()
        wall_ms = int(time.time() * 1000)
        uid, t0 = self.active_id, self.t0
        self.active_id = None
        t1 = min(t1, t0 + SETTINGS.max_utterance_s)
        self.faces.wait_until(t1)

        if t1 - t0 <= SETTINGS.lip_max_s:
            cam = self.camera.buffer.window(t0 - 0.05, t1 + 0.05)
            cam_times = [t for t, _ in cam]
            idx = resample_nearest(cam_times, t0, t1, SETTINGS.video_fps)
            frames = [cam[i][1] for i in idx]  # type: ignore[misc]
            times = [cam_times[i] for i in idx]
        else:
            # Long turn: voice only. Raw frames are not kept this long (memory), but the face track is,
            # so tics, expression and audio-visual sync still work.
            frames = []
            n = max(1, int(round((t1 - t0) * SETTINGS.video_fps)))
            times = [t0 + k / SETTINGS.video_fps for k in range(n)]

        face_track = self.faces.buffer.window(t0 - 0.2, t1 + 0.1)
        face_times = [t for t, _ in face_track]
        faces: list[FaceFrame] = []
        for t in times:
            j = bisect.bisect_left(face_times, t)
            cands = [k for k in (j - 1, j) if 0 <= k < len(face_times)]
            best = min(cands, key=lambda k: abs(face_times[k] - t), default=None)
            if best is not None and abs(face_times[best] - t) <= 0.06:
                f = face_track[best][1]
                faces.append(FaceFrame(**{**f.__dict__, "t": t}))  # type: ignore[union-attr]
            else:
                faces.append(FaceFrame(t=t, found=False))

        return Utterance(id=uid, t0=t0, t1=t1, frames=frames, frame_times=times, faces=faces,
                         audio=self.mic.window(t0, t1), sample_rate=self.mic.sample_rate, wall_t1_ms=wall_ms)


# -------------------------------------------------------------------------- saving

def save_utterance(utt: Utterance, root: Path = SETTINGS.utterances_dir, ref: str = "",
                   extra_meta: dict | None = None) -> Path:
    """Write video.mp4 (25 fps), audio.wav, face.npz, meta.json and ref.txt."""
    out = root / f"{utt.id:04d}"
    out.mkdir(parents=True, exist_ok=True)

    if utt.frames:
        h, w = utt.frames[0].shape[:2]
        writer = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), SETTINGS.video_fps, (w, h))
        for f in utt.frames:
            writer.write(f)
        writer.release()

    with wave.open(str(out / "audio.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(utt.sample_rate)
        wf.writeframes(utt.audio.astype(np.int16).tobytes())

    save_face_track(out / "face.npz", utt.faces)
    (out / "ref.txt").write_text(ref.strip() + ("\n" if ref.strip() else ""))
    meta = {"id": utt.id, "t0": utt.t0, "t1": utt.t1, "duration_s": utt.duration,
            "n_frames": len(utt.frames), "audio_samples": int(utt.audio.size), **(extra_meta or {})}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return out


def save_face_track(path: Path, faces: list[FaceFrame]) -> None:
    keys = sorted({k for f in faces for k in f.blendshapes})
    n = len(faces)
    kp = np.full((n, 4, 2), np.nan, dtype=np.float32)
    for i, f in enumerate(faces):
        if f.keypoints is not None:
            kp[i] = f.keypoints
    np.savez_compressed(
        path,
        t=np.array([f.t for f in faces]),
        found=np.array([f.found for f in faces]),
        pose=np.array([[f.yaw, f.pitch, f.roll] for f in faces], dtype=np.float32).reshape(n, 3),
        mouth_open=np.array([f.mouth_open for f in faces], dtype=np.float32),
        keypoints=kp,
        blend_names=np.array(keys),
        blend=np.array([[f.blendshapes.get(k, 0.0) for k in keys] for f in faces], dtype=np.float32).reshape(n, len(keys)),
    )


def load_face_track(path: Path) -> list[FaceFrame]:
    d = np.load(path, allow_pickle=False)
    names = [str(x) for x in d["blend_names"]]
    out = []
    for i in range(len(d["t"])):
        kp = d["keypoints"][i]
        out.append(FaceFrame(
            t=float(d["t"][i]), found=bool(d["found"][i]),
            yaw=float(d["pose"][i, 0]), pitch=float(d["pose"][i, 1]), roll=float(d["pose"][i, 2]),
            blendshapes={n: float(v) for n, v in zip(names, d["blend"][i])},
            keypoints=None if np.isnan(kp).any() else kp, mouth_open=float(d["mouth_open"][i]),
        ))
    return out


def read_video(path: str | Path) -> tuple[list[np.ndarray], list[float]]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or SETTINGS.video_fps
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, [i / fps for i in range(len(frames))]


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16), wf.getframerate()


# ----------------------------------------------------------------------------- cli
def list_devices() -> None:
    import sounddevice as sd

    print("Audio input devices (use index or name substring for EMPLOYEE_MIC / CUSTOMER_MIC):")
    default_in = sd.default.device[0]
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            mark = "*" if idx == default_in else " "
            print(f" {mark} [{idx}] {dev['name']}  ({int(dev['default_samplerate'])} Hz)")
    names = list_camera_names()
    if names:
        print("\nCameras by name (CAMERA_NAME, any part of the name; auto prefers the laptop camera):")
        for n in names:
            print(f"   {n}" + ("   <- laptop camera" if any(h in n.lower() for h in BUILTIN_CAMERA_HINTS) else ""))
    print("\nCameras by OpenCV index (CAMERA_INDEX):")
    for idx in range(4):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, frame = cap.read()
            shape = f"{frame.shape[1]}x{frame.shape[0]}" if ok else "no frames (permission?)"
            print(f"   [{idx}] {shape}")
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()
    if args.list_devices:
        list_devices()
    else:
        parser.print_help()
