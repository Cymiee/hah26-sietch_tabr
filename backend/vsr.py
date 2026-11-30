"""Lip reading: Auto-AVSR visual speech recognition (LRS3, 19.1% WER) via Chaplin.

We reuse Chaplin's packaging of the Auto-AVSR model (``third_party/chaplin``,
pinned git submodule) but replace its runtime around the model:

* No second face-detection pass: mouth crops are aligned with the 4 stable
  points our live Face Landmarker already produced during capture.
* No Ollama correction step: our multimodal fusion does that job.
* N-best output: Chaplin keeps only the 1-best beam; we return the top-k
  hypotheses with calibrated scores so fusion can reason over alternatives.
* Hybrid placement on Apple Silicon: the visual encoder (3D-CNN + ResNet-18
  front-end and 12 conformer blocks, 182M params) runs on the GPU via MPS,
  ~5x faster than CPU and numerically identical (max |diff| 4e-5); the beam
  search (many tiny sequential ops) stays on CPU where launch overhead is lower.
* Model loaded once, warmed up at startup, run in a worker thread.
"""

from __future__ import annotations

import logging
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from backend.config import SETTINGS
from backend.schema import Hypothesis

log = logging.getLogger(__name__)

_MEAN, _STD = 0.421, 0.165  # LRS3 grayscale normalisation used by Auto-AVSR
_CROP = 88
# MPS compiles kernels per input shape: the first clip of a new length is ~4x slower. Clips are padded
# (last frame repeated, <= 0.28 s) to a multiple of BUCKET frames, and all buckets are pre-compiled.
BUCKET = 8
WARM_BUCKETS = [*range(48, 129, BUCKET), *range(16, 48, BUCKET), *range(136, 201, BUCKET)]  # common lengths first


def _ensure_chaplin_on_path() -> None:
    chaplin = SETTINGS.chaplin_dir
    if not (chaplin / "pipelines" / "model.py").exists():
        raise RuntimeError(
            f"Chaplin not found at {chaplin}. Run: git submodule update --init --recursive"
        )
    if str(chaplin) not in sys.path:
        sys.path.insert(0, str(chaplin))


def pick_device(pref: str = "auto") -> torch.device:
    """Device for the visual encoder (the heavy, parallel part of the model)."""
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _softmax(xs: list[float]) -> list[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]


class LipReader:
    """Thread-safe wrapper: ``infer(frames, keypoints) -> list[Hypothesis]``."""

    def __init__(
        self,
        device: str | None = None,
        beam_size: int | None = None,
        nbest: int | None = None,
        lm_weight: float | None = None,
    ) -> None:
        self.device = pick_device(device or SETTINGS.vsr_device)  # encoder device
        # Beam search shares the encoder's device only on CUDA; on MPS/CPU it runs on CPU.
        self.search_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        self.beam_size = beam_size or SETTINGS.vsr_beam_size
        self.nbest = nbest or SETTINGS.vsr_nbest
        self.lm_weight = SETTINGS.vsr_lm_weight if lm_weight is None else lm_weight
        self._lock = threading.Lock()
        self._model = None
        self._beam = None
        self._tokens: list[str] = []
        self._video_process = None
        self.load_seconds = 0.0
        self.last_timing: dict[str, int] = {}  # ms per stage of the last inference

    # ------------------------------------------------------------------ setup
    def load(self) -> LipReader:
        if self._model is not None:
            return self
        _ensure_chaplin_on_path()
        for path in (SETTINGS.vsr_model_path, SETTINGS.vsr_model_conf):
            if not Path(path).exists():
                raise FileNotFoundError(f"{path} missing. Run: python scripts/download_models.py")

        from pipelines.detectors.mediapipe.video_process import VideoProcess
        from pipelines.model import AVSR

        use_lm = self.lm_weight > 0 and SETTINGS.lm_model_path.exists()
        t = time.perf_counter()
        avsr = AVSR(
            "video",
            str(SETTINGS.vsr_model_path),
            str(SETTINGS.vsr_model_conf),
            rnnlm=str(SETTINGS.lm_model_path) if use_lm else None,
            rnnlm_conf=str(SETTINGS.lm_model_conf) if use_lm else None,
            penalty=0.0,
            ctc_weight=SETTINGS.vsr_ctc_weight,
            lm_weight=self.lm_weight if use_lm else 0.0,
            beam_size=self.beam_size,
            device=self.search_device,
        )
        avsr.model.encoder.to(self.device)
        self._model = avsr.model
        self._beam = avsr.beam_search
        self._tokens = avsr.token_list
        self._video_process = VideoProcess(convert_gray=True)
        self.load_seconds = time.perf_counter() - t
        log.info(
            "VSR loaded in %.1fs (encoder=%s, search=%s, beam=%d, lm=%s)",
            self.load_seconds, self.device, self.search_device, self.beam_size, use_lm,
        )
        return self

    def warmup(self, frames: int = 56) -> float:
        """Run one inference on a synthetic clip so first real call is not slow."""
        self.load()
        clip = torch.zeros(1, frames, _CROP, _CROP)
        t = time.perf_counter()
        with self._lock, torch.inference_mode():
            self._beam(self._encode(clip))
        return time.perf_counter() - t

    def warm_buckets(self, buckets: list[int] | None = None) -> float:
        """Pre-compile the encoder for every length bucket (run in a background thread at startup).

        Each bucket takes the lock separately, so a live request waits for at most one step.
        """
        if self.device.type != "mps":
            return 0.0
        t = time.perf_counter()
        for n in buckets or WARM_BUCKETS:
            with self._lock, torch.inference_mode():
                self._encode(torch.zeros(1, n, _CROP, _CROP))
        return time.perf_counter() - t

    def ping(self) -> None:
        """Tiny encoder pass to keep the GPU clocked up while the employee is still speaking.

        Measured on M1: the first encode after 3 s idle took 306 ms vs 140-147 ms with a ping every 250 ms.
        Skipped if a real inference holds the model.
        """
        if self.device.type != "mps" or self._model is None or not self._lock.acquire(blocking=False):
            return
        try:
            with torch.inference_mode():
                self._encode(torch.zeros(1, 16, _CROP, _CROP))
        finally:
            self._lock.release()

    @staticmethod
    def pad_to_bucket(x: torch.Tensor) -> torch.Tensor:
        """(1, T, H, W) -> (1, T', H, W) with T' a multiple of BUCKET, repeating the last frame."""
        t = x.shape[1]
        extra = (-t) % BUCKET
        if extra == 0:
            return x
        return torch.cat([x, x[:, -1:].expand(-1, extra, -1, -1)], dim=1)

    # ------------------------------------------------------------ preprocessing
    def preprocess(self, frames_bgr: list[np.ndarray], keypoints: list[np.ndarray | None]) -> torch.Tensor:
        """Align + crop mouth ROIs -> normalised (1, T, 88, 88) tensor.

        Frames where the face was not found are filled by linear interpolation
        of neighbouring keypoints (Auto-AVSR's own strategy).
        """
        import cv2

        self.load()
        if not any(k is not None for k in keypoints):
            raise ValueError("no face found in any frame")
        # Chaplin's VideoProcess expects RGB frames and a list of (4, 2) arrays or None.
        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
        lms = [None if k is None else np.asarray(k, dtype=np.float32).copy() for k in keypoints]
        crops = self._video_process(np.stack(rgb), lms)  # (T, 96, 96) uint8
        if crops is None:
            raise ValueError("mouth crop failed")
        x = torch.from_numpy(np.asarray(crops)).float().div_(255.0)
        off = (x.shape[-1] - _CROP) // 2
        x = x[:, off : off + _CROP, off : off + _CROP]
        x = (x - _MEAN) / _STD
        return x.unsqueeze(0)  # (C=1, T, H, W)

    # ----------------------------------------------------------------- decode
    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        enc = self._model.encode(x.to(self.device))
        return enc.to(self.search_device)

    def _decode(self, x: torch.Tensor) -> list[Hypothesis]:
        if self.device.type == "mps":
            x = self.pad_to_bucket(x)
        t_wait = time.perf_counter()
        with self._lock, torch.inference_mode():
            t0 = time.perf_counter()
            enc = self._encode(x)
            t1 = time.perf_counter()
            hyps = self._beam(enc)[: self.nbest]
            t2 = time.perf_counter()
        self.last_timing.update(lock_wait=int((t0 - t_wait) * 1000), encoder=int((t1 - t0) * 1000),
                                beam=int((t2 - t1) * 1000), frames=int(x.shape[1]))
        out: list[Hypothesis] = []
        for h in hyps:
            ids = [int(i) for i in h.yseq.tolist()[1:]]  # drop <sos>
            toks = [self._tokens[i] for i in ids if self._tokens[i] != "<eos>"]
            text = "".join(toks).replace("▁", " ").strip().lower()
            n = max(1, len(ids))
            dec = float(h.scores.get("decoder", h.score)) if h.scores else float(h.score)
            out.append(Hypothesis(text=text, score=float(h.score), token_conf=math.exp(dec / n)))
        # Merge duplicates (different token paths, same words) keeping the best score.
        seen: dict[str, Hypothesis] = {}
        for hyp in out:
            if hyp.text and (hyp.text not in seen or hyp.score > seen[hyp.text].score):
                seen[hyp.text] = hyp
        uniq = sorted(seen.values(), key=lambda h: h.score, reverse=True)
        for hyp, p in zip(uniq, _softmax([h.score for h in uniq])):
            hyp.prob = p
        return uniq

    def infer(self, frames_bgr: list[np.ndarray], keypoints: list[np.ndarray | None]) -> list[Hypothesis]:
        """Top-k lip-reading hypotheses for a 25 fps clip, best first."""
        t = time.perf_counter()
        x = self.preprocess(frames_bgr, keypoints)
        self.last_timing = {"crop": int((time.perf_counter() - t) * 1000)}
        return self._decode(x)

    def infer_video(self, path: str | Path) -> list[Hypothesis]:
        """Convenience path for saved clips: track faces, then infer."""
        from backend.capture import read_video
        from backend.face import track_frames

        frames, times = read_video(path)
        faces = track_frames(frames, times)
        return self.infer(frames, [f.keypoints if f.found else None for f in faces])
