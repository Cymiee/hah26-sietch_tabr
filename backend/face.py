"""Face tracking with MediaPipe Tasks Face Landmarker.

One landmarker call per camera frame gives us everything the rest of the
pipeline needs, so the face is analysed exactly once:

* ``keypoints`` - the 4 stable points Auto-AVSR uses to align and crop the
  mouth (centroids of the iBUG-68 eye contours, nose base and lips), computed
  from the 478-point mesh. This replaces Chaplin's separate face-detection
  pass, so lip reading can start the moment push-to-talk is released.
* head pose (yaw / pitch / roll) and the raw rotation, for motor-tic detection.
* 52 ARKit-style blendshapes, for upper-face tic detection.
* ``mouth_open`` - inner-lip aperture / inter-ocular distance, used for visual
  voice-activity detection and audio-visual sync scoring.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from backend.config import SETTINGS
from backend.schema import FaceFrame

log = logging.getLogger(__name__)

# MediaPipe face-mesh indices approximating the iBUG-68 groups used by the
# Auto-AVSR mean face: 36-41 (subject's right eye), 42-47 (left eye),
# 31-35 (nose base), 48-67 (outer + inner lip contour).
_RIGHT_EYE = [33, 160, 158, 133, 153, 144]
_LEFT_EYE = [362, 385, 387, 263, 373, 380]
_NOSE_BASE = [98, 97, 2, 326, 327]
_LIPS = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 78, 81, 13, 311, 308, 402, 14, 178]
_INNER_UPPER_LIP, _INNER_LOWER_LIP = 13, 14
# Face-oval contour (MediaPipe mesh indices), sent to the frontend for the tracking overlay.
_FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
    149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)


def keypoints_from_landmarks(points_px: np.ndarray) -> np.ndarray:
    """(478, 2) pixel landmarks -> (4, 2) stable points [r_eye, l_eye, nose, mouth]."""
    return np.stack(
        [
            points_px[_RIGHT_EYE].mean(axis=0),
            points_px[_LEFT_EYE].mean(axis=0),
            points_px[_NOSE_BASE].mean(axis=0),
            points_px[_LIPS].mean(axis=0),
        ]
    ).astype(np.float32)


def mouth_open_ratio(points_px: np.ndarray, keypoints: np.ndarray) -> float:
    inter_ocular = float(np.linalg.norm(keypoints[0] - keypoints[1]))
    if inter_ocular < 1e-6:
        return 0.0
    aperture = float(np.linalg.norm(points_px[_INNER_UPPER_LIP] - points_px[_INNER_LOWER_LIP]))
    return aperture / inter_ocular


def pose_from_matrix(matrix: np.ndarray) -> tuple[float, float, float]:
    """4x4 facial transformation matrix -> (yaw, pitch, roll) in degrees."""
    rot = np.asarray(matrix, dtype=np.float64)[:3, :3]
    # The matrix may carry a uniform scale; normalise columns to get a pure rotation.
    rot = rot / np.linalg.norm(rot, axis=0, keepdims=True)
    pitch, yaw, roll = Rotation.from_matrix(rot).as_euler("xyz", degrees=True)
    return float(yaw), float(pitch), float(roll)


class FaceTracker:
    """Stateful wrapper around a VIDEO-mode Face Landmarker (one per stream)."""

    def __init__(self, model_path: Path | None = None) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_path = Path(model_path or SETTINGS.face_model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Face Landmarker model not found at {model_path}. Run: python scripts/download_models.py"
            )
        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def process(self, frame_bgr: np.ndarray, t: float) -> FaceFrame:
        """Analyse one BGR frame captured at monotonic time ``t`` (seconds)."""
        # VIDEO mode requires strictly increasing integer timestamps.
        ts_ms = max(int(t * 1000), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ts_ms)
        if not result.face_landmarks:
            return FaceFrame(t=t, found=False)

        h, w = frame_bgr.shape[:2]
        pts = np.array([(lm.x * w, lm.y * h) for lm in result.face_landmarks[0]], dtype=np.float32)
        keypoints = keypoints_from_landmarks(pts)

        yaw = pitch = roll = 0.0
        if result.facial_transformation_matrixes:
            yaw, pitch, roll = pose_from_matrix(result.facial_transformation_matrixes[0])

        blend = {}
        if result.face_blendshapes:
            blend = {c.category_name: float(c.score) for c in result.face_blendshapes[0]}

        return FaceFrame(
            t=t,
            found=True,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            blendshapes=blend,
            keypoints=keypoints,
            mouth_open=mouth_open_ratio(pts, keypoints),
            overlay={
                "head": [[round(float(pts[i][0] / w), 4), round(float(pts[i][1] / h), 4)] for i in _FACE_OVAL],
                "lips": [[round(float(pts[i][0] / w), 4), round(float(pts[i][1] / h), 4)]
                         for i in _LIPS[:12]],
            },
        )

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> FaceTracker:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def track_frames(frames: list[np.ndarray], times: list[float]) -> list[FaceFrame]:
    """Offline helper: run a fresh tracker over a list of frames (used by replay)."""
    with FaceTracker() as tracker:
        return [tracker.process(f, t) for f, t in zip(frames, times)]
