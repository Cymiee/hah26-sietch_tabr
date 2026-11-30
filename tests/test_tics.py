"""Motor-tic detector on synthetic 30 fps face tracks."""

import numpy as np

from backend.schema import FaceFrame, TicInterval
from backend.tics import Baseline, LiveTicDetector, detect_tics, fit_baseline, merge_intervals, tic_fraction

FPS = 30.0


def track(seconds: float = 3.0, yaw=None, blend=None, noise: float = 0.3, seed: int = 0) -> list[FaceFrame]:
    """A talking face: small natural head motion + landmark jitter + per-frame overrides."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FPS)
    frames = []
    for i in range(n):
        t = i / FPS
        y = 2.0 * np.sin(2 * np.pi * 0.5 * t) + rng.normal(0, noise)
        p = 1.5 * np.sin(2 * np.pi * 0.7 * t) + rng.normal(0, noise)
        bs = {"eyeSquintLeft": 0.1, "eyeSquintRight": 0.1, "browInnerUp": 0.1 + 0.05 * np.sin(4 * t)}
        if yaw is not None:
            y += yaw(t)
        if blend is not None:
            bs.update(blend(t))
        frames.append(FaceFrame(t=t, found=True, yaw=y, pitch=p, roll=0.0, blendshapes=bs))
    return frames


def calibrated() -> Baseline:
    """~12 s of calibration speech, like the real 10-sentence calibration."""
    return fit_baseline([track(4.0, seed=s) for s in (100, 101, 102)])


def test_normal_talking_has_no_tics():
    baseline = calibrated()
    for seed in range(5):
        assert detect_tics(track(10.0, seed=seed), baseline, k=4.0) == []


def test_head_jerk_detected():
    # 25 degree yaw jerk over ~100 ms at t = 1.5 s, then held
    def jerk(t):
        return 25.0 * min(1.0, max(0.0, (t - 1.5) / 0.1))

    tics = detect_tics(track(3.0, yaw=jerk), calibrated(), k=4.0)
    assert len(tics) == 1
    tic = tics[0]
    assert tic.source == "head"
    assert 1.4 <= tic.t0 <= 1.55 and 1.5 <= tic.t1 <= 1.7
    assert tic.severity > 1.0


def test_hard_eye_squeeze_detected_as_face_tic():
    def squeeze(t):
        on = 1.0 <= t < 1.3
        return {"eyeBlinkLeft": 0.95 if on else 0.05, "eyeBlinkRight": 0.95 if on else 0.05,
                "eyeSquintLeft": 0.9 if on else 0.1, "eyeSquintRight": 0.9 if on else 0.1,
                "noseSneerLeft": 0.6 if on else 0.0}

    tics = detect_tics(track(3.0, blend=squeeze), calibrated(), k=4.0)
    assert any(t.source == "face" and 0.9 <= t.t0 <= 1.1 for t in tics)


def test_normal_blinks_are_not_tics():
    def blinks(t):  # one ordinary blink every 1.2 s, no squint
        return {"eyeBlinkLeft": 0.9 if (t % 1.2) < 0.1 else 0.05, "eyeBlinkRight": 0.9 if (t % 1.2) < 0.1 else 0.05}

    assert detect_tics(track(4.0, blend=blinks), calibrated(), k=4.0) == []


def test_rapid_blink_burst_is_a_tic():
    def burst(t):  # 4 blinks within ~0.8 s
        on = 1.0 <= t < 1.8 and ((t - 1.0) % 0.2) < 0.07
        return {"eyeBlinkLeft": 0.95 if on else 0.05, "eyeBlinkRight": 0.95 if on else 0.05}

    tics = detect_tics(track(3.0, blend=burst), calibrated(), k=4.0)
    assert any(t.source == "face" for t in tics)


def test_single_frame_glitch_is_not_a_tic():
    def glitch(t):
        return 30.0 if abs(t - 1.5) < 0.5 / FPS else 0.0

    assert detect_tics(track(3.0, yaw=glitch), calibrated(), k=4.0) == []


def test_missing_face_frames_do_not_create_tics():
    frames = track(3.0)
    for f in frames[40:50]:
        f.found = False
        f.yaw = 0.0 if f.found else 80.0  # garbage pose while not tracked
    assert detect_tics(frames, calibrated(), k=4.0) == []


def test_higher_sensitivity_threshold_reduces_detections():
    def nod(t):
        return 8.0 * np.exp(-((t - 1.5) ** 2) / 0.003)

    low_k = detect_tics(track(3.0, yaw=nod), calibrated(), k=2.0)
    high_k = detect_tics(track(3.0, yaw=nod), calibrated(), k=12.0)
    assert len(low_k) >= len(high_k)


def test_merge_close_intervals():
    ivs = [TicInterval(1.0, 1.1, 1.2, "head"), TicInterval(1.15, 1.3, 2.0, "head"), TicInterval(1.15, 1.3, 1.5, "face")]
    merged = merge_intervals(ivs, gap=0.1)
    head = [i for i in merged if i.source == "head"]
    assert len(head) == 1 and head[0].t0 == 1.0 and head[0].t1 == 1.3 and head[0].severity == 2.0
    assert len(merged) == 2


def test_tic_fraction_handles_overlap():
    ivs = [TicInterval(1.0, 2.0, 1, "head"), TicInterval(1.5, 2.5, 1, "face")]
    assert abs(tic_fraction(ivs, 0.0, 5.0) - 0.3) < 1e-9


def test_baseline_roundtrip():
    b = calibrated()
    assert Baseline.from_dict(b.to_dict()).std == b.std


def test_live_detector_emits_each_tic_once():
    def jerk(t):
        return 25.0 if t >= 1.5 else 0.0

    det = LiveTicDetector(calibrated(), k=4.0)
    events = []
    for f in track(3.0, yaw=jerk):
        events += det.update(f)
    assert len(events) == 1 and events[0].source == "head"
