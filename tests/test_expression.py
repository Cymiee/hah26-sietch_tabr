"""Tone-from-face estimator on synthetic blendshapes."""

from backend.expression import ExpressionEstimator
from backend.schema import FaceFrame


def face(**blend) -> FaceFrame:
    base = {"mouthSmileLeft": 0.05, "mouthSmileRight": 0.05, "browInnerUp": 0.1, "browOuterUpLeft": 0.05,
            "browOuterUpRight": 0.05, "eyeWideLeft": 0.05, "eyeWideRight": 0.05}
    return FaceFrame(t=0.0, found=True, blendshapes={**base, **blend})


def calibrated(neutral: FaceFrame | None = None) -> ExpressionEstimator:
    est = ExpressionEstimator()
    for _ in range(60):
        est.observe(neutral or face(), idle=True)
    return est


def test_neutral_face_is_neutral():
    assert calibrated().estimate([face()] * 20)["tone"] == "neutral"


def test_smile_is_warm():
    out = calibrated().estimate([face(mouthSmileLeft=0.55, mouthSmileRight=0.5)] * 20)
    assert out["tone"] == "warm" and out["intensity"] >= 0.4


def test_frown_with_sad_brows_is_apologetic():
    out = calibrated().estimate([face(mouthFrownLeft=0.3, mouthFrownRight=0.3, browInnerUp=0.45)] * 20)
    assert out["tone"] == "apologetic"


def test_lowered_brows_are_firm():
    assert calibrated().estimate([face(browDownLeft=0.4, browDownRight=0.4, noseSneerLeft=0.2)] * 20)["tone"] == "firm"


def test_wide_eyes_are_urgent():
    out = calibrated().estimate([face(eyeWideLeft=0.45, eyeWideRight=0.45, browOuterUpLeft=0.4, browOuterUpRight=0.4)] * 20)
    assert out["tone"] == "urgent"


def test_personal_baseline_absorbs_a_resting_expression():
    """Someone whose resting face already smiles is not 'warm' all the time."""
    resting = face(mouthSmileLeft=0.4, mouthSmileRight=0.4)
    assert calibrated(neutral=resting).estimate([resting] * 20)["tone"] == "neutral"


def test_speaking_frames_do_not_update_baseline():
    est = calibrated()
    before = dict(est.baseline)
    est.observe(face(mouthSmileLeft=0.9, mouthSmileRight=0.9), idle=False)
    assert est.baseline == before


def test_no_face_is_neutral():
    assert ExpressionEstimator().estimate([FaceFrame(t=0, found=False)])["tone"] == "neutral"
