"""Calibration must only re-weight a pathway it actually observed."""

from backend.calibration import Session
from backend.profile import Profile
from backend.schema import FaceFrame, Hypothesis, Word

SENTENCES = ["Platform three, next train in five minutes.", "Sorry for the delay."]


def words(text: str) -> list[Word]:
    return [Word(w) for w in text.split()]


def face_track(found: bool) -> list[FaceFrame]:
    return [FaceFrame(t=i / 30, found=found, yaw=0.5 * (i % 3)) for i in range(40)]


def test_no_face_keeps_lip_weight_unchanged():
    """Wrong camera / employee out of frame: lips WER would read 1.0, which is not a measurement."""
    s = Session(SENTENCES)
    for ref in SENTENCES:
        s.add(words(ref), [], face_track(found=False))
    profile = Profile()
    before = dict(profile.weights)
    summary = s.finish(profile)
    assert profile.weights == before
    assert summary["lips_wer"] is None and summary["lip_clips_observed"] == 0
    assert profile.baseline == {}  # no face frames -> tic baseline not refitted


def test_observed_pathways_set_weights_from_accuracy():
    s = Session(SENTENCES)
    s.add(words(SENTENCES[0]), [Hypothesis("platform three next train in five minutes", -1.0)], face_track(True))
    s.add(words("sorry for delay"), [Hypothesis("sorry for the delay", -1.0)], face_track(True))
    profile = Profile()
    summary = s.finish(profile)
    assert summary["lips_wer"] == 0.0 and summary["audio_wer"] > 0
    assert profile.weights["lips"] > profile.weights["audio"]
    assert profile.baseline["calibrated"] is True
