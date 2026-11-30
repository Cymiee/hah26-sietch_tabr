"""End-to-end decision logic with a fake LLM (no network, no models)."""

import asyncio
import json

import numpy as np
import pytest

from backend.fusion import snap
from backend.pipeline import Layers, TurnInputs, decide
from backend.profile import Profile
from backend.schema import FaceFrame, Hypothesis, TicInterval, Word
from backend.textnorm import normalize


class FakeLLM:
    """Stands in for LLMClient: returns a canned reply (or hangs)."""

    configured = True

    def __init__(self, reply: dict | None = None, delay: float = 0.0, raw: str | None = None, timeout_s: float = 2.0):
        self.reply, self.delay, self.raw, self.timeout_s = reply, delay, raw, timeout_s
        self.calls = 0
        self.last_user = ""

    async def complete_json(self, system: str, user: str, max_tokens=None, model=None) -> str:
        self.calls += 1
        self.last_user = user
        await asyncio.sleep(self.delay)
        return self.raw if self.raw is not None else json.dumps(self.reply)


def asr(text: str, confs=None, t0: float = 0.2, step: float = 0.35) -> list[Word]:
    ws = text.split()
    confs = confs or [0.9] * len(ws)
    return [Word(w, t0 + i * step, t0 + i * step + 0.3, c) for i, (w, c) in enumerate(zip(ws, confs))]


def faces(n: int = 75) -> list[FaceFrame]:
    return [FaceFrame(t=i / 25, found=True, mouth_open=0.1 + 0.05 * np.sin(i / 2)) for i in range(n)]


def speechy_audio(seconds: float = 3.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    env = (np.sin(2 * np.pi * 2 * t) > 0).astype(float)
    return (env * 8000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


def inputs(asr_words, hyps, tics=(), question="") -> TurnInputs:
    return TurnInputs(id=1, t0=0.0, t1=3.0, asr_words=list(asr_words), lip_hyps=list(hyps), faces=faces(),
                      audio=speechy_audio(), sample_rate=16000, tics=list(tics), customer_question=question)


HYPS = [Hypothesis("platform three next train in five minutes", -3.0, 0.6, 0.6),
        Hypothesis("platform three text train in five minutes", -4.0, 0.3, 0.5),
        Hypothesis("platform free next rain in five minute", -5.0, 0.1, 0.4)]


def run(coro):
    return asyncio.run(coro)


def test_consensus_fixes_asr_error_with_lips():
    words = asr("Platform tree, next train in 5 minutes.", [0.95, 0.35, 0.9, 0.9, 0.9, 0.9, 0.9])
    res = run(decide(inputs(words, HYPS), Profile(), llm=None, layers=Layers(llm=False, snap=False)))
    assert normalize(res.text) == "platform three next train in five minutes"


def test_llm_reply_is_used_and_grounded():
    llm = FakeLLM({"text": "Platform three, next train in five minutes.", "unsure": [], "confidence": 0.9, "source": "both"})
    res = run(decide(inputs(asr("Platform 3 next train in 5 minutes"), HYPS), Profile(), llm))
    assert res.text == "Platform three, next train in five minutes."
    assert res.unsure == []
    assert res.confidence >= 0.7 and res.auto_speak
    assert llm.calls == 1


def test_hallucinated_word_is_flagged_unsure_and_lowers_confidence():
    reply = "Platform three, next train in five minutes, enjoy Paris."
    llm = FakeLLM({"text": reply, "unsure": [], "confidence": 0.95, "source": "both"})
    res = run(decide(inputs(asr("Platform 3 next train in 5 minutes"), HYPS), Profile(), llm, Layers(snap=False)))
    words = res.text.split()
    assert words.index("Paris.") in res.unsure
    assert res.confidence < 0.95


def test_tic_word_removed_before_llm_and_reported():
    words = asr("Change at hey BurJuman for the Green Line")
    tic = TicInterval(words[2].start, words[2].end, 2.0, "head")
    llm = FakeLLM({"text": "Change at BurJuman for the Green Line.", "unsure": [], "confidence": 0.9, "source": "audio"})
    profile = Profile(lexicon=[{"word": "hey", "mode": "tic_only"}])
    res = run(decide(inputs(words, [], tics=[tic]), profile, llm))
    assert "hey" not in json.loads(llm.last_user)["audio_words"].__str__()
    assert res.deleted == ["hey"]
    assert "hey" not in res.text.lower()


def test_llm_reintroducing_tic_word_is_removed_by_guard():
    words = asr("Change at hey BurJuman for the Green Line")
    tic = TicInterval(words[2].start, words[2].end, 2.0, "head")
    llm = FakeLLM({"text": "Change at hey BurJuman for the Green Line.", "unsure": [], "confidence": 0.9, "source": "audio"})
    res = run(decide(inputs(words, [], tics=[tic]), Profile(lexicon=[{"word": "hey", "mode": "tic_only"}]), llm))
    assert res.text == "Change at BurJuman for the Green Line."
    assert res.deleted == ["hey"]


def test_tic_only_word_outside_tic_is_kept():
    words = asr("Hey welcome to Dubai Metro")
    llm = FakeLLM({"text": "Hey, welcome to Dubai Metro.", "unsure": [], "confidence": 0.9, "source": "audio"})
    res = run(decide(inputs(words, [], tics=[TicInterval(2.5, 2.7, 1.5, "face")]),
                     Profile(lexicon=[{"word": "hey", "mode": "tic_only"}]), llm))
    assert res.text == "Hey, welcome to Dubai Metro."
    assert res.deleted == []


def test_llm_timeout_falls_back_to_consensus():
    llm = FakeLLM({"text": "x", "unsure": [], "confidence": 1, "source": "both"}, delay=1.0, timeout_s=0.2)
    res = run(decide(inputs(asr("Platform 3 next train in 5 minutes"), HYPS), Profile(), llm))
    assert res.fusion["fallback_reason"] == "llm_timeout"
    assert normalize(res.text) == "platform three next train in five minutes"


def test_bad_json_retried_then_falls_back():
    llm = FakeLLM(raw="Sure! The sentence is platform three.")
    res = run(decide(inputs(asr("Platform 3 next train in 5 minutes"), HYPS), Profile(), llm))
    assert llm.calls == 2
    assert res.fusion["fallback_reason"].startswith("bad_json")
    assert res.text


def test_silent_mouthing_uses_lips_only():
    llm = FakeLLM({"text": "Platform three, next train in five minutes.", "unsure": [], "confidence": 0.8, "source": "lips"})
    inp = inputs([], HYPS)
    inp.audio = np.zeros(48000, dtype=np.int16)
    res = run(decide(inp, Profile(), llm))
    assert res.weights["lips"] == 1.0
    assert res.mode == "silent"
    assert res.text == "Platform three, next train in five minutes."


def test_stutter_filter_applied_after_fusion():
    llm = FakeLLM({"text": "The p-p-platform is on the the the left.", "unsure": [], "confidence": 0.9, "source": "audio"})
    res = run(decide(inputs(asr("The p-p-platform is on the the the left"), []), Profile(stutter_filter=True), llm))
    assert res.text == "The platform is on the left."


def test_audio_only_and_lips_only_layers():
    words = asr("Platform tree next train in 5 minutes")
    a = run(decide(inputs(words, HYPS), Profile(), None, Layers(lips=False)))
    l = run(decide(inputs(words, HYPS), Profile(), None, Layers(audio=False)))
    assert a.text.lower().startswith("platform tree")
    assert l.text.lower().startswith("platform three next train")


@pytest.mark.parametrize("out,unsure,expected", [
    ("Platform tree, next train in five minutes.", [1], "Platform three, next train in five minutes."),
    ("Platform tree, next train in five minutes.", [], None),  # differing word not unsure -> no snap
    ("Your Nol card has nine dirhams left.", [4], None),  # numbers are kept, so nothing changes
])
def test_phrase_snapping(out, unsure, expected):
    text, phrase = snap(out, unsure, 85)
    if expected is None:
        assert phrase is None
    else:
        assert text == expected


class HedgeLLM:
    """Primary model is slow, fallback is fast (free-tier tail latency)."""

    configured = True
    timeout_s = 2.0
    fallback_models = ["backup"]

    def __init__(self, primary_delay: float, backup_delay: float = 0.1):
        self.delays = {None: primary_delay, "backup": backup_delay}
        self.calls: list[str | None] = []

    async def complete_json(self, system, user, max_tokens=None, model=None):
        self.calls.append(model)
        await asyncio.sleep(self.delays[model])
        return json.dumps({"text": f"Answer from {model or 'primary'}.", "unsure": [], "confidence": 0.9, "source": "both"})


def test_slow_primary_is_hedged_and_fast_backup_wins():
    from backend.fusion import llm_decode

    llm = HedgeLLM(primary_delay=1.6)
    t = asyncio.run(asyncio.wait_for(llm_decode(llm, "s", "u", hedge_after_s=0.3), 3))
    data, _, reason = t
    assert reason is None and data["text"] == "Answer from backup."
    assert llm.calls == [None, "backup"]


def test_fast_primary_is_not_hedged():
    from backend.fusion import llm_decode

    llm = HedgeLLM(primary_delay=0.05)
    data, _, _ = asyncio.run(llm_decode(llm, "s", "u", hedge_after_s=0.3))
    assert data["text"] == "Answer from primary." and llm.calls == [None]


def test_vsr_length_bucket_padding_repeats_last_frame():
    import torch

    from backend.vsr import BUCKET, LipReader

    x = torch.arange(13, dtype=torch.float32).view(1, 13, 1, 1).expand(1, 13, 2, 2)
    y = LipReader.pad_to_bucket(x)
    assert y.shape[1] % BUCKET == 0 and y.shape[1] - 13 < BUCKET
    assert torch.equal(y[:, 13:], x[:, -1:].expand(-1, y.shape[1] - 13, -1, -1))


# --- regressions from live testing (utterances 0074-0081) ---------------------------------------
WAH = [Hypothesis("wah wah wah wah wah wah wah wah wah wah wah wah wah wah ya", -2.0, 0.84, 0.7)]


def test_llm_substituting_a_bank_phrase_is_rejected():
    """ASR heard the sentence; the LLM answered with an unrelated phrase-bank sentence."""
    words = asr("One entrepreneur's take on self-awareness.", [0.9] * 5)
    llm = FakeLLM({"text": "Platform one, towards Centrepoint.", "unsure": [], "confidence": 0.9, "source": "bank"})
    res = run(decide(inputs(words, WAH), Profile(), llm, Layers(snap=False)))
    assert res.fusion["fallback_reason"].startswith("unfaithful_llm")
    assert "centrepoint" not in normalize(res.text)
    assert "entrepreneur" in normalize(res.text)


def test_looping_lip_output_is_not_trusted():
    words = asr("One entrepreneur's take on self-awareness.", [0.9] * 5)
    res = run(decide(inputs(words, WAH), Profile(), None, Layers(llm=False, snap=False)))
    assert res.quality["lips_degenerate"] is True
    assert res.weights["audio"] > 0.8
    assert "wah" not in normalize(res.text)


def test_phrase_bank_words_nobody_observed_are_unsure():
    reply = "Platform three, next train in five minutes from Union."
    llm = FakeLLM({"text": reply, "unsure": [], "confidence": 0.9, "source": "both"})
    res = run(decide(inputs(asr("Platform 3 next train in 5 minutes"), HYPS), Profile(), llm, Layers(snap=False)))
    words = res.text.split()
    assert words.index("Union.") in res.unsure


def test_stutter_filter_keeps_an_intended_double():
    llm = FakeLLM({"text": "Seashells, seashells by the seashore.", "unsure": [], "confidence": 0.9, "source": "audio"})
    res = run(decide(inputs(asr("Seashells, seashells by the seashore."), []), Profile(stutter_filter=True), llm))
    assert res.text == "Seashells, seashells by the seashore."
