"""One push-to-talk turn: evidence in, final sentence out.

Shared by the live server and the offline replay (eval/replay.py), so the
numbers in the evaluation table come from exactly the code that runs on stage.

    ASR words ──> tic-lexicon clean-up (deterministic, pre-fusion)
    lip n-best ─> remove tic words heard by ASR
                     │
    quality ───> effective weights ──> confusion network ──> fusion (LLM | consensus)
                                                                  │
               timestamps mapped back from ASR ──> clean-up again (guard) + stutter filter
                                                                  │
                                                      confidence gate -> sentence
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np

from backend.align import align_words, build_network
from backend.cleanup import clean, lexicon_mask, norm, parse_lexicon, tidy_sentence
from backend.fusion import Evidence, FusionResult, LLMClient, fuse
from backend.profile import Profile
from backend.quality import Quality, assess
from backend.schema import FaceFrame, Hypothesis, TicInterval, Word
from backend.textnorm import tokens


@dataclass
class Layers:
    """Ablation switches (eval/replay.py turns these on one at a time)."""

    audio: bool = True
    lips: bool = True
    llm: bool = True
    context: bool = True
    snap: bool = True

    @property
    def name(self) -> str:
        if not self.lips:
            return "audio_only"
        if not self.audio:
            return "lips_only"
        if not self.llm:
            return "consensus"
        return "fusion" + ("+context" if self.context else "") + ("+snap" if self.snap else "")


@dataclass
class TurnInputs:
    id: int
    t0: float
    t1: float
    asr_words: list[Word]
    lip_hyps: list[Hypothesis]
    faces: list[FaceFrame]
    audio: np.ndarray
    sample_rate: int
    tics: list[TicInterval]
    customer_question: str = ""


@dataclass
class TurnResult:
    id: int
    text: str
    deleted: list[str]
    unsure: list[int]
    confidence: float
    auto_speak: bool
    weights: dict[str, float]
    mode: str
    provenance: list[str] = field(default_factory=list)
    disfluencies: list[str] = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    fusion: dict = field(default_factory=dict)
    layers: str = ""

    def to_message(self, timings: dict | None = None) -> dict:
        """The websocket ``sentence`` message (contract fields + additive extras)."""
        return {
            "type": "sentence",
            "id": self.id,
            "text": self.text,
            "deleted": self.deleted,
            "unsure": self.unsure,
            "confidence": self.confidence,
            "auto_speak": self.auto_speak,
            "timings": timings or {},
            # additive fields (safe for clients that ignore unknown keys)
            "weights": self.weights,
            "mode": self.mode,
            "provenance": self.provenance,
        }

    def to_dict(self) -> dict:
        return asdict(self)


def _strip_words(text: str, banned: Counter) -> str:
    """Remove up to banned[w] occurrences of each word from a normalised hypothesis."""
    budget = Counter(banned)
    out = []
    for w in text.split():
        if budget[w] > 0:
            budget[w] -= 1
            continue
        out.append(w)
    return " ".join(out)


async def decide(inp: TurnInputs, profile: Profile, llm: LLMClient | None, layers: Layers | None = None) -> TurnResult:
    layers = layers or Layers()
    lexicon = parse_lexicon(profile.lexicon)
    always_words = Counter({e.phrase[0]: 10**6 for e in lexicon if e.mode == "always" and len(e.phrase) == 1})

    # 1. Pre-fusion clean-up of the timed ASR evidence (tic words never reach the LLM).
    asr_all = inp.asr_words if layers.audio else []
    mask = lexicon_mask(asr_all, lexicon, inp.tics)
    asr_kept = [w for w, m in zip(asr_all, mask) if not m]
    pre_deleted = [norm(w.text) for w, m in zip(asr_all, mask) if m]

    # 2. Lip hypotheses: drop always-lexicon words and the tic words the ASR heard.
    hyps = inp.lip_hyps if layers.lips else []
    banned = always_words + Counter(pre_deleted)
    lip_hyps = [(_strip_words(h.text, banned), h.prob) for h in hyps]
    lip_hyps = [(t, p) for t, p in lip_hyps if t]

    # 3. Signal quality -> effective weights.
    q: Quality = assess(asr_kept, inp.audio, inp.sample_rate, inp.faces, hyps, inp.tics, inp.t0, inp.t1,
                        profile.weights)
    if not layers.lips:
        q.w_audio, q.w_lips = 1.0, 0.0
    if not layers.audio:
        q.w_audio, q.w_lips = 0.0, 1.0

    # 4. Confusion network over normalised words.
    asr_norm: list[tuple[str, float]] = []
    for w in asr_kept:
        for tok in tokens(w.text):
            asr_norm.append((tok, w.confidence))
    net = build_network(asr_norm, [(t.split(), p) for t, p in lip_hyps], q.w_audio, q.w_lips)

    ev = Evidence(
        asr_words=asr_norm,
        lip_hyps=lip_hyps,
        network=net,
        w_audio=q.w_audio,
        w_lips=q.w_lips,
        quality={k: v for k, v in q.to_dict().items() if k not in ("w_audio", "w_lips")},
        tics=[{"t": round(t.t0 - inp.t0, 2), "dur": round(t.t1 - t.t0, 2), "severity": t.severity, "source": t.source}
              for t in inp.tics],
        customer_question=inp.customer_question,
        removed_tic_words=pre_deleted,
        stutter_filter=profile.stutter_filter,
        use_context=layers.context,
    )

    # 5. Single-modality layers are reported raw (that is what the ablation measures).
    if not (layers.audio and layers.lips):
        if layers.audio:
            text = " ".join(w.text for w in asr_kept)
            fr = FusionResult(text=text, unsure=[], confidence=q.asr_conf, source="audio")
        else:
            text = lip_hyps[0][0] if lip_hyps else ""
            fr = FusionResult(text=text, unsure=[], confidence=hyps[0].token_conf if hyps else 0.0, source="lips")
    else:
        fr = await fuse(ev, llm if layers.llm else None, snap_enabled=layers.snap)

    # 6. Post-fusion guard: map times back from ALL ASR words (incl. removed ones), clean again.
    out_words = fr.text.split()
    asr_tok = [(tokens(w.text) or [""])[0] for w in asr_all]
    out_tok = [(tokens(w) or [""])[0] for w in out_words]
    timed: list[Word] = []
    for w, j in zip(out_words, align_words(asr_tok, out_tok)):
        src = asr_all[j] if j is not None else None
        timed.append(Word(w, src.start if src else None, src.end if src else None, src.confidence if src else 1.0))
    cleaned = clean(timed, lexicon, inp.tics, stutter_filter=profile.stutter_filter)

    deleted = list((Counter(pre_deleted) | Counter(cleaned.deleted)).elements())
    keep_pos = {old: new for new, old in enumerate(cleaned.kept_index)}
    unsure = sorted(keep_pos[i] for i in fr.unsure if i in keep_pos)
    provenance = [fr.provenance[i] for i in cleaned.kept_index if i < len(fr.provenance)]

    text = tidy_sentence(cleaned.text)
    if fr.text.rstrip()[-1:] in ".?!" and text and text[-1] not in ".?!":
        text = text.rstrip(",;:") + fr.text.rstrip()[-1]

    confidence = fr.confidence if text else 0.0
    return TurnResult(
        id=inp.id,
        text=text,
        deleted=deleted,
        unsure=unsure,
        confidence=round(confidence, 3),
        auto_speak=bool(text) and confidence >= profile.auto_speak_threshold,
        weights=q.weights,
        mode=q.mode,
        provenance=provenance,
        disfluencies=cleaned.disfluencies,
        quality=q.to_dict(),
        fusion={"source": fr.source, "llm_confidence": fr.llm_confidence, "evidence_confidence": round(fr.evidence_confidence, 3),
                "snapped_from": fr.snapped_from, "fallback_reason": fr.fallback_reason, "llm_ms": fr.llm_ms,
                "raw_text": fr.text, "network": net.to_prompt()},
        layers=layers.name,
    )
