"""Multimodal fusion: confusion network + domain retrieval + constrained LLM decoding.

Pipeline for one utterance::

    ASR words ─┐
               ├─> confusion network (align.py) ──┐
    lip n-best ┘                                   ├─> LLM (JSON) ─> grounding ─> phrase snapping
    customer question + retrieved phrase-bank ─────┘         │
                                                    timeout / bad JSON -> network consensus

* Retrieval: the phrase-bank sentences most similar to any hypothesis are put
  in the prompt (RapidFuzz token-set ratio), keeping the prompt short and fast.
* Constrained decoding by instruction + verification: the LLM may only use
  words that some modality proposed, or that appear in the retrieved phrases
  or the domain vocabulary. ``ground()`` checks this after the fact and marks
  any unsupported word as unsure, so the confidence gate holds it for review.
* Confidence = mean of the LLM's self-report and the evidence agreement of the
  output words in the network (an LLM is not trusted to grade itself alone).
* Phrase snapping (ablation toggle): if the output is >= ``snap_threshold``
  similar to a bank phrase and every differing word is unsure, snap to the
  bank phrase while keeping numbers and station names from the hypotheses.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz, process

from backend.align import Network, align_words, word_sim
from backend.config import SETTINGS
from backend.textnorm import normalize, tokens

log = logging.getLogger(__name__)

NUMBER_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand "
    "first second third fourth fifth half".split()
)


# --------------------------------------------------------------------------- data
@lru_cache(maxsize=4)
def load_lines(path: str) -> tuple[str, ...]:
    p = Path(path)
    if not p.exists():
        return ()
    return tuple(ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("#"))


def phrase_bank() -> tuple[str, ...]:
    return load_lines(str(SETTINGS.data_dir / "phrase_bank.txt"))


def vocab_terms() -> tuple[str, ...]:
    return tuple(t.lstrip("*").strip() for t in load_lines(str(SETTINGS.data_dir / "vocab.txt")))


def keyterms(limit: int = 100) -> list[str]:
    """Vocabulary lines marked with '*' -> AssemblyAI keyterms (<= 100, <= 50 chars each)."""
    terms = [t[1:].strip() for t in load_lines(str(SETTINGS.data_dir / "vocab.txt")) if t.startswith("*")]
    return [t for t in terms if len(t) <= 50][:limit]


@lru_cache(maxsize=1)
def domain_tokens() -> frozenset[str]:
    out: set[str] = set(NUMBER_WORDS)
    for line in (*phrase_bank(), *vocab_terms()):
        out.update(tokens(line))
    return frozenset(out)


@lru_cache(maxsize=1)
def station_tokens() -> frozenset[str]:
    """Tokens of proper nouns in the vocabulary (stations, lines, card names)."""
    out: set[str] = set()
    for term in vocab_terms():
        if any(ch.isupper() for ch in term):
            out.update(tokens(term))
    return frozenset(out - {"the", "of", "and", "al"})


def retrieve_phrases(queries: list[str], k: int = 25) -> list[str]:
    """Top-k phrase-bank sentences by max token-set similarity to any query."""
    bank = phrase_bank()
    queries = [normalize(q) for q in queries if q and q.strip()]
    if not bank or not queries:
        return list(bank[:k])
    normed = [normalize(p) for p in bank]
    scores = [0.0] * len(bank)
    for q in queries:
        for _, score, idx in process.extract(q, normed, scorer=fuzz.token_set_ratio, limit=len(bank)):
            scores[idx] = max(scores[idx], score)
    order = sorted(range(len(bank)), key=lambda i: -scores[i])
    return [bank[i] for i in order[:k]]


# ------------------------------------------------------------------------- prompt
SYSTEM_PROMPT = """You are the decoding stage of VoiceBridge, an assistive system that gives a speech-impaired \
metro ticket-counter employee in Dubai a clear voice. The employee spoke or silently mouthed ONE sentence to a \
customer. Two imperfect recognisers observed it: speech recognition (audio) and a lip reader (lips). Your job is \
to reconstruct exactly the sentence the employee intended - not to answer the customer, not to improve the wording.

Rules:
1. Use only words that the audio or the lips actually observed (aligned slots, audio words, lip hypotheses). \
Candidate phrases and the vocabulary are only for spelling and choosing between observed alternatives: never \
output a candidate phrase unless the observations support most of its words. If the evidence is unclear, output \
your best reading of what was observed and mark those words unsure; never substitute a different sentence.
2. Never paraphrase. Keep the employee's own wording and word order; only choose between alternatives.
3. Prefer readings that make sense as a reply to the customer's last question, if one is given.
4. Each slot lists alternatives with vote shares p and their source (audio, lips or audio+lips). Votes already \
include each modality's reliability weight. Agreement between audio and lips is strong evidence.
5. Words in "removed_tic_words" were involuntary tics; never output them.
6. Write normal capitalisation and punctuation. Write numbers as words ("three", "twelve").
7. "unsure": 0-based indices into text.split(" ") of words you had to guess (low votes, conflict, or unsupported).
8. "confidence": probability (0-1) that text is exactly what the employee meant.
9. "source": "audio", "lips" or "both" for where most words came from, or "bank" if a candidate phrase decided it.
{stutter_rule}
Reply with JSON only: {{"text": str, "unsure": [int], "confidence": float, "source": str}}"""

_STUTTER_ON = "10. The employee asked for disfluency removal: drop repeated words, part-words and fillers (um, uh)."
_STUTTER_OFF = "10. Keep the words as spoken; do not remove repetitions."

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "unsure": {"type": "array", "items": {"type": "integer"}},
        "confidence": {"type": "number"},
        "source": {"type": "string", "enum": ["audio", "lips", "both", "bank"]},
    },
    "required": ["text", "unsure", "confidence", "source"],
    "additionalProperties": False,
}


@dataclass
class Evidence:
    """Everything fusion knows about one utterance."""

    asr_words: list[tuple[str, float]]  # normalised (word, confidence), tic words already removed
    lip_hyps: list[tuple[str, float]]  # (normalised text, posterior), best first
    network: Network
    w_audio: float
    w_lips: float
    quality: dict = field(default_factory=dict)
    tics: list[dict] = field(default_factory=list)
    customer_question: str = ""
    removed_tic_words: list[str] = field(default_factory=list)
    stutter_filter: bool = False
    use_context: bool = True
    k_phrases: int = 25

    def phrases(self) -> list[str]:
        queries = [" ".join(w for w, _ in self.asr_words)] + [t for t, _ in self.lip_hyps[:3]]
        return retrieve_phrases(queries, self.k_phrases)


def build_messages(ev: Evidence) -> tuple[str, str]:
    system = SYSTEM_PROMPT.format(stutter_rule=_STUTTER_ON if ev.stutter_filter else _STUTTER_OFF)
    payload = {
        "customer_question": ev.customer_question if (ev.use_context and ev.customer_question) else None,
        "weights": {"audio": round(ev.w_audio, 2), "lips": round(ev.w_lips, 2)},
        "signal_quality": ev.quality,
        "aligned_slots": ev.network.to_prompt(),
        "audio_words": [{"w": w, "conf": round(c, 2)} for w, c in ev.asr_words],
        "lip_hypotheses": [{"text": t, "p": round(p, 2)} for t, p in ev.lip_hyps],
        "motor_tics": ev.tics,
        "removed_tic_words": ev.removed_tic_words,
        "candidate_phrases": ev.phrases(),
        "domain_vocabulary": sorted(set(vocab_terms())),
    }
    return system, json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------------- providers
class LLMError(RuntimeError):
    pass


class LLMClient:
    """Async JSON-mode chat completion against the configured provider."""

    def __init__(self, provider: str | None = None, model: str | None = None, api_key: str | None = None,
                 base_url: str | None = None, timeout_s: float | None = None,
                 fallback_models: list[str] | None = None) -> None:
        self.provider = provider or SETTINGS.llm_provider
        self.model = model or SETTINGS.llm_model
        self.api_key = api_key if api_key is not None else SETTINGS.llm_api_key
        self.base_url = (base_url or SETTINGS.llm_base_url).rstrip("/")
        self.timeout_s = timeout_s or SETTINGS.llm_timeout_s
        self.fallback_models = list(SETTINGS.llm_fallback_models) if fallback_models is None else list(fallback_models)
        self.last_model: str | None = None
        self._http = None
        self._anthropic = None

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.model)

    async def complete_json(self, system: str, user: str, max_tokens: int | None = None,
                            model: str | None = None) -> str:
        """JSON completion. ``model`` overrides the primary model (used for hedged requests)."""
        if not self.configured:
            raise LLMError("LLM not configured (set LLM_API_KEY and LLM_MODEL in .env)")
        max_tokens = max_tokens or SETTINGS.llm_max_tokens
        if self.provider == "anthropic":
            return await self._anthropic_call(system, user, max_tokens)
        return await self._openai_compat_call(system, user, max_tokens, model)

    def _client(self):
        import httpx

        if self._http is None:
            # long keep-alive: utterances at a counter are often > 5 s apart (httpx default expiry)
            self._http = httpx.AsyncClient(timeout=self.timeout_s, limits=httpx.Limits(keepalive_expiry=120))
        return self._http

    async def keep_warm(self) -> None:
        """Open / refresh the TLS connection without spending generation quota (model list request)."""
        if not self.configured or self.provider != "openai_compat":
            return
        try:
            await self._client().get(f"{self.base_url}/models", headers={"Authorization": f"Bearer {self.api_key}"})
        except Exception as exc:
            log.debug("LLM keep-warm failed: %s", exc)

    async def _openai_compat_call(self, system: str, user: str, max_tokens: int, first: str | None = None) -> str:
        models = [first] if first else [self.model, *self.fallback_models]
        for i, model in enumerate(models):
            body = {
                "model": model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": 0,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
            }
            resp = await self._client().post(f"{self.base_url}/chat/completions", json=body,
                                         headers={"Authorization": f"Bearer {self.api_key}"})
            if resp.status_code == 200:
                self.last_model = model
                return resp.json()["choices"][0]["message"]["content"]
            # rate-limited or overloaded: move straight to the next model (quotas are per model)
            if resp.status_code in (429, 503) and i + 1 < len(models):
                log.info("LLM %s returned %d, trying %s", model, resp.status_code, models[i + 1])
                continue
            detail = resp.text.replace(self.api_key, "[redacted]")[:200]
            raise LLMError(f"{self.provider}/{model} HTTP {resp.status_code}: {detail}")
        raise LLMError("no model available")

    async def _anthropic_call(self, system: str, user: str, max_tokens: int) -> str:
        import anthropic

        if self._anthropic is None:
            self._anthropic = anthropic.AsyncAnthropic(api_key=self.api_key, timeout=self.timeout_s, max_retries=0)
        response = await self._anthropic.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        )
        if response.stop_reason == "refusal":
            raise LLMError("model declined the request")
        self.last_model = self.model
        return next(b.text for b in response.content if b.type == "text")

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
        if self._anthropic is not None:
            await self._anthropic.close()


# ----------------------------------------------------------------------- results
@dataclass
class FusionResult:
    text: str
    unsure: list[int]
    confidence: float
    source: str
    provenance: list[str] = field(default_factory=list)  # per word: audio|lips|both|bank|none
    llm_confidence: float | None = None
    evidence_confidence: float = 0.0
    snapped_from: str | None = None
    fallback_reason: str | None = None
    llm_ms: int = 0
    raw: str = ""


_JSON_OBJ = re.compile(r"\{.*\}", re.S)


def parse_llm_json(raw: str) -> dict:
    match = _JSON_OBJ.search(raw or "")
    if not match:
        raise ValueError("no JSON object in reply")
    data = json.loads(match.group(0))
    text = str(data.get("text", "")).strip()
    if not text:
        raise ValueError("empty text")
    n = len(text.split())
    unsure = sorted({int(i) for i in data.get("unsure", []) if isinstance(i, (int, float)) and 0 <= int(i) < n})
    conf = float(data.get("confidence", 0.5))
    source = str(data.get("source", "both"))
    return {"text": text, "unsure": unsure, "confidence": min(1.0, max(0.0, conf)),
            "source": source if source in {"audio", "lips", "both", "bank"} else "both"}


# An LLM reply is rejected if fewer than this share of its words were actually heard or seen.
FAITHFUL_MIN = 0.6


def faithfulness(text: str, ev: Evidence) -> float:
    """Share of the reply's words that the audio or the lips observed (exactly or as a near-miss spelling).

    Guards against the LLM replacing unclear speech with a plausible sentence from the phrase bank,
    which happened in testing: ASR heard "one entrepreneur's take on self-awareness", the lip reader
    produced "wah wah wah ...", and the LLM answered "Platform one, towards Centrepoint."
    """
    observed = [w for w in ev.network.support() if w]
    out = [t for t in tokens(text) if t]
    if not out:
        return 0.0
    hits = sum(1 for t in out if any(word_sim(t, w) >= 0.8 for w in observed))
    return hits / len(out)


def ground(text: str, ev: Evidence) -> tuple[list[str], list[float], list[int]]:
    """Per output word: provenance, evidence support (0-1) and indices of unsupported words."""
    support = ev.network.support()
    phrase_toks = {t for p in ev.phrases() for t in tokens(p)}
    slot_conf: dict[str, float] = {}
    for slot in ev.network.slots:
        for w, p in slot.words():
            slot_conf[w] = max(slot_conf.get(w, 0.0), p)
    prov, conf, unsupported = [], [], []
    for i, surface in enumerate(text.split()):
        toks = tokens(surface)
        if not toks:  # pure punctuation
            prov.append("none")
            conf.append(1.0)
            continue
        w = toks[0]
        srcs = support.get(w, set())
        if srcs:
            prov.append("both" if srcs >= {"audio", "lips"} else next(iter(srcs)))
            conf.append(slot_conf.get(w, 0.5))
        elif w in phrase_toks or w in domain_tokens():
            # known domain word, but nobody heard or saw it: not evidence, so it is held as unsure
            prov.append("bank")
            conf.append(0.15)
            unsupported.append(i)
        else:
            prov.append("none")
            conf.append(0.0)
            unsupported.append(i)
    return prov, conf, unsupported


def snap(text: str, unsure: list[int], threshold: float) -> tuple[str, str | None]:
    """Snap to a phrase-bank sentence if close and only unsure words differ."""
    bank = phrase_bank()
    if not bank:
        return text, None
    norm_out = normalize(text)
    best = process.extractOne(norm_out, [normalize(p) for p in bank], scorer=fuzz.ratio)
    if best is None or best[1] < threshold:
        return text, None
    phrase = bank[best[2]]
    out_words, bank_words = text.split(), phrase.split()
    out_norm = [(tokens(w) or [""])[0] for w in out_words]
    bank_norm = [(tokens(w) or [""])[0] for w in bank_words]
    mapping = align_words(out_norm, bank_norm)  # bank index -> aligned output index (or None)
    out_to_bank = {j: b for b, j in enumerate(mapping) if j is not None}
    # every output word that the bank phrase would change or drop must be unsure
    for j, w in enumerate(out_norm):
        b = out_to_bank.get(j)
        if w and (b is None or bank_norm[b] != w) and j not in unsure:
            return text, None
    result = []
    for b, word in enumerate(bank_words):
        j = mapping[b]
        if j is not None and bank_norm[b] != out_norm[j] and (out_norm[j] in NUMBER_WORDS or out_norm[j] in station_tokens()):
            result.append(out_words[j])  # keep the hypothesis' number / station
        else:
            result.append(word)
    snapped = " ".join(result)
    return (snapped, phrase) if snapped != text else (text, None)


def consensus_text(ev: Evidence) -> tuple[str, list[int], float]:
    cons = ev.network.consensus()
    if not cons:
        if ev.lip_hyps:
            words = ev.lip_hyps[0][0].split()
            return " ".join(words), list(range(len(words))), 0.2
        return "", [], 0.0
    words = [w for w, _ in cons]
    unsure = [i for i, (_, c) in enumerate(cons) if c < 0.6]
    conf = sum(c for _, c in cons) / len(cons)
    text = " ".join(words)
    return text[:1].upper() + text[1:], unsure, conf


async def llm_decode(llm: LLMClient, system: str, user: str, hedge_after_s: float = 0.9) -> tuple[dict | None, str, str | None]:
    """Call the LLM within its time budget; returns (parsed reply | None, raw text, failure reason).

    Hedged requests ("The Tail at Scale", Dean & Barroso 2013): if the primary model has not answered
    after ``hedge_after_s``, the same request is sent to the first fallback model and the first valid
    reply wins. Free-tier latency has a long tail; this cuts it without paying for duplicate calls on
    fast answers. Malformed JSON is retried once on the same model.
    """
    budget = getattr(llm, "timeout_s", SETTINGS.llm_timeout_s)
    deadline = time.perf_counter() + budget
    hedge_models = list(getattr(llm, "fallback_models", []) or [])[:1]

    async def attempt(model: str | None) -> tuple[dict, str]:
        last_exc: Exception | None = None
        for _ in range(2):
            raw = await llm.complete_json(system, user, model=model)
            try:
                return parse_llm_json(raw), raw
            except (ValueError, json.JSONDecodeError) as exc:
                last_exc = exc
        raise ValueError(f"bad_json: {last_exc}")

    tasks = [asyncio.create_task(attempt(None))]
    reason: str | None = None
    try:
        while tasks:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return None, "", "llm_timeout"
            wait_for = min(remaining, hedge_after_s) if (hedge_models and len(tasks) == 1) else remaining
            done, _ = await asyncio.wait(tasks, timeout=wait_for, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                if hedge_models and len(tasks) == 1:
                    tasks.append(asyncio.create_task(attempt(hedge_models.pop(0))))
                    continue
                return None, "", "llm_timeout"
            for task in done:
                tasks.remove(task)
                try:
                    data, raw = task.result()
                    return data, raw, None
                except ValueError as exc:
                    reason = str(exc)
                except Exception as exc:  # network / provider errors -> fall back, never crash the turn
                    reason = f"llm_error: {type(exc).__name__}: {str(exc)[:120]}"
                    log.warning("fusion LLM failed: %s", reason)
            if not tasks and hedge_models and time.perf_counter() < deadline:
                tasks.append(asyncio.create_task(attempt(hedge_models.pop(0))))
        return None, "", reason or "llm_error"
    finally:
        for task in tasks:
            task.cancel()


async def fuse(ev: Evidence, llm: LLMClient | None, snap_enabled: bool | None = None,
               snap_threshold: float | None = None) -> FusionResult:
    snap_enabled = SETTINGS.snap_enabled if snap_enabled is None else snap_enabled
    snap_threshold = snap_threshold or SETTINGS.snap_threshold
    result: FusionResult | None = None
    reason = None
    if llm is not None and llm.configured and ev.network.slots:
        system, user = build_messages(ev)
        t = time.perf_counter()
        data, raw, reason = await llm_decode(llm, system, user)
        if data is not None and (faith := faithfulness(data["text"], ev)) < FAITHFUL_MIN:
            reason = f"unfaithful_llm: only {faith:.0%} of words observed in {data['text']!r}"
            log.warning("fusion: %s", reason)
            data = None
        if data is not None:
            result = FusionResult(text=data["text"], unsure=data["unsure"], confidence=data["confidence"],
                                  source=data["source"], llm_confidence=data["confidence"], raw=raw)
        llm_ms = int((time.perf_counter() - t) * 1000)
    else:
        llm_ms = 0
        reason = "llm_disabled" if (llm is None or not llm.configured) else "no_evidence"

    if result is None:
        text, unsure, conf = consensus_text(ev)
        result = FusionResult(text=text, unsure=unsure, confidence=conf * 0.8, source="fallback",
                              fallback_reason=reason)
    result.llm_ms = llm_ms

    if snap_enabled and result.text:
        snapped, phrase = snap(result.text, result.unsure, snap_threshold)
        if phrase is not None:
            result.snapped_from, result.text = result.text, snapped
            result.unsure = []
            result.source = "bank"

    prov, support, unsupported = ground(result.text, ev)
    result.provenance = prov
    result.unsure = sorted(set(result.unsure) | set(unsupported))
    result.evidence_confidence = sum(support) / len(support) if support else 0.0
    if result.llm_confidence is not None:
        result.confidence = 0.5 * result.llm_confidence + 0.5 * result.evidence_confidence
    if unsupported:
        result.confidence *= 0.7
    result.confidence = round(min(1.0, max(0.0, result.confidence)), 3)
    return result
