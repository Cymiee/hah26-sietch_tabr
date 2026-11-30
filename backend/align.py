"""Cross-modal word confusion network (ROVER-style alignment).

All recognition evidence for one utterance - the ASR word sequence and the
lip reader's n-best list - is aligned into one sequence of *slots*. Each slot
collects weighted votes for alternative words (or for "nothing here", eps):

    slot:     0          1          2          3        4
    audio:    platform   tree       next       train    -
    lips #1:  platform   three      next       train    -
    lips #2:  platform   three      text       train    in
    -> votes  platform   three .62  next .71   train    eps .80

Vote weight = modality weight x per-word confidence (ASR) or hypothesis
posterior (lips). This network is used for:

* structured evidence in the fusion prompt (the LLM sees agreement, not just strings),
* ``consensus()``: a non-LLM decode, the fallback when the LLM is slow or fails,
* ``provenance()``: which modality supports each word of the final sentence,
* grounding: words in the output that no modality, the phrase bank or the
  vocabulary supports are flagged as unsure.

Alignment uses a word-level edit distance whose substitution cost is the
character-level dissimilarity of the two words, so near-misses such as
"tree"/"three" align with each other instead of being treated as unrelated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rapidfuzz.distance import Levenshtein

EPS = ""  # the "no word in this slot" token


def word_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return Levenshtein.normalized_similarity(a, b)


@dataclass
class Slot:
    votes: dict[str, float] = field(default_factory=dict)  # word -> weight (EPS = skip)
    sources: dict[str, set[str]] = field(default_factory=dict)  # word -> {"audio", "lips"}

    def add(self, word: str, weight: float, source: str) -> None:
        self.votes[word] = self.votes.get(word, 0.0) + weight
        self.sources.setdefault(word, set()).add(source)

    @property
    def total(self) -> float:
        return sum(self.votes.values()) or 1e-9

    def best(self) -> tuple[str, float]:
        word, w = max(self.votes.items(), key=lambda kv: kv[1])
        return word, w / self.total

    def words(self) -> list[tuple[str, float]]:
        return sorted(((w, v / self.total) for w, v in self.votes.items() if w != EPS), key=lambda kv: -kv[1])

    def similarity(self, word: str) -> float:
        return max((word_sim(word, w) for w in self.votes if w != EPS), default=0.0)


@dataclass
class Network:
    slots: list[Slot] = field(default_factory=list)
    total_weight: float = 0.0

    def add_sequence(self, words: list[str], weights: list[float] | float, source: str) -> None:
        """Align ``words`` to the existing slots and add their votes."""
        if isinstance(weights, (int, float)):
            weights = [float(weights)] * len(words)
        seq_weight = max(weights, default=0.0)
        if not self.slots:
            for w, wt in zip(words, weights):
                slot = Slot()
                slot.add(w, wt, source)
                self.slots.append(slot)
            self.total_weight += seq_weight
            return

        n, m = len(self.slots), len(words)
        # dp[i][j]: cost of aligning first i slots with first j words
        dp = [[0.0] * (m + 1) for _ in range(n + 1)]
        back = [[""] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            dp[i][0], back[i][0] = dp[i - 1][0] + 1.0, "skip"
        for j in range(1, m + 1):
            dp[0][j], back[0][j] = dp[0][j - 1] + 1.0, "insert"
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                sub = dp[i - 1][j - 1] + (1.0 - self.slots[i - 1].similarity(words[j - 1])) * 1.2
                skip = dp[i - 1][j] + 1.0
                ins = dp[i][j - 1] + 1.0
                dp[i][j], back[i][j] = min((sub, "match"), (skip, "skip"), (ins, "insert"))

        ops: list[tuple[str, int, int]] = []
        i, j = n, m
        while i > 0 or j > 0:
            op = back[i][j]
            ops.append((op, i - 1, j - 1))
            if op == "match":
                i, j = i - 1, j - 1
            elif op == "skip":
                i -= 1
            else:
                j -= 1
        ops.reverse()

        new_slots: list[Slot] = []
        prior_weight = self.total_weight
        for op, si, wj in ops:
            if op == "match":
                self.slots[si].add(words[wj], weights[wj], source)
                new_slots.append(self.slots[si])
            elif op == "skip":
                self.slots[si].add(EPS, seq_weight, source)
                new_slots.append(self.slots[si])
            else:  # a word no earlier sequence had: new slot, earlier sequences vote eps
                slot = Slot()
                slot.add(words[wj], weights[wj], source)
                if prior_weight > 0:
                    slot.add(EPS, prior_weight, "prior")
                new_slots.append(slot)
        self.slots = new_slots
        self.total_weight += seq_weight

    # ------------------------------------------------------------------ decoding
    def consensus(self) -> list[tuple[str, float]]:
        """Best word per slot (eps slots dropped) with its share of the slot's votes."""
        out = []
        for slot in self.slots:
            word, conf = slot.best()
            if word != EPS:
                out.append((word, conf))
        return out

    def support(self) -> dict[str, set[str]]:
        """Every word that appears anywhere in the network -> modalities that proposed it."""
        sup: dict[str, set[str]] = {}
        for slot in self.slots:
            for word, srcs in slot.sources.items():
                if word != EPS:
                    sup.setdefault(word, set()).update(s for s in srcs if s != "prior")
        return sup

    def to_prompt(self, max_alts: int = 3) -> list[dict]:
        """Compact JSON-able view for the LLM: per slot, top alternatives with vote shares."""
        rows = []
        for slot in self.slots:
            alts = [{"w": w, "p": round(p, 2), "src": "+".join(sorted(slot.sources[w] - {"prior"}))}
                    for w, p in slot.words()[:max_alts]]
            skip = slot.votes.get(EPS, 0.0) / slot.total
            rows.append({"alts": alts, "p_empty": round(skip, 2)})
        return rows


def build_network(asr_words: list[tuple[str, float]], lip_hyps: list[tuple[list[str], float]],
                  w_audio: float, w_lips: float) -> Network:
    """asr_words: [(word, confidence)]; lip_hyps: [(words, posterior)], best first.

    The higher-weighted modality's best sequence is used as the alignment pivot.
    """
    net = Network()
    audio_seq = ([w for w, _ in asr_words], [w_audio * max(c, 0.05) for _, c in asr_words]) if asr_words else None
    lip_seqs = [(ws, w_lips * p) for ws, p in lip_hyps if ws]

    order: list[tuple[list[str], list[float] | float, str]] = []
    if audio_seq and (w_audio >= w_lips or not lip_seqs):
        order.append((audio_seq[0], audio_seq[1], "audio"))
        order += [(ws, wt, "lips") for ws, wt in lip_seqs]
    else:
        order += [(ws, wt, "lips") for ws, wt in lip_seqs]
        if audio_seq:
            order.append((audio_seq[0], audio_seq[1], "audio"))
    for words, weights, source in order:
        net.add_sequence(words, weights, source)
    return net


def align_words(src: list[str], dst: list[str]) -> list[int | None]:
    """For each word in ``dst``, the index of the aligned word in ``src`` (or None)."""
    n, m = len(src), len(dst)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = float(i)
    for j in range(1, m + 1):
        dp[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j - 1] + (1 - word_sim(src[i - 1], dst[j - 1])) * 1.2,
                           dp[i - 1][j] + 1, dp[i][j - 1] + 1)
    out: list[int | None] = [None] * m
    i, j = n, m
    while i > 0 and j > 0:
        if dp[i][j] == dp[i - 1][j - 1] + (1 - word_sim(src[i - 1], dst[j - 1])) * 1.2:
            if word_sim(src[i - 1], dst[j - 1]) >= 0.5:
                out[j - 1] = i - 1
            i, j = i - 1, j - 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out
