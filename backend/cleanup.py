"""Deterministic clean-up: tic-lexicon deletion and (opt-in) stutter filtering.

Design rule: **the LLM never decides what gets deleted.** Every deletion is
made here, by small pure functions that are unit-tested (tests/test_cleanup.py),
so the safety property "no intended word is removed" can be checked rather
than hoped for.

* ``apply_lexicon``     - the employee's personal tic-word list.
    mode ``always``   : delete every occurrence.
    mode ``tic_only`` : delete only occurrences spoken inside a detected motor
                        tic (+/- ``pad`` s). Words without timestamps are KEPT.
* ``collapse_repeats``  - stutter filter, OFF by default (employee's choice):
    "I I I want" -> "I want", "p-p-platform" -> "platform",
    "I want I want to go" -> "I want to go", fillers (um, uh, er) dropped.
    A word said exactly twice is kept if it is a content word (4+ letters, e.g.
    "seashells, seashells") or a known double ("very very", "that that"); short
    words repeated ("I I want", "the the") and any 3+ repeats are collapsed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

from backend.schema import TicInterval, Word

FILLERS = frozenset({"um", "umm", "uh", "uhh", "uhm", "er", "erm", "hmm", "mm", "mhm"})
# Words that are commonly doubled on purpose ("very very good", "I know that that is").
LEGIT_DOUBLES = frozenset({
    "very", "that", "had", "is", "really", "so", "no", "bye", "now", "go", "far",
    "many", "much", "more", "again", "yes", "okay", "ok", "please", "thank", "too", "do",
})
_SINGLE_LETTER_WORDS = frozenset({"a", "i", "o"})
_STRIP = re.compile(r"^[^\w']+|[^\w']+$")


def norm(token: str) -> str:
    """Lowercase and strip surrounding punctuation ("Hey," -> "hey"). Keeps inner - and '."""
    return _STRIP.sub("", token.lower())


@dataclass(frozen=True)
class LexiconEntry:
    phrase: tuple[str, ...]  # normalised words, e.g. ("oh", "my", "god")
    mode: str  # "always" | "tic_only"

    @classmethod
    def parse(cls, item: dict | LexiconEntry) -> LexiconEntry:
        if isinstance(item, LexiconEntry):
            return item
        phrase = tuple(w for w in (norm(t) for t in str(item.get("word", "")).split()) if w)
        mode = item.get("mode", "always")
        if mode not in {"always", "tic_only"}:
            raise ValueError(f"unknown lexicon mode {mode!r}")
        return cls(phrase=phrase, mode=mode)


def parse_lexicon(items: Iterable[dict | LexiconEntry]) -> list[LexiconEntry]:
    entries = [LexiconEntry.parse(i) for i in items or []]
    # Longest phrases first so "oh my god" wins over "oh".
    return sorted((e for e in entries if e.phrase), key=lambda e: -len(e.phrase))


def _in_tic(words: list[Word], tics: list[TicInterval], pad: float) -> bool:
    timed = [w for w in words if w.start is not None and w.end is not None]
    if len(timed) != len(words):
        return False  # cannot prove it was a tic -> keep (safety default)
    start, end = min(w.start for w in timed), max(w.end for w in timed)  # type: ignore[type-var]
    return any(t.overlaps(start, end, pad) for t in tics)


def lexicon_mask(words: list[Word], lexicon: Iterable[dict | LexiconEntry],
                 tics: list[TicInterval] | None = None, pad: float = 0.15) -> list[bool]:
    """Per-word True = delete, for the given lexicon and tic intervals."""
    entries = parse_lexicon(lexicon)
    tics = tics or []
    normed = [norm(w.text) for w in words]
    mask = [False] * len(words)
    i = 0
    while i < len(words):
        matched = False
        for e in entries:
            n = len(e.phrase)
            hit = tuple(normed[i : i + n]) == e.phrase and not any(mask[i : i + n])
            if hit and (e.mode == "always" or _in_tic(words[i : i + n], tics, pad)):
                mask[i : i + n] = [True] * n
                i += n
                matched = True
                break
        if not matched:
            i += 1
    return mask


def apply_lexicon(words: list[Word], lexicon: Iterable[dict | LexiconEntry],
                  tic_intervals: list[TicInterval] | None = None, pad: float = 0.15) -> tuple[list[Word], list[str]]:
    """Returns (kept words, deleted surface strings)."""
    mask = lexicon_mask(words, lexicon, tic_intervals, pad)
    kept = [w for w, m in zip(words, mask) if not m]
    deleted = [norm(w.text) for w, m in zip(words, mask) if m]
    return kept, deleted


# ------------------------------------------------------------------- stutter filter
def strip_part_word_repetition(token: str) -> str:
    """"p-p-platform" -> "platform", "Pl-pl-platform," -> "Platform,".

    Only collapses when every hyphen segment before the last is a *strict*
    prefix of the last one, so "twenty-five", "check-in", "e-ticket" survive.
    """
    core = norm(token)
    parts = core.split("-")
    last = parts[-1]
    if len(parts) < 2 or not last or not all(p and len(p) < len(last) and last.startswith(p) for p in parts[:-1]):
        return token
    start = token.lower().find(core)
    out = token[:start] + last + token[start + len(core):]
    return out[:1].upper() + out[1:] if token[:1].isupper() else out


def repeat_mask(words: list[Word]) -> list[bool]:
    """Per-word True = delete, for fillers, fragments and repeated words/phrases."""
    toks = [norm(w.text) for w in words]
    mask = [False] * len(words)

    for i, t in enumerate(toks):
        if t in FILLERS:
            mask[i] = True
        # isolated fragments before the full word: "p platform", "pl- platform"
        elif i + 1 < len(toks) and toks[i + 1].startswith(t.rstrip("-")) and t.rstrip("-") != toks[i + 1]:
            frag = t.rstrip("-")
            if words[i].text.endswith("-") or (len(frag) == 1 and frag not in _SINGLE_LETTER_WORDS):
                mask[i] = True

    # repeated n-grams (longest first): "I want I want to go" -> "I want to go"
    alive = [i for i in range(len(toks)) if not mask[i]]
    for n in (3, 2, 1):
        j = 0
        while j + 2 * n <= len(alive):
            a = [toks[k] for k in alive[j : j + n]]
            b = [toks[k] for k in alive[j + n : j + 2 * n]]
            if a == b and a[0]:
                run = 2
                while j + (run + 1) * n <= len(alive) and [toks[k] for k in alive[j + run * n : j + (run + 1) * n]] == a:
                    run += 1
                # A single repeat of a whole content word ("seashells, seashells") or a known double ("very very")
                # is usually intended; stutters repeat short words ("I I", "the the") or go on 3+ times.
                if n == 1 and run == 2 and (a[0] in LEGIT_DOUBLES or len(a[0]) >= 4):
                    j += 2
                    continue
                for k in alive[j + n : j + run * n]:
                    mask[k] = True
                alive = alive[: j + n] + alive[j + run * n :]
            j += 1
    return mask


def _stutter(words: list[Word]) -> tuple[list[Word], list[bool], list[str]]:
    """(words with part-word repetitions fixed, delete mask, removed surface strings)."""
    fixed = [replace(w, text=strip_part_word_repetition(w.text)) for w in words]
    removed = [norm(o.text) for o, f in zip(words, fixed) if o.text != f.text]
    mask = repeat_mask(fixed)
    removed += [norm(w.text) for w, m in zip(fixed, mask) if m]
    return fixed, mask, removed


def collapse_repeats(words: list[Word]) -> tuple[list[Word], list[str]]:
    """Stutter filter. Returns (kept words, removed surface strings)."""
    fixed, mask, removed = _stutter(words)
    return [w for w, m in zip(fixed, mask) if not m], removed


# --------------------------------------------------------------------- full stage
@dataclass
class CleanResult:
    words: list[Word]
    deleted: list[str]  # tic-lexicon deletions (shown struck-through to the employee)
    disfluencies: list[str]  # removed by the stutter filter
    kept_index: list[int]  # original index of each kept word (to remap `unsure`)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def clean(words: list[Word], lexicon: Iterable[dict | LexiconEntry] = (), tics: list[TicInterval] | None = None,
          stutter_filter: bool = False, pad: float = 0.15) -> CleanResult:
    idx = list(range(len(words)))
    mask = lexicon_mask(words, lexicon, tics, pad)
    deleted = [norm(w.text) for w, m in zip(words, mask) if m]
    words2 = [w for w, m in zip(words, mask) if not m]
    idx = [i for i, m in zip(idx, mask) if not m]
    disfl: list[str] = []
    if stutter_filter:
        fixed, rmask, disfl = _stutter(words2)
        words2 = [w for w, m in zip(fixed, rmask) if not m]
        idx = [i for i, m in zip(idx, rmask) if not m]
    return CleanResult(words=words2, deleted=deleted, disfluencies=disfl, kept_index=idx)


def tidy_sentence(text: str) -> str:
    """Capitalise the first letter and collapse whitespace after deletions."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^[,;:\s]+", "", text)
    return text[:1].upper() + text[1:] if text else text
