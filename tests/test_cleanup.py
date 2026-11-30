"""Clean-up stage: tic-lexicon deletion and stutter filter (pure functions)."""

from backend.cleanup import (
    apply_lexicon,
    clean,
    collapse_repeats,
    strip_part_word_repetition,
    tidy_sentence,
)
from backend.schema import TicInterval, Word


def words(text: str, t0: float = 0.0, step: float = 0.3) -> list[Word]:
    """Timed words, one every `step` seconds."""
    return [Word(w, t0 + i * step, t0 + i * step + step * 0.8) for i, w in enumerate(text.split())]


def texts(ws: list[Word]) -> str:
    return " ".join(w.text for w in ws)


# ----------------------------------------------------------------- tic lexicon
def test_always_mode_deletes_every_occurrence():
    kept, deleted = apply_lexicon(words("hey platform three hey"), [{"word": "hey", "mode": "always"}])
    assert texts(kept) == "platform three"
    assert deleted == ["hey", "hey"]


def test_always_mode_ignores_case_and_punctuation():
    kept, deleted = apply_lexicon(words("Hey, platform three."), [{"word": "hey", "mode": "always"}])
    assert texts(kept) == "platform three."
    assert deleted == ["hey"]


def test_tic_only_kept_outside_tic():
    ws = words("hey platform three")  # "hey" spans 0.0-0.24 s
    tics = [TicInterval(2.0, 2.3, 1.5, "head")]
    kept, deleted = apply_lexicon(ws, [{"word": "hey", "mode": "tic_only"}], tics)
    assert texts(kept) == "hey platform three"
    assert deleted == []


def test_tic_only_deleted_inside_tic():
    ws = words("platform hey three")  # "hey" spans 0.3-0.54 s
    tics = [TicInterval(0.35, 0.5, 2.0, "head")]
    kept, deleted = apply_lexicon(ws, [{"word": "hey", "mode": "tic_only"}], tics)
    assert texts(kept) == "platform three"
    assert deleted == ["hey"]


def test_tic_only_untimed_word_is_kept():
    ws = [Word("platform"), Word("hey"), Word("three")]
    tics = [TicInterval(0.0, 10.0, 3.0, "face")]
    kept, _ = apply_lexicon(ws, [{"word": "hey", "mode": "tic_only"}], tics)
    assert texts(kept) == "platform hey three"


def test_multi_word_lexicon_phrase():
    kept, deleted = apply_lexicon(words("oh my god platform three"), [{"word": "oh my god", "mode": "always"}])
    assert texts(kept) == "platform three"
    assert deleted == ["oh", "my", "god"]


def test_lexicon_word_inside_longer_word_is_not_deleted():
    kept, _ = apply_lexicon(words("they say hello"), [{"word": "hey", "mode": "always"}])
    assert texts(kept) == "they say hello"


def test_sentence_without_tics_is_unchanged():
    ws = words("Platform three, next train in five minutes.")
    res = clean(ws, [{"word": "hey", "mode": "always"}], tics=[], stutter_filter=True)
    assert res.text == "Platform three, next train in five minutes."
    assert res.deleted == [] and res.disfluencies == []


# -------------------------------------------------------------- stutter filter
def test_repeated_word_collapsed():
    kept, removed = collapse_repeats(words("I I I want a ticket"))
    assert texts(kept) == "I want a ticket"
    assert removed == ["i", "i"]


def test_part_word_repetition():
    assert strip_part_word_repetition("p-p-platform") == "platform"
    assert strip_part_word_repetition("Pl-pl-platform,") == "Platform,"
    kept, _ = collapse_repeats(words("go to p-p-platform two"))
    assert texts(kept) == "go to platform two"


def test_real_hyphenated_words_survive():
    for w in ["twenty-five", "check-in", "e-ticket", "re-entry", "so-so"]:
        assert strip_part_word_repetition(w) == w


def test_separate_fragment_before_word():
    kept, _ = collapse_repeats(words("the p platform is closed"))
    assert texts(kept) == "the platform is closed"
    kept, _ = collapse_repeats(words("the pl- platform is closed"))
    assert texts(kept) == "the platform is closed"


def test_single_letter_words_are_not_fragments():
    kept, _ = collapse_repeats(words("I asked a about it"))
    assert texts(kept) == "I asked a about it"


def test_fillers_dropped():
    kept, removed = collapse_repeats(words("um the uh train is late"))
    assert texts(kept) == "the train is late"
    assert removed == ["um", "uh"]


def test_repeated_phrase_collapsed():
    kept, _ = collapse_repeats(words("I want I want to go home"))
    assert texts(kept) == "I want to go home"


def test_legitimate_double_is_kept():
    """Documented behaviour: a whitelisted word said exactly twice is intentional."""
    kept, _ = collapse_repeats(words("that is very very kind"))
    assert texts(kept) == "that is very very kind"
    kept, _ = collapse_repeats(words("I know that that is right"))
    assert texts(kept) == "I know that that is right"


def test_triple_of_legitimate_double_is_collapsed():
    kept, _ = collapse_repeats(words("very very very kind"))
    assert texts(kept) == "very kind"


def test_stutter_filter_off_by_default():
    res = clean(words("I I want a a ticket"))
    assert res.text == "I I want a a ticket"


def test_clean_tracks_kept_indices_for_unsure_remapping():
    res = clean(words("hey I I want platform three"), [{"word": "hey", "mode": "always"}], stutter_filter=True)
    assert res.text == "I want platform three"
    assert res.kept_index == [1, 3, 4, 5]
    assert res.deleted == ["hey"]


def test_tidy_sentence():
    assert tidy_sentence(", platform  three") == "Platform three"
    assert tidy_sentence("") == ""


def test_double_content_word_is_kept():
    kept, _ = collapse_repeats(words("seashells seashells by the seashore"))
    assert texts(kept) == "seashells seashells by the seashore"
