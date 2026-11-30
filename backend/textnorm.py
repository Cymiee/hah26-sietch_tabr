"""Text normalisation shared by fusion and evaluation.

ASR emits formatted text ("Platform 3, 12 AED, 5:30") while the lip reader
emits lowercase words ("platform three"). Both are mapped to one canonical
form - lowercase, no punctuation, numbers spelled out - so that the two
pathways can be aligned word-by-word, and so that WER treats "3" == "three".
"""

from __future__ import annotations

import re

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
            "nine": "ninth", "twelve": "twelfth"}


def number_to_words(n: int) -> str:
    """0 <= n < 1,000,000 -> English words ("twenty five", "one hundred and five")."""
    if n < 0:
        return "minus " + number_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + ("" if ones == 0 else " " + _ONES[ones])
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return _ONES[hundreds] + " hundred" + ("" if rest == 0 else " and " + number_to_words(rest))
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        if 2000 <= n <= 2099 and n != 2000 and rest < 100:  # years: "twenty twenty"
            return "twenty " + (number_to_words(rest) if rest >= 10 else "oh " + _ONES[rest])
        sep = "" if rest == 0 else (" and " if rest < 100 else " ")
        return number_to_words(thousands) + " thousand" + sep + ("" if rest == 0 else number_to_words(rest))
    return str(n)


def ordinal_to_words(n: int) -> str:
    words = number_to_words(n).split()
    last = words[-1]
    if last in _ORDINAL:
        words[-1] = _ORDINAL[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return " ".join(words)


def _replace_numbers(text: str) -> str:
    text = re.sub(r"(\d+):(\d{2})", lambda m: f"{int(m[1])} {'' if m[2] == '00' else m[2]}", text)
    text = re.sub(r"(\d+)\.(\d+)", lambda m: f"{m[1]} point {' '.join(m[2])}", text)
    text = re.sub(r"(\d+)%", r"\1 percent", text)
    text = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: ordinal_to_words(int(m[1])), text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,000 -> 1000
    return re.sub(r"\d+", lambda m: f" {number_to_words(int(m[0]))} ", text)


def normalize(text: str) -> str:
    """Canonical comparison form: 'Platform 3, AED 12!' -> 'platform three aed twelve'."""
    text = text.lower().replace("&", " and ")
    text = _replace_numbers(text)
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    text = re.sub(r"(?<![a-z])'|'(?![a-z])", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> list[str]:
    return normalize(text).split()
