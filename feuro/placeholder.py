"""PLACEHOLDER SCORE. This is not a brain model and it means nothing.

The real project scores each text with Meta's TRIBE v2. How I turn its output into one
number is private, so this stand-in measures average word length instead. It exists only
to give the test something to grade.
"""

from __future__ import annotations

POSITIVE = {"calm", "steady", "strong"}
NEGATIVE = {"weak", "sharp", "sudden"}


def placeholder_score(text: str) -> float:
    words = text.split()
    return sum(len(w) for w in words) / len(words) if words else 0.0


def simple_tone(text: str) -> float:
    """The baseline to beat: positive words minus negative words, per word."""
    words = text.lower().split()
    return sum((w in POSITIVE) - (w in NEGATIVE) for w in words) / len(words) if words else 0.0
