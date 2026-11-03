"""Fluency: speech rate, fillers, repeats, false starts and pauses."""

import itertools
from collections import Counter
from dataclasses import dataclass

from .analyzer import Analysis


@dataclass
class Pause:
    start_seconds: float
    seconds: float
    before_word: str


@dataclass
class Fluency:
    words_per_minute: int
    word_count: int
    speaking_seconds: float
    fillers: dict[str, int]
    repeats: int
    false_starts: int
    pauses: list[Pause]


def measure(result: Analysis, pause_min: float) -> Fluency:
    """Fluency of `result`'s words; gaps of `pause_min` s or more are pauses."""
    words = result.words
    speech = [w for w in words if not w.is_event]
    span = words[-1].end - words[0].start if words else 0.0
    fillers = Counter(w.key for w in words if result.is_filler(w))
    return Fluency(
        words_per_minute=round(len(speech) / span * 60) if span else 0,
        word_count=len(speech),
        speaking_seconds=round(span, 1),
        fillers=dict(fillers.most_common()),
        repeats=sum(
            1 for a, b in itertools.pairwise(speech) if a.key and a.key == b.key
        ),
        false_starts=sum(1 for w in speech if w.is_cutoff),
        pauses=[
            Pause(round(a.end, 1), round(b.start - a.end, 1), b.text)
            for a, b in itertools.pairwise(words)
            if b.start - a.end >= pause_min
        ],
    )
