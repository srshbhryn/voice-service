"""Dictionary pronunciations: espeak-ng, via phonemizer."""

import functools
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from phonemizer.backend import EspeakBackend

# The espeak backends are shared by every analysis; use them with this held.
espeak_lock = threading.Lock()


@functools.cache
def espeak(voice: str) -> "EspeakBackend":
    from phonemizer.backend import EspeakBackend

    return EspeakBackend(voice, with_stress=True)


def load(voice: str) -> None:
    with espeak_lock:
        espeak(voice)


def lookup(keys: list[str], voice: str) -> dict[str, tuple[str, list[str]]]:
    """word → (IPA with stress marks, list of phones without stress)."""
    from phonemizer.separator import Separator

    with espeak_lock:
        backend = espeak(voice)
        shown = backend.phonemize(keys, strip=True)
        # phonemizer requires distinct separators; "|" only matters for keys
        # espeak splits ("e-mail").
        spaced = backend.phonemize(
            keys,
            separator=Separator(phone=" ", word=" | ", syllable=""),
            strip=True,
        )
    result = {}
    for key, ipa, phones in zip(keys, shown, spaced, strict=True):
        bare = [
            p.replace("ˈ", "").replace("ˌ", "")
            for p in phones.split()
            if p != "|"
        ]
        result[key] = (ipa, [p for p in bare if p])
    return result
