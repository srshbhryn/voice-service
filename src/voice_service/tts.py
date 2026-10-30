"""Text-to-speech with Kokoro-82M."""

import functools
import threading
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .errors import InvalidInput

if TYPE_CHECKING:
    from kokoro import KPipeline

SAMPLE_RATE = 24000
MAX_TEXT = 5000  # characters per request
SPEED_RANGE = (0.5, 2.0)


@dataclass(frozen=True)
class Voice:
    name: str
    language: str
    description: str


# Kokoro voice names start with the accent (a = American, b = British) and the
# gender (f, m); the first letter is also the pipeline's language code.
VOICES = {
    v.name: v
    for v in [
        Voice("af_heart", "en-US", "US female, most natural"),
        Voice("af_bella", "en-US", "US female"),
        Voice("am_michael", "en-US", "US male"),
        Voice("am_fenrir", "en-US", "US male"),
        Voice("bf_emma", "en-GB", "UK female"),
        Voice("bm_george", "en-GB", "UK male"),
    ]
}
DEFAULT_VOICE = "af_heart"


@dataclass
class Speech:
    audio: np.ndarray  # mono float32
    sample_rate: int
    ipa: list[str]  # one entry per chunk Kokoro split the text into

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sample_rate


@functools.cache
def pipeline(lang_code: str) -> "KPipeline":
    from kokoro import KPipeline

    return KPipeline(lang_code=lang_code, repo_id="hexgrad/Kokoro-82M")


class Synthesizer:
    """Thread-safe front for Kokoro; pipelines load on first use (or `load`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def load(self) -> None:
        for lang_code in sorted({name[0] for name in VOICES}):
            pipeline(lang_code)

    def synthesize(
        self,
        text: str,
        voice: str = DEFAULT_VOICE,
        speed: float = 1.0,
    ) -> Speech:
        text = text.strip()
        if not text:
            raise InvalidInput("no text")
        if len(text) > MAX_TEXT:
            raise InvalidInput(f"text is longer than {MAX_TEXT} characters")
        if voice not in VOICES:
            raise InvalidInput(
                f"unknown voice {voice!r}; use one of: {', '.join(VOICES)}",
            )
        if not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
            raise InvalidInput(
                f"speed must be between {SPEED_RANGE[0]} and {SPEED_RANGE[1]}",
            )
        with self._lock:
            return self._generate(text, voice, speed)

    def _generate(self, text: str, voice: str, speed: float) -> Speech:
        warnings.filterwarnings("ignore")
        chunks, ipa = [], []
        results = pipeline(voice[0])(text, voice=voice, speed=speed)
        for _graphemes, phonemes, audio in results:
            ipa.append(phonemes)
            if audio is not None:
                chunks.append(audio.numpy())
        if not chunks:
            raise RuntimeError("Kokoro produced no audio")
        return Speech(np.concatenate(chunks), SAMPLE_RATE, ipa)
