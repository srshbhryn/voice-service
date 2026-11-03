"""Text-to-speech with Kokoro-82M."""

import threading
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .errors import InvalidInput
from .models import ModelSpec, ModelStore

if TYPE_CHECKING:
    from kokoro import KModel, KPipeline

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

REPO = "hexgrad/Kokoro-82M"
WEIGHTS = "kokoro-v1_0.pth"
FILES = ("config.json", WEIGHTS, *(f"voices/{name}.pt" for name in VOICES))
MODEL = ModelSpec(
    name="kokoro-82m",
    description="text-to-speech model (Kokoro-82M)",
    repo=REPO,
    patterns=FILES,
    required=FILES,
)


@dataclass
class Speech:
    audio: np.ndarray  # mono float32
    sample_rate: int
    ipa: list[str]  # one entry per chunk Kokoro split the text into

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sample_rate


class Synthesizer:
    """Thread-safe front for Kokoro.

    The model and voices load from `store` on `load`, or else on first use.
    """

    def __init__(self, store: ModelStore, device: str = "cpu") -> None:
        self.store = store
        self.device = device
        self._lock = threading.Lock()
        self._pipelines: dict[str, KPipeline] = {}
        self._kokoro: KModel | None = None

    def models(self) -> list[ModelSpec]:
        return [MODEL]

    def load(self) -> None:
        with self._lock:
            for name in VOICES:
                self._pipeline(name[0]).load_voice(self._voice_pack(name))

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
        pack = self._voice_pack(voice)
        results = self._pipeline(voice[0])(text, voice=pack, speed=speed)
        for _graphemes, phonemes, audio in results:
            ipa.append(phonemes)
            if audio is not None:
                chunks.append(audio.numpy())
        if not chunks:
            raise RuntimeError("Kokoro produced no audio")
        return Speech(np.concatenate(chunks), SAMPLE_RATE, ipa)

    def _voice_pack(self, voice: str) -> str:
        return str(self.store.path(MODEL) / "voices" / f"{voice}.pt")

    # Loaders: call with the lock held.

    def _pipeline(self, lang_code: str) -> "KPipeline":
        """The text-to-phoneme pipeline for one accent, sharing the model."""
        if lang_code not in self._pipelines:
            model = self._model()
            from kokoro import KPipeline

            self._pipelines[lang_code] = KPipeline(
                lang_code=lang_code,
                repo_id=REPO,
                model=model,
            )
        return self._pipelines[lang_code]

    def _model(self) -> "KModel":
        if self._kokoro is None:
            path = self.store.require(MODEL)
            from kokoro import KModel

            model = KModel(
                repo_id=REPO,
                config=str(path / "config.json"),
                model=str(path / WEIGHTS),
            )
            self._kokoro = model.to(self.device).eval()
        return self._kokoro
