"""Text-to-speech with Kokoro-82M."""

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .errors import InvalidInput
from .models import ModelSpec, ModelStore, Pool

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


# One Kokoro instance: a text-to-phoneme pipeline per accent (voice[0]),
# sharing one model.
Kokoro = dict[str, "KPipeline"]


class Synthesizer:
    """Thread-safe front for Kokoro.

    Keeps up to `instances` copies of the model, so that many requests run at
    once. They load from `store`, with every voice, on `load`, or else when
    needed.
    """

    def __init__(
        self,
        store: ModelStore,
        device: str = "cpu",
        instances: int = 1,
    ) -> None:
        self.store = store
        self.device = device
        self._kokoro = Pool(self._load_kokoro, instances)

    @property
    def instances(self) -> int:
        return self._kokoro.size

    def models(self) -> list[ModelSpec]:
        return [MODEL]

    def load(self) -> None:
        self._kokoro.load()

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
        return self._generate(text, voice, speed)

    def _generate(self, text: str, voice: str, speed: float) -> Speech:
        warnings.filterwarnings("ignore")
        chunks, ipa = [], []
        pack = self._voice_pack(voice)
        with self._kokoro.take() as kokoro:
            results = kokoro[voice[0]](text, voice=pack, speed=speed)
            for _graphemes, phonemes, audio in results:
                ipa.append(phonemes)
                if audio is not None:
                    chunks.append(audio.numpy())
        if not chunks:
            raise RuntimeError("Kokoro produced no audio")
        return Speech(np.concatenate(chunks), SAMPLE_RATE, ipa)

    def _voice_pack(self, voice: str) -> str:
        return str(self.store.path(MODEL) / "voices" / f"{voice}.pt")

    def _load_kokoro(self) -> Kokoro:
        path = self.store.require(MODEL)
        from kokoro import KModel, KPipeline

        model = KModel(
            repo_id=REPO,
            config=str(path / "config.json"),
            model=str(path / WEIGHTS),
        )
        model = model.to(self.device).eval()
        kokoro: Kokoro = {}
        for name in VOICES:
            if name[0] not in kokoro:
                kokoro[name[0]] = KPipeline(
                    lang_code=name[0],
                    repo_id=REPO,
                    model=model,
                )
            kokoro[name[0]].load_voice(self._voice_pack(name))
        return kokoro
