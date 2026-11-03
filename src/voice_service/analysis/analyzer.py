"""The analysis engine: transcribe, then check pronunciation."""

import logging
import time
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..audio import ANALYSIS_RATE as SR
from ..errors import InvalidInput
from ..models import ModelSpec, ModelStore, Pool
from . import dictionary, phonemes, whisper
from .languages import LANGUAGES
from .pronunciation import Issue, find_issues
from .words import Word

if TYPE_CHECKING:
    from crisperwhisper import CrisperWhisperModel

log = logging.getLogger(__name__)


@dataclass
class Analysis:
    duration: float
    model: str
    language: str
    words: list[Word]
    verbatim: str
    intended: str
    issues: list[Issue] | None  # None = pronunciation check skipped

    def is_filler(self, word: Word) -> bool:
        return word.is_event and word.key in LANGUAGES[self.language].fillers


class Analyzer:
    """Thread-safe front for the analysis models.

    Keeps up to `asr_instances` copies of the speech-to-text model and
    `phoneme_instances` of the phoneme recognizer, so that many analyses run
    at once; an analysis uses one of each in turn. They load from `store` on
    `load`, or else when needed.
    """

    def __init__(
        self,
        store: ModelStore,
        model_size: str = "medium",
        device: str = "cpu",
        asr_instances: int = 1,
        phoneme_instances: int = 1,
    ) -> None:
        if model_size not in whisper.MODEL_SIZES:
            raise ValueError(
                f"unknown model size {model_size!r}; "
                f"use one of: {', '.join(whisper.MODEL_SIZES)}",
            )
        self.store = store
        self.model_size = model_size
        self.device = device
        self._whisper = Pool(self._load_whisper, asr_instances)
        self._phonemes = Pool(self._load_phonemes, phoneme_instances)

    @property
    def asr_instances(self) -> int:
        return self._whisper.size

    @property
    def phoneme_instances(self) -> int:
        return self._phonemes.size

    def models(self) -> list[ModelSpec]:
        return [whisper.model_spec(self.model_size), phonemes.MODEL]

    def load(self) -> None:
        self._whisper.load()
        self._phonemes.load()
        for language in LANGUAGES.values():
            dictionary.load(language.espeak)

    def analyze(
        self,
        audio: np.ndarray,
        language: str = "en",
        pronunciation: bool = True,
    ) -> Analysis:
        """`audio`: mono float32 samples at ANALYSIS_RATE."""
        if language not in LANGUAGES:
            raise InvalidInput(
                f"unsupported language {language!r}; "
                f"supported: {', '.join(LANGUAGES)}",
            )
        if len(audio) < SR // 10:
            raise InvalidInput("audio is shorter than 0.1 s")
        return self._run(audio, language, pronunciation)

    def _run(
        self,
        audio: np.ndarray,
        language: str,
        pronunciation: bool,
    ) -> Analysis:
        warnings.filterwarnings("ignore")
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()

        lang = LANGUAGES[language]
        duration = len(audio) / SR
        started = time.monotonic()
        with self._whisper.take() as model:
            words, verbatim, intended = whisper.transcribe(
                model,
                audio,
                lang.whisper,
            )
        elapsed = time.monotonic() - started
        log.info(
            "transcribed %.1fs of audio in %.1fs",
            duration,
            elapsed,
            extra={
                "step": "transcribe",
                "audio_seconds": round(duration, 2),
                "elapsed_seconds": round(elapsed, 2),
            },
        )

        issues = None
        if pronunciation:
            started = time.monotonic()
            issues = []
            if words:
                with self._phonemes.take() as recognizer:
                    phones = phonemes.recognize(recognizer, audio)
                phonemes.assign(words, phones)
                issues = find_issues(words, lang)
            elapsed = time.monotonic() - started
            log.info(
                "checked pronunciation in %.1fs",
                elapsed,
                extra={
                    "step": "pronunciation",
                    "audio_seconds": round(duration, 2),
                    "elapsed_seconds": round(elapsed, 2),
                },
            )
        return Analysis(
            duration,
            f"CrisperWhisper 2.0 {self.model_size}",
            language,
            words,
            verbatim,
            intended,
            issues,
        )

    def _load_whisper(self) -> "CrisperWhisperModel":
        return whisper.load(self.store, self.model_size, self.device)

    def _load_phonemes(self) -> phonemes.Recognizer:
        return phonemes.load(self.store, self.device)
