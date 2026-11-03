"""The service's operations, shared by every frontend: the gRPC server, the
RunPod worker and the command line.

Audio goes in and out as encoded files (bytes). Arguments and results are
named and shaped like the API (proto/voice/v1/voice.proto), and empty
arguments mean the API's defaults, so a frontend only translates to and from
its wire format.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from . import analysis, audio, models, tts
from .analysis import Fluency
from .errors import InvalidInput, ModelMissing

log = logging.getLogger(__name__)

DEFAULT_SPEED = 1.0
DEFAULT_LANGUAGE = "en"
DEFAULT_PAUSE = 0.5  # seconds


@dataclass
class Voices:
    voices: list[tts.Voice]
    default_voice: str


@dataclass
class Speech:
    audio: bytes  # a WAV file, mono, 16-bit PCM
    sample_rate: int
    duration_seconds: float
    ipa: list[str]  # one entry per chunk the text was split into


@dataclass
class Word:
    text: str
    start_seconds: float
    end_seconds: float
    event: bool
    filler: bool
    false_start: bool
    heard_phones: list[str]


@dataclass
class PronunciationIssue:
    word: str
    start_seconds: float
    expected_ipa: str
    heard: str
    differences: list[str]


@dataclass
class RecurringDifference:
    difference: str
    words: list[str]


@dataclass
class Pronunciation:
    issues: list[PronunciationIssue]
    recurring: list[RecurringDifference]


@dataclass
class Report:
    """What Analyze returns."""

    duration_seconds: float
    model: str
    verbatim: str
    intended: str
    words: list[Word]
    fluency: Fluency
    pronunciation: Pronunciation | None  # None when skipped


class VoiceService:
    def __init__(
        self,
        synthesizer: tts.Synthesizer,
        analyzer: analysis.Analyzer,
    ) -> None:
        self.synthesizer = synthesizer
        self.analyzer = analyzer

    @classmethod
    def create(
        cls,
        models_dir: Path,
        device: str = "auto",
        asr_model: str = "medium",
        tts_instances: int = 1,
        asr_instances: int = 1,
        phoneme_instances: int = 1,
    ) -> "VoiceService":
        """The service with the real engines; nothing is loaded yet.

        `*_instances`: how many copies of each model to keep, i.e. how many
        requests may use it at once.
        """
        store = models.ModelStore(models_dir)
        device = models.resolve_device(device)
        return cls(
            tts.Synthesizer(store, device, tts_instances),
            analysis.Analyzer(
                store,
                asr_model,
                device,
                asr_instances,
                phoneme_instances,
            ),
        )

    def check_models(self) -> bool:
        """Log the models that aren't installed; True if all are."""
        complete = True
        for engine in (self.synthesizer, self.analyzer):
            for spec in engine.store.missing(engine.models()):
                complete = False
                log.warning(
                    "%s isn't installed in %s; requests that need it will "
                    "fail until it is (`python -m voice_service download`)",
                    spec.name,
                    engine.store.root,
                    extra={"model": spec.name},
                )
        return complete

    def load(self) -> None:
        """Load the installed models now, rather than on first use.

        Servers do this at startup; one-off commands load only what they use.
        """
        log.info(
            "loading models on %s: text-to-speech ×%d, speech-to-text "
            "(CrisperWhisper %s) ×%d, phoneme recognizer ×%d…",
            self.analyzer.device,
            self.synthesizer.instances,
            self.analyzer.model_size,
            self.analyzer.asr_instances,
            self.analyzer.phoneme_instances,
        )
        for engine in (self.synthesizer, self.analyzer):
            try:
                engine.load()
            except ModelMissing as e:
                log.error("can't load: %s", e)
        log.info("done loading models")

    def voices(self) -> Voices:
        return Voices(list(tts.VOICES.values()), tts.DEFAULT_VOICE)

    def synthesize(
        self,
        text: str,
        voice: str = "",
        speed: float = 0.0,
    ) -> Speech:
        speech = self.synthesizer.synthesize(
            text,
            voice or tts.DEFAULT_VOICE,
            speed or DEFAULT_SPEED,
        )
        return Speech(
            audio.encode_wav(speech.audio, speech.sample_rate),
            speech.sample_rate,
            speech.duration,
            speech.ipa,
        )

    def analyze(
        self,
        audio_file: bytes,
        language: str = "",
        skip_pronunciation: bool = False,
        pause_min_seconds: float = 0.0,
    ) -> Report:
        """`audio_file`: WAV, FLAC, OGG or MP3, any sample rate."""
        if pause_min_seconds < 0:
            raise InvalidInput("pause_min_seconds can't be negative")
        result = self.analyzer.analyze(
            audio.decode(audio_file),
            language or DEFAULT_LANGUAGE,
            pronunciation=not skip_pronunciation,
        )
        return report(result, pause_min_seconds or DEFAULT_PAUSE)


def report(result: analysis.Analysis, pause_min: float) -> Report:
    pronunciation = None
    if result.issues is not None:
        pronunciation = Pronunciation(
            issues=[
                PronunciationIssue(
                    word=i.word.key,
                    start_seconds=i.word.start,
                    expected_ipa=i.expected_ipa,
                    heard="".join(
                        analysis.pronunciation.split_phones(i.word.heard),
                    ),
                    differences=i.ops,
                )
                for i in result.issues
            ],
            recurring=[
                RecurringDifference(difference=op, words=words)
                for op, words in analysis.pronunciation.recurring(
                    result.issues,
                ).items()
            ],
        )
    return Report(
        duration_seconds=result.duration,
        model=result.model,
        verbatim=result.verbatim,
        intended=result.intended,
        words=[
            Word(
                text=w.text,
                start_seconds=w.start,
                end_seconds=w.end,
                event=w.is_event,
                filler=result.is_filler(w),
                false_start=w.is_cutoff,
                heard_phones=w.heard,
            )
            for w in result.words
        ],
        fluency=analysis.fluency.measure(result, pause_min),
        pronunciation=pronunciation,
    )
