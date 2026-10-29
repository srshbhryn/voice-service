"""What the client returns: plain dataclasses mirroring proto/voice/v1/voice.proto.

Times are in seconds from the start of the recording. IPA strings carry stress
marks where the proto says so.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Speech:
    """Synthesized speech."""
    audio: bytes  # a WAV file, mono, 16-bit PCM
    sample_rate: int
    duration_seconds: float
    # How the text was pronounced: IPA, one entry per chunk the text was split into.
    ipa: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Voice:
    name: str
    language: str  # language and accent, e.g. "en-US", "en-GB"
    description: str


@dataclass(frozen=True)
class Voices:
    voices: list[Voice]
    default: str  # the name of the voice used when none is given


@dataclass(frozen=True)
class Word:
    text: str
    start_seconds: float
    end_seconds: float
    event: bool = False  # a non-speech event in brackets, like "[um]" or "[laughter]"
    filler: bool = False  # a filler event: [um], [uh], …
    false_start: bool = False  # a cut-off word like "th-"
    heard_phones: list[str] = field(default_factory=list)  # IPA phones heard during the word


@dataclass(frozen=True)
class Pause:
    start_seconds: float
    seconds: float
    before_word: str  # the word after the pause


@dataclass(frozen=True)
class Fluency:
    words_per_minute: int
    word_count: int
    speaking_seconds: float  # from the first word's start to the last word's end
    fillers: dict[str, int]  # filler → how many times it occurred
    repeats: int  # the same word twice in a row
    false_starts: int
    pauses: list[Pause]


@dataclass(frozen=True)
class PronunciationIssue:
    word: str
    start_seconds: float
    expected_ipa: str  # dictionary pronunciation
    heard: str
    # Edits from expected to heard: "θ→t" (substituted), "−d" (dropped), "+ə" (added).
    differences: list[str]


@dataclass(frozen=True)
class RecurringDifference:
    difference: str
    words: list[str]


@dataclass(frozen=True)
class Pronunciation:
    """Approximate: a single issue is a hint, recurring differences are the signal. Stress is not measured."""
    issues: list[PronunciationIssue]
    recurring: list[RecurringDifference]  # seen in at least two words, most frequent first


@dataclass(frozen=True)
class Analysis:
    duration_seconds: float
    model: str  # the speech-to-text model that produced the transcript
    verbatim: str  # exactly what was said, with fillers, repeats and false starts
    intended: str  # what the speaker meant to say: the verbatim text cleaned up
    words: list[Word]  # the words of the verbatim transcript, in order
    fluency: Fluency
    pronunciation: Pronunciation | None  # None when the pronunciation check was skipped
