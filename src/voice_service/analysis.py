"""Analysis of recorded speech: verbatim transcript, fluency, pronunciation.

Speech-to-text: CrisperWhisper 2.0 (verbatim and intended text, word
timestamps). Heard sounds: wav2vec2 phoneme recognizer. Dictionary sounds:
espeak-ng. Phoneme recognition is approximate, so single flagged words are
hints and recurring differences are the signal.
"""

import functools
import itertools
import logging
import re
import threading
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .audio import ANALYSIS_RATE as SR
from .errors import InvalidInput
from .models import ModelSpec, ModelStore, Pool

if TYPE_CHECKING:
    from crisperwhisper import CrisperWhisperModel
    from phonemizer.backend import EspeakBackend
    from transformers import PreTrainedModel, ProcessorMixin

log = logging.getLogger(__name__)

PhonemeRecognizer = tuple["ProcessorMixin", "PreTrainedModel"]

MODEL_SIZES = ("small", "medium", "turbo", "large")
# Speech-to-text weights are converted to CTranslate2 int8 when downloaded;
# the GPU computes in float16 on top of them.
WHISPER_QUANTIZATION = "int8"
COMPUTE_TYPES = {"cpu": "int8", "cuda": "int8_float16"}


def convert_whisper(source: Path, target: Path) -> None:
    """A Hugging Face CrisperWhisper checkpoint → a CTranslate2 model."""
    from crisperwhisper.converter import ensure_ct2_model

    converted = ensure_ct2_model(
        str(source),
        quantization=WHISPER_QUANTIZATION,
        cache_dir=target.parent / "ct2",
    )
    converted.rename(target)


def whisper_model_spec(size: str) -> ModelSpec:
    return ModelSpec(
        name=f"crisperwhisper-{size}",
        description=f"speech-to-text model (CrisperWhisper 2.0 {size})",
        repo=f"nyralabs/CrisperWhisper2.0_{size}",
        patterns=("*.json", "*.txt", "model.safetensors"),
        required=("model.bin", "config.json", "tokenizer.json"),
        convert=convert_whisper,
    )


PHONEME_FILES = (
    "config.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.json",
    "pytorch_model.bin",  # the repo has no safetensors
)
PHONEME_MODEL = ModelSpec(
    name="wav2vec2-phonemes",
    description="phoneme recognizer (wav2vec2-lv-60-espeak-cv-ft)",
    repo="facebook/wav2vec2-lv-60-espeak-cv-ft",
    patterns=PHONEME_FILES,
    required=PHONEME_FILES,
)


@dataclass(frozen=True)
class Language:
    whisper: str  # CrisperWhisper language code
    espeak: str  # espeak-ng voice for dictionary pronunciations
    fillers: frozenset[str]
    # Short words normally reduced in connected speech ("to" → tə), so a
    # difference there is not a mistake.
    function_words: frozenset[str]


LANGUAGES = {
    "en": Language(
        whisper="en",
        espeak="en-us",
        fillers=frozenset("um uh er erm hmm mm ah eh".split()),
        function_words=frozenset(
            "a an the to of and or but in on at for from with by as is are "
            "was were be been am i you he she it we they me him her us them "
            "my your his its our their this that these those there here do "
            "does did have has had will would can could should may might "
            "must not no so if then than just i'm it's that's don't i've "
            "we're you're they're".split(),
        ),
    ),
}

# Multi-sound symbols the phoneme model can emit as one token; split them so
# both sides are spelled the same way.
SPLIT = {
    "əl": ["ə", "l"],
    "ɑːɹ": ["ɑː", "ɹ"],
    "ɔːɹ": ["ɔː", "ɹ"],
    "oːɹ": ["oː", "ɹ"],
    "ɛɹ": ["ɛ", "ɹ"],
    "ɪɹ": ["ɪ", "ɹ"],
    "ʊɹ": ["ʊ", "ɹ"],
    "aɪɚ": ["aɪ", "ɚ"],
    "aɪə": ["aɪ", "ə"],
}
# Pairs that are accent variation or recognizer noise, not errors
# (compared after dropping the length mark ː).
LOOSE = {
    frozenset(p)
    for p in [
        ("ɾ", "t"),
        ("ɾ", "d"),
        ("ə", "ɐ"),
        ("ə", "ᵻ"),
        ("ɪ", "ᵻ"),
        ("ə", "ʌ"),
        ("ɐ", "ʌ"),
        ("ɑ", "ɔ"),
        ("o", "oʊ"),
        ("e", "eɪ"),
        ("ɚ", "ɜ"),
    ]
}


@dataclass
class Word:
    text: str
    start: float
    end: float
    heard: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return re.sub(r"[^\w'-]", "", self.text).lower()

    @property
    def is_event(self) -> bool:  # [um], [uh], [laughter], ...
        return self.text.lstrip().startswith("[")

    @property
    def is_cutoff(self) -> bool:  # false start like "th-"
        return self.key.endswith("-")


@dataclass
class Issue:
    word: Word
    expected_ipa: str
    ops: list[str]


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


# The espeak backends are shared by every analysis; use them with this held.
espeak_lock = threading.Lock()


@functools.cache
def espeak(voice: str) -> "EspeakBackend":
    from phonemizer.backend import EspeakBackend

    return EspeakBackend(voice, with_stress=True)


def transcribe(
    model: "CrisperWhisperModel",
    audio: np.ndarray,
    language: str,
) -> tuple[list[Word], str, str]:
    verbatim, intended = model.transcribe_dual(
        audio,
        sr=SR,
        language=language,
        word_timestamps=True,
    )
    # Returned words always have times; the check is for the type checker.
    words = [
        Word(w.word.strip(), w.start, w.end)
        for w in verbatim.words or []
        if w.word.strip() and w.start is not None and w.end is not None
    ]
    return words, verbatim.text.strip(), intended.text.strip()


def recognize_phones(
    recognizer: "PhonemeRecognizer",
    audio: np.ndarray,
) -> list[tuple[str, float]]:
    """Greedy CTC decode → (phone, time in seconds) for every phone heard."""
    import torch

    processor, model = recognizer
    tokenizer = processor.tokenizer
    special = set(tokenizer.all_special_ids)

    phones = []
    window = 30 * SR
    for offset in range(0, len(audio), window):
        piece = audio[offset : offset + window]
        if len(piece) < SR // 10:
            break
        inputs = processor(piece, sampling_rate=SR, return_tensors="pt")
        with torch.inference_mode():
            values = inputs.input_values.to(model.device)
            ids = model(values).logits[0].argmax(-1).tolist()
        frame = len(piece) / SR / len(ids)
        prev = None
        for i, token_id in enumerate(ids):
            if token_id != prev and token_id not in special:
                phone = tokenizer.convert_ids_to_tokens(token_id)
                phones.append((phone, offset / SR + (i + 0.5) * frame))
            prev = token_id
    return phones


def assign_phones(
    words: list[Word],
    phones: list[tuple[str, float]],
    max_gap: float = 0.15,
) -> None:
    for phone, t in phones:
        nearest = min(words, key=functools.partial(distance, t=t))
        if distance(nearest, t) <= max_gap:
            nearest.heard.append(phone)


def distance(w: Word, t: float) -> float:
    """Seconds from time `t` to word `w`; 0 if `t` falls within it."""
    if w.start <= t <= w.end:
        return 0.0
    return min(abs(t - w.start), abs(t - w.end))


def split_phones(phones: list[str]) -> list[str]:
    return [part for p in phones for part in SPLIT.get(p, [p])]


def dictionary_phones(
    keys: list[str],
    voice: str,
) -> dict[str, tuple[str, list[str]]]:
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
        result[key] = (ipa, split_phones([p for p in bare if p]))
    return result


def same(a: str, b: str) -> bool:
    a, b = a.replace("ː", ""), b.replace("ː", "")
    return a == b or frozenset((a, b)) in LOOSE


def diff(expected: list[str], heard: list[str]) -> list[str]:
    """Edit operations turning expected into heard.

    'θ→t' (substituted), '−d' (dropped), '+ə' (added).
    """
    n, m = len(expected), len(heard)
    cost = [
        [i + j if i == 0 or j == 0 else 0 for j in range(m + 1)]
        for i in range(n + 1)
    ]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
                cost[i - 1][j - 1]
                + (0 if same(expected[i - 1], heard[j - 1]) else 1),
            )
    ops, i, j = [], n, m
    while i or j:
        if (
            i
            and j
            and cost[i][j]
            == cost[i - 1][j - 1]
            + (0 if same(expected[i - 1], heard[j - 1]) else 1)
        ):
            if not same(expected[i - 1], heard[j - 1]):
                ops.append(f"{expected[i - 1]}→{heard[j - 1]}")
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(f"−{expected[i - 1]}")
            i -= 1
        else:
            ops.append(f"+{heard[j - 1]}")
            j -= 1
    return ops[::-1]


def find_issues(words: list[Word], language: Language) -> list[Issue]:
    candidates = [
        w
        for w in words
        if not w.is_event
        and not w.is_cutoff
        and w.key
        and w.key not in language.function_words
        and w.heard
    ]
    dictionary = dictionary_phones(
        sorted({w.key for w in candidates}),
        language.espeak,
    )
    issues = []
    for w in candidates:
        ipa, expected = dictionary.get(w.key, ("", []))
        if not expected:
            continue
        ops = diff(expected, split_phones(w.heard))
        if ops:
            issues.append(Issue(w, ipa, ops))
    return issues


def fluency(result: Analysis, pause_min: float) -> Fluency:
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


def recurring(issues: list[Issue]) -> dict[str, list[str]]:
    """Sound differences seen in at least two words, most frequent first."""
    seen = defaultdict(list)
    for issue in issues:
        for op in dict.fromkeys(issue.ops):
            seen[op].append(issue.word.key)
    found = {
        op: list(dict.fromkeys(ws)) for op, ws in seen.items() if len(ws) >= 2
    }
    return dict(sorted(found.items(), key=lambda kv: -len(kv[1])))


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
        if model_size not in MODEL_SIZES:
            raise ValueError(
                f"unknown model size {model_size!r}; "
                f"use one of: {', '.join(MODEL_SIZES)}",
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
        return [whisper_model_spec(self.model_size), PHONEME_MODEL]

    def load(self) -> None:
        self._whisper.load()
        self._phonemes.load()
        with espeak_lock:
            for language in LANGUAGES.values():
                espeak(language.espeak)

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
        with self._whisper.take() as whisper:
            words, verbatim, intended = transcribe(
                whisper,
                audio,
                lang.whisper,
            )
        log.info(
            "transcribed %.1fs of audio in %.1fs",
            duration,
            time.monotonic() - started,
        )

        issues = None
        if pronunciation:
            started = time.monotonic()
            issues = []
            if words:
                with self._phonemes.take() as recognizer:
                    phones = recognize_phones(recognizer, audio)
                assign_phones(words, phones)
                issues = find_issues(words, lang)
            log.info(
                "checked pronunciation in %.1fs",
                time.monotonic() - started,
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
        path = self.store.require(whisper_model_spec(self.model_size))
        from crisperwhisper import CrisperWhisperModel

        return CrisperWhisperModel(
            str(path),
            backend="ct2",
            device=self.device,
            compute_type=COMPUTE_TYPES[self.device],
        )

    def _load_phonemes(self) -> "PhonemeRecognizer":
        path = self.store.require(PHONEME_MODEL)
        from transformers import AutoModelForCTC, AutoProcessor

        processor = AutoProcessor.from_pretrained(path)
        model = AutoModelForCTC.from_pretrained(path)
        return processor, model.to(self.device).eval()
