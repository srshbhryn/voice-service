"""Analysis of recorded speech: verbatim transcript, fluency, pronunciation.

Speech-to-text: CrisperWhisper 2.0 (verbatim and intended text, word
timestamps). Heard sounds: wav2vec2 phoneme recognizer. Dictionary sounds:
espeak-ng. Phoneme recognition is approximate, so single flagged words are
hints and recurring differences are the signal.

- `analyzer`: `Analyzer`, which runs the steps below, and its result
- `whisper`: speech-to-text (CrisperWhisper)
- `phonemes`: heard phones (wav2vec2), given to the words they fall in
- `dictionary`: dictionary pronunciations (espeak-ng)
- `pronunciation`: heard vs. dictionary phones, and recurring differences
- `fluency`: speech rate, fillers, repeats, false starts, pauses
- `languages`: per-language settings
- `words`: a transcribed word
"""

from .analyzer import Analysis, Analyzer
from .fluency import Fluency, Pause
from .languages import LANGUAGES, Language
from .pronunciation import Issue
from .whisper import MODEL_SIZES
from .words import Word

__all__ = [
    "LANGUAGES",
    "MODEL_SIZES",
    "Analysis",
    "Analyzer",
    "Fluency",
    "Issue",
    "Language",
    "Pause",
    "Word",
]
