"""Speech-to-text: CrisperWhisper 2.0.

One pass gives the verbatim and the intended transcript, and timings for
the verbatim words.
"""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..audio import ANALYSIS_RATE as SR
from ..models import ModelSpec, ModelStore
from .words import Word

if TYPE_CHECKING:
    from crisperwhisper import CrisperWhisperModel

MODEL_SIZES = ("small", "medium", "turbo", "large")
# Weights are converted to CTranslate2 int8 when downloaded; the GPU computes
# in float16 on top of them.
QUANTIZATION = "int8"
COMPUTE_TYPES = {"cpu": "int8", "cuda": "int8_float16"}


def convert(source: Path, target: Path) -> None:
    """A Hugging Face CrisperWhisper checkpoint → a CTranslate2 model."""
    from crisperwhisper.converter import ensure_ct2_model

    converted = ensure_ct2_model(
        str(source),
        quantization=QUANTIZATION,
        cache_dir=target.parent / "ct2",
    )
    converted.rename(target)


def model_spec(size: str) -> ModelSpec:
    return ModelSpec(
        name=f"crisperwhisper-{size}",
        description=f"speech-to-text model (CrisperWhisper 2.0 {size})",
        repo=f"nyralabs/CrisperWhisper2.0_{size}",
        patterns=("*.json", "*.txt", "model.safetensors"),
        required=("model.bin", "config.json", "tokenizer.json"),
        convert=convert,
    )


def load(store: ModelStore, size: str, device: str) -> "CrisperWhisperModel":
    path = store.require(model_spec(size))
    from crisperwhisper import CrisperWhisperModel

    return CrisperWhisperModel(
        str(path),
        backend="ct2",
        device=device,
        compute_type=COMPUTE_TYPES[device],
    )


def transcribe(
    model: "CrisperWhisperModel",
    audio: np.ndarray,
    language: str,
) -> tuple[list[Word], str, str]:
    """→ (words of the verbatim transcript, verbatim text, intended text)."""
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
