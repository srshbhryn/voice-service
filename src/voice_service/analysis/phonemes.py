"""Heard phones: the wav2vec2 phoneme recognizer.

It hears sounds, not words: each phone it hears goes to the word being
spoken at that moment.
"""

import functools
from typing import TYPE_CHECKING

import numpy as np

from ..audio import ANALYSIS_RATE as SR
from ..models import ModelSpec, ModelStore
from .words import Word

if TYPE_CHECKING:
    from transformers import PreTrainedModel, ProcessorMixin

Recognizer = tuple["ProcessorMixin", "PreTrainedModel"]

FILES = (
    "config.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.json",
    "pytorch_model.bin",  # the repo has no safetensors
)
MODEL = ModelSpec(
    name="wav2vec2-phonemes",
    description="phoneme recognizer (wav2vec2-lv-60-espeak-cv-ft)",
    repo="facebook/wav2vec2-lv-60-espeak-cv-ft",
    patterns=FILES,
    required=FILES,
)


def load(store: ModelStore, device: str) -> Recognizer:
    path = store.require(MODEL)
    from transformers import AutoModelForCTC, AutoProcessor

    processor = AutoProcessor.from_pretrained(path)
    model = AutoModelForCTC.from_pretrained(path)
    return processor, model.to(device).eval()


def recognize(
    recognizer: Recognizer,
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


def assign(
    words: list[Word],
    phones: list[tuple[str, float]],
    max_gap: float = 0.15,
) -> None:
    """Add each phone to the `heard` of the word it falls in or is nearest.

    Phones more than `max_gap` seconds from every word are dropped.
    """
    for phone, t in phones:
        nearest = min(words, key=functools.partial(distance, t=t))
        if distance(nearest, t) <= max_gap:
            nearest.heard.append(phone)


def distance(w: Word, t: float) -> float:
    """Seconds from time `t` to word `w`; 0 if `t` falls within it."""
    if w.start <= t <= w.end:
        return 0.0
    return min(abs(t - w.start), abs(t - w.end))
