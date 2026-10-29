"""Audio files in and out: what crosses the wire is always an encoded file."""

import io

import numpy as np
import soundfile as sf
import soxr

from .errors import InvalidInput

ANALYSIS_RATE = 16000  # what the speech-to-text and phoneme models expect


def decode(data: bytes, sample_rate: int = ANALYSIS_RATE) -> np.ndarray:
    """An audio file (WAV, FLAC, OGG, MP3) → mono float32 samples at `sample_rate`."""
    if not data:
        raise InvalidInput("no audio")
    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except (sf.SoundFileError, RuntimeError) as e:
        raise InvalidInput(f"can't decode audio: {e}") from None
    audio = audio.mean(axis=1)
    return soxr.resample(audio, sr, sample_rate) if sr != sample_rate else audio


def encode_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    """Mono float samples → a 16-bit PCM WAV file."""
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()
