"""Engines with the models faked out, and helpers shared by the tests."""

import io
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_service import analysis, tts
from voice_service.analysis import Analysis, Issue, Word
from voice_service.models import ModelStore
from voice_service.service import VoiceService

# Nothing is installed here: real engines fail with ModelMissing.
NO_MODELS = ModelStore(Path("/nonexistent"))


class FakeSynthesizer(tts.Synthesizer):
    def _generate(self, text, voice, speed):
        return tts.Speech(
            np.zeros(tts.SAMPLE_RATE // 10, np.float32),
            tts.SAMPLE_RATE,
            [f"ipa of {text}"],
        )


class FakeAnalyzer(analysis.Analyzer):
    def _run(self, audio, language, pronunciation):
        words = [
            Word("I", 0.0, 0.2),
            Word("[um]", 0.3, 0.5),
            Word("think", 1.5, 1.9, heard=["t", "ɪ", "ŋ", "k"]),
        ]
        issues = [Issue(words[2], "θˈɪŋk", ["θ→t"])] if pronunciation else None
        return Analysis(
            len(audio) / 16000,
            "fake",
            language,
            words,
            "I [um] think",
            "I think",
            issues,
        )


class BrokenAnalyzer(analysis.Analyzer):
    def _run(self, audio, language, pronunciation):
        raise ValueError("a bug inside the engine")


def fake_service() -> VoiceService:
    return VoiceService(FakeSynthesizer(NO_MODELS), FakeAnalyzer(NO_MODELS))


def wav(seconds: float, sample_rate: int = 44100, channels: int = 2) -> bytes:
    buf = io.BytesIO()
    sf.write(
        buf,
        np.zeros((int(seconds * sample_rate), channels), np.float32),
        sample_rate,
        format="WAV",
    )
    return buf.getvalue()
