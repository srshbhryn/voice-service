"""Python client for VoiceService: text-to-speech and analysis of speech.

    from pathlib import Path
    from voice_client import VoiceClient

    with VoiceClient("localhost:50051") as voice:
        speech = voice.synthesize("Could you walk me through it?")
        Path("question.wav").write_bytes(speech.audio)

        result = voice.analyze("answer.wav")
        print(result.verbatim, result.fluency.words_per_minute)

The service never records or plays audio: you send and receive encoded audio
files as bytes, and record and play them yourself.

Independent of the server: it needs only grpcio, protobuf and
grpcio-health-checking, plus the `voice.v1` stubs generated from
proto/voice/v1/voice.proto.
"""

from .client import VoiceClient
from .errors import (
    InvalidInputError,
    ModelsUnavailableError,
    ServiceUnavailableError,
    VoiceError,
)
from .types import (
    Analysis,
    Fluency,
    Pause,
    Pronunciation,
    PronunciationIssue,
    RecurringDifference,
    Speech,
    Voice,
    Voices,
    Word,
)

__all__ = [
    "VoiceClient",
    "VoiceError",
    "InvalidInputError",
    "ServiceUnavailableError",
    "ModelsUnavailableError",
    "Speech",
    "Voice",
    "Voices",
    "Analysis",
    "Word",
    "Fluency",
    "Pause",
    "Pronunciation",
    "PronunciationIssue",
    "RecurringDifference",
]
