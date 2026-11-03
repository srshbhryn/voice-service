"""VoiceClient: a blocking client for VoiceService."""

import os
from collections.abc import Callable
from typing import TypeVar

import grpc
from google.protobuf.message import Message
from grpc_health.v1 import health_pb2, health_pb2_grpc

from voice.v1 import voice_pb2, voice_pb2_grpc

from .errors import from_rpc_error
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

# Encoded audio file contents, or the path of an audio file.
Audio = bytes | bytearray | memoryview | str | os.PathLike

DEFAULT_ADDRESS = "localhost:50051"
SYNTHESIZE_TIMEOUT = 120.0
# CPU transcription of a few minutes of audio can take a while.
ANALYZE_TIMEOUT = 600.0
LIST_VOICES_TIMEOUT = 10.0

_Response = TypeVar("_Response")


class VoiceClient:
    """A connection to a VoiceService server.

    Thread-safe; reuse one client rather than making one per call. Use it as a
    context manager, or call close() when done. Failed calls raise VoiceError
    (InvalidInputError for bad input, ServiceUnavailableError when the server
    can't be reached).

    Unset arguments (empty string, 0) mean "use the server's default".
    """

    def __init__(
        self,
        address: str = DEFAULT_ADDRESS,
        *,
        max_message_mb: int = 64,
        credentials: grpc.ChannelCredentials | None = None,
    ) -> None:
        """Connect to `address` ("host:port").

        Plaintext unless `credentials` are given (e.g.
        grpc.ssl_channel_credentials()). `max_message_mb` must allow the
        largest audio file sent or received.
        """
        options = [
            ("grpc.max_send_message_length", max_message_mb * 1024 * 1024),
            ("grpc.max_receive_message_length", max_message_mb * 1024 * 1024),
        ]
        if credentials is None:
            self._channel = grpc.insecure_channel(address, options=options)
        else:
            self._channel = grpc.secure_channel(
                address,
                credentials,
                options=options,
            )
        self._stub = voice_pb2_grpc.VoiceServiceStub(self._channel)
        self._health = health_pb2_grpc.HealthStub(self._channel)

    def synthesize(
        self,
        text: str,
        *,
        voice: str = "",
        speed: float = 0.0,
        timeout: float | None = SYNTHESIZE_TIMEOUT,
    ) -> Speech:
        """Turn text into speech.

        `voice` is a name from list_voices(); `speed` 1.0 is normal, 0.8
        slower.
        """
        request = voice_pb2.SynthesizeRequest(
            text=text,
            voice=voice,
            speed=speed,
        )
        response = self._call(self._stub.Synthesize, request, timeout)
        return Speech(
            audio=response.audio,
            sample_rate=response.sample_rate,
            duration_seconds=response.duration_seconds,
            ipa=list(response.ipa),
        )

    def analyze(
        self,
        audio: Audio,
        *,
        language: str = "",
        skip_pronunciation: bool = False,
        pause_min_seconds: float = 0.0,
        timeout: float | None = ANALYZE_TIMEOUT,
    ) -> Analysis:
        """Transcribe a recording and measure it.

        Returns verbatim and intended text, word timings, fluency and
        pronunciation hints.

        `audio` is a WAV, FLAC, OGG or MP3 file, as bytes or a path; any
        sample rate, mono or stereo. `language` defaults to "en" (the only
        one for now). `skip_pronunciation` makes it faster and leaves
        `pronunciation` None. Gaps of at least `pause_min_seconds` (default
        0.5) count as pauses.
        """
        if isinstance(audio, (str, os.PathLike)):
            with open(audio, "rb") as f:
                audio = f.read()
        request = voice_pb2.AnalyzeRequest(
            audio=bytes(audio),
            language=language,
            skip_pronunciation=skip_pronunciation,
            pause_min_seconds=pause_min_seconds,
        )
        return _analysis(self._call(self._stub.Analyze, request, timeout))

    def list_voices(
        self,
        *,
        timeout: float | None = LIST_VOICES_TIMEOUT,
    ) -> Voices:
        """The voices synthesize() accepts, and the default one."""
        response = self._call(
            self._stub.ListVoices,
            voice_pb2.ListVoicesRequest(),
            timeout,
        )
        return Voices(
            voices=[
                Voice(v.name, v.language, v.description)
                for v in response.voices
            ],
            default=response.default_voice,
        )

    def is_ready(self, *, timeout: float = 3.0) -> bool:
        """Whether the server is up and ready to serve.

        It isn't while the server is loading its models.
        """
        try:
            response = self._health.Check(
                health_pb2.HealthCheckRequest(),
                timeout=timeout,
            )
        except grpc.RpcError:
            return False
        return response.status == health_pb2.HealthCheckResponse.SERVING

    def close(self) -> None:
        self._channel.close()

    def __enter__(self) -> "VoiceClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @staticmethod
    def _call(
        method: Callable[..., _Response],
        request: Message,
        timeout: float | None,
    ) -> _Response:
        try:
            return method(request, timeout=timeout)
        except grpc.RpcError as e:
            raise from_rpc_error(e) from None


def _analysis(response: voice_pb2.AnalyzeResponse) -> Analysis:
    fluency = response.fluency
    pronunciation = None
    if response.HasField("pronunciation"):
        pronunciation = Pronunciation(
            issues=[
                PronunciationIssue(
                    i.word,
                    i.start_seconds,
                    i.expected_ipa,
                    i.heard,
                    list(i.differences),
                )
                for i in response.pronunciation.issues
            ],
            recurring=[
                RecurringDifference(r.difference, list(r.words))
                for r in response.pronunciation.recurring
            ],
        )
    return Analysis(
        duration_seconds=response.duration_seconds,
        model=response.model,
        verbatim=response.verbatim,
        intended=response.intended,
        words=[
            Word(
                w.text,
                w.start_seconds,
                w.end_seconds,
                w.event,
                w.filler,
                w.false_start,
                list(w.heard_phones),
            )
            for w in response.words
        ],
        fluency=Fluency(
            words_per_minute=fluency.words_per_minute,
            word_count=fluency.word_count,
            speaking_seconds=fluency.speaking_seconds,
            fillers=dict(fluency.fillers),
            repeats=fluency.repeats,
            false_starts=fluency.false_starts,
            pauses=[
                Pause(p.start_seconds, p.seconds, p.before_word)
                for p in fluency.pauses
            ],
        ),
        pronunciation=pronunciation,
    )
