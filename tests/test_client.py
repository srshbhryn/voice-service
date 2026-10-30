"""The client library against a real server, with the models faked out."""

import io

import pytest
import soundfile as sf
from grpc_health.v1 import health_pb2

from fakes import NO_MODELS, FakeAnalyzer, fake_service, wav
from voice_client import (
    InvalidInputError,
    ModelsUnavailableError,
    ServiceUnavailableError,
    VoiceClient,
)
from voice_service import tts
from voice_service.grpc_server import VoiceServicer, build_server, set_health
from voice_service.service import VoiceService


@pytest.fixture(scope="module")
def server():
    server, health_servicer, port = build_server(
        VoiceServicer(fake_service()),
        "localhost:0",
    )
    server.start()
    yield health_servicer, f"localhost:{port}"
    server.stop(grace=None)


@pytest.fixture
def client(server):
    health_servicer, address = server
    set_health(health_servicer, health_pb2.HealthCheckResponse.SERVING)
    with VoiceClient(address) as client:
        yield client


def test_synthesize_returns_the_recording(client):
    speech = client.synthesize("Hello")
    samples, sample_rate = sf.read(io.BytesIO(speech.audio))
    assert sample_rate == speech.sample_rate == tts.SAMPLE_RATE
    assert (
        len(samples) / sample_rate
        == pytest.approx(speech.duration_seconds)
        == pytest.approx(0.1)
    )
    assert speech.ipa == ["ipa of Hello"]


def test_synthesize_rejects_bad_input(client):
    with pytest.raises(InvalidInputError) as e:
        client.synthesize("Hi", voice="nobody")
    assert e.value.code == "INVALID_ARGUMENT"


def test_analyze_bytes(client):
    result = client.analyze(wav(2.0))
    assert result.duration_seconds == pytest.approx(2.0)
    assert (result.verbatim, result.intended) == ("I [um] think", "I think")
    assert [(w.text, w.filler) for w in result.words] == [
        ("I", False),
        ("[um]", True),
        ("think", False),
    ]
    assert result.words[2].heard_phones == ["t", "ɪ", "ŋ", "k"]
    assert result.fluency.fillers == {"um": 1}
    assert [(p.seconds, p.before_word) for p in result.fluency.pauses] == [
        (pytest.approx(1.0), "think"),
    ]
    issue = result.pronunciation.issues[0]
    assert (issue.word, issue.expected_ipa, issue.heard, issue.differences) == (
        "think",
        "θˈɪŋk",
        "tɪŋk",
        ["θ→t"],
    )


def test_analyze_path(client, tmp_path):
    path = tmp_path / "speech.wav"
    path.write_bytes(wav(1.0))
    assert client.analyze(path, skip_pronunciation=True).pronunciation is None
    assert client.analyze(str(path)).pronunciation is not None


def test_analyze_rejects_bad_audio(client):
    with pytest.raises(InvalidInputError):
        client.analyze(b"not audio")


def test_list_voices(client):
    voices = client.list_voices()
    assert voices.default in [v.name for v in voices.voices]


def test_is_ready(server, client):
    assert client.is_ready()
    set_health(server[0], health_pb2.HealthCheckResponse.NOT_SERVING)
    assert not client.is_ready()


def test_unreachable_server():
    with VoiceClient("localhost:1") as client:
        assert not client.is_ready(timeout=1)
        with pytest.raises(ServiceUnavailableError):
            client.list_voices(timeout=1)


def test_missing_models():
    server, _, port = build_server(
        VoiceServicer(
            VoiceService(tts.Synthesizer(NO_MODELS), FakeAnalyzer(NO_MODELS)),
        ),
        "localhost:0",
    )
    server.start()
    try:
        with (
            VoiceClient(f"localhost:{port}") as client,
            pytest.raises(ModelsUnavailableError),
        ):
            client.synthesize("Hello")
    finally:
        server.stop(grace=None)
