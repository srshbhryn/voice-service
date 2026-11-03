"""The gRPC layer end to end, over a real channel, with the models faked out."""

import io
import logging

import grpc
import pytest
import soundfile as sf
from grpc_health.v1 import health_pb2, health_pb2_grpc

from fakes import (
    NO_MODELS,
    BrokenAnalyzer,
    FakeAnalyzer,
    FakeSynthesizer,
    fake_service,
    wav,
)
from voice.v1 import voice_pb2, voice_pb2_grpc
from voice_service import tts
from voice_service.grpc_server import VoiceServicer, build_server, set_health
from voice_service.service import VoiceService


@pytest.fixture(scope="module")
def channel():
    server, health_servicer, port = build_server(
        VoiceServicer(fake_service()),
        "localhost:0",
    )
    set_health(health_servicer, health_pb2.HealthCheckResponse.SERVING)
    server.start()
    with grpc.insecure_channel(f"localhost:{port}") as channel:
        yield channel
    server.stop(grace=None)


@pytest.fixture
def stub(channel):
    return voice_pb2_grpc.VoiceServiceStub(channel)


def test_health(channel):
    response = health_pb2_grpc.HealthStub(channel).Check(
        health_pb2.HealthCheckRequest(),
    )
    assert response.status == health_pb2.HealthCheckResponse.SERVING


def test_list_voices(stub):
    response = stub.ListVoices(voice_pb2.ListVoicesRequest())
    assert response.default_voice in [v.name for v in response.voices]


def test_synthesize_returns_wav(stub):
    response = stub.Synthesize(voice_pb2.SynthesizeRequest(text="Hello"))
    samples, sample_rate = sf.read(io.BytesIO(response.audio))
    assert sample_rate == response.sample_rate == tts.SAMPLE_RATE
    assert len(samples) / sample_rate == pytest.approx(0.1)
    assert response.duration_seconds == pytest.approx(0.1)
    assert list(response.ipa) == ["ipa of Hello"]


@pytest.mark.parametrize(
    "request_",
    [
        voice_pb2.SynthesizeRequest(text="  "),
        voice_pb2.SynthesizeRequest(text="Hi", voice="nobody"),
        voice_pb2.SynthesizeRequest(text="Hi", speed=5),
    ],
)
def test_synthesize_rejects_bad_input(stub, request_):
    with pytest.raises(grpc.RpcError) as e:
        stub.Synthesize(request_)
    assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_analyze(stub):
    response = stub.Analyze(voice_pb2.AnalyzeRequest(audio=wav(2.0)))
    assert response.duration_seconds == pytest.approx(2.0)
    assert (response.verbatim, response.intended) == ("I [um] think", "I think")
    assert [(w.text, w.filler) for w in response.words] == [
        ("I", False),
        ("[um]", True),
        ("think", False),
    ]
    assert dict(response.fluency.fillers) == {"um": 1}
    assert [(p.seconds, p.before_word) for p in response.fluency.pauses] == [
        (pytest.approx(1.0), "think"),
    ]
    issue = response.pronunciation.issues[0]
    assert (issue.word, issue.heard, list(issue.differences)) == (
        "think",
        "tɪŋk",
        ["θ→t"],
    )


def test_analyze_without_pronunciation(stub):
    response = stub.Analyze(
        voice_pb2.AnalyzeRequest(audio=wav(1.0), skip_pronunciation=True),
    )
    assert not response.HasField("pronunciation")


@pytest.mark.parametrize(
    "request_",
    [
        voice_pb2.AnalyzeRequest(),
        voice_pb2.AnalyzeRequest(audio=b"not audio"),
        voice_pb2.AnalyzeRequest(audio=wav(1.0), language="xx"),
        voice_pb2.AnalyzeRequest(audio=wav(1.0), pause_min_seconds=-1),
    ],
)
def test_analyze_rejects_bad_input(stub, request_):
    with pytest.raises(grpc.RpcError) as e:
        stub.Analyze(request_)
    assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_calls_are_logged_with_status(stub, caplog):
    caplog.set_level(logging.INFO, logger="voice_service.grpc_server")
    stub.Synthesize(voice_pb2.SynthesizeRequest(text="Hello"))
    with pytest.raises(grpc.RpcError):
        stub.Synthesize(voice_pb2.SynthesizeRequest(text="  "))
    calls = [(r.grpc_method, r.grpc_code) for r in caplog.records]
    assert calls == [
        ("/voice.v1.VoiceService/Synthesize", "OK"),
        ("/voice.v1.VoiceService/Synthesize", "INVALID_ARGUMENT"),
    ]
    assert all(isinstance(r.duration_ms, int) for r in caplog.records)
    assert all(r.peer for r in caplog.records)
    assert (
        caplog.records[0]
        .getMessage()
        .startswith(
            "/voice.v1.VoiceService/Synthesize OK ",
        )
    )


def test_health_checks_are_not_logged_at_info(channel, caplog):
    caplog.set_level(logging.INFO, logger="voice_service.grpc_server")
    health_pb2_grpc.HealthStub(channel).Check(health_pb2.HealthCheckRequest())
    assert not caplog.records


def test_engine_failure_is_not_blamed_on_the_client(caplog):
    caplog.set_level(logging.INFO, logger="voice_service.grpc_server")
    server, _, port = build_server(
        VoiceServicer(
            VoiceService(FakeSynthesizer(NO_MODELS), BrokenAnalyzer(NO_MODELS)),
        ),
        "localhost:0",
    )
    server.start()
    try:
        with (
            grpc.insecure_channel(f"localhost:{port}") as channel,
            pytest.raises(grpc.RpcError) as e,
        ):
            voice_pb2_grpc.VoiceServiceStub(channel).Analyze(
                voice_pb2.AnalyzeRequest(audio=wav(1.0)),
            )
        assert e.value.code() == grpc.StatusCode.UNKNOWN
        assert any(
            r.getMessage().startswith("/voice.v1.VoiceService/Analyze UNKNOWN")
            for r in caplog.records
        )
    finally:
        server.stop(grace=None)


def test_missing_models_are_a_failed_precondition():
    server, _, port = build_server(
        VoiceServicer(
            VoiceService(tts.Synthesizer(NO_MODELS), FakeAnalyzer(NO_MODELS)),
        ),
        "localhost:0",
    )
    server.start()
    try:
        with (
            grpc.insecure_channel(f"localhost:{port}") as channel,
            pytest.raises(grpc.RpcError) as e,
        ):
            voice_pb2_grpc.VoiceServiceStub(channel).Synthesize(
                voice_pb2.SynthesizeRequest(text="Hello"),
            )
        assert e.value.code() == grpc.StatusCode.FAILED_PRECONDITION
        assert "download" in e.value.details()
    finally:
        server.stop(grace=None)
