"""The reference command-line client against a real server, models faked."""

import json

import pytest
from grpc_health.v1 import health_pb2

from fakes import fake_service, wav
from voice_service import client, tts
from voice_service.grpc_server import VoiceServicer, build_server, set_health


@pytest.fixture(scope="module")
def server():
    server, health_servicer, port = build_server(
        VoiceServicer(fake_service()),
        "localhost:0",
    )
    server.start()
    yield health_servicer, f"localhost:{port}"
    server.stop(grace=None)


def run(address, *args):
    """A command's exit code; Click always exits."""
    with pytest.raises(SystemExit) as e:
        client.main(["--address", address, *args])
    return e.value.code


def test_voices(server, capsys):
    _, address = server
    assert run(address, "voices") == 0
    assert json.loads(capsys.readouterr().out)["default_voice"] == (
        tts.DEFAULT_VOICE
    )


def test_say(server, tmp_path, capsys):
    _, address = server
    out = tmp_path / "hello.wav"
    assert run(address, "say", "Hello", "-o", str(out)) == 0
    assert out.read_bytes().startswith(b"RIFF")
    assert capsys.readouterr().out == "ipa of Hello\n"


def test_analyze(server, tmp_path, capsys):
    _, address = server
    recording = tmp_path / "speech.wav"
    recording.write_bytes(wav(2.0))
    assert run(address, "analyze", str(recording), "--no-pronunciation") == 0
    assert json.loads(capsys.readouterr().out)["intended"] == "I think"


def test_missing_recording_is_a_usage_error(server, tmp_path, capsys):
    _, address = server
    assert run(address, "analyze", str(tmp_path / "missing.wav")) == 2
    assert "does not exist" in capsys.readouterr().err


def test_rejected_request_exits_with_its_status(server):
    _, address = server
    with pytest.raises(SystemExit, match="INVALID_ARGUMENT"):
        client.main(["--address", address, "say", " ", "-o", "unused.wav"])


def test_health_exit_code(server, capsys):
    health_servicer, address = server
    set_health(health_servicer, health_pb2.HealthCheckResponse.SERVING)
    assert run(address, "health") == 0
    assert capsys.readouterr().out == "SERVING\n"
    set_health(health_servicer, health_pb2.HealthCheckResponse.NOT_SERVING)
    assert run(address, "health") == 1
    assert capsys.readouterr().out == "NOT_SERVING\n"
