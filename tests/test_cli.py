"""The command line, with the models and downloads faked out."""

import json

import pytest

from fakes import fake_service, wav
from voice_service import cli, download, tts


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr(cli, "service", lambda *args, **kw: fake_service())


def run(*args):
    """Run a command that should succeed; Click always exits."""
    with pytest.raises(SystemExit) as e:
        cli.main(args)
    assert e.value.code == 0


def test_say(service, tmp_path, capsys):
    out = tmp_path / "hello.wav"
    run("say", "Hello", "-o", str(out))
    assert out.read_bytes().startswith(b"RIFF")
    assert capsys.readouterr().out == "ipa of Hello\n"


def test_analyze(service, tmp_path, capsys):
    recording = tmp_path / "speech.wav"
    recording.write_bytes(wav(2.0))
    run("analyze", str(recording), "--no-pronunciation")
    report = json.loads(capsys.readouterr().out)
    assert report["intended"] == "I think"
    assert report["pronunciation"] is None


def test_bad_input_exits_with_the_message(service, tmp_path):
    with pytest.raises(SystemExit, match="error: no text"):
        cli.main(["say", " ", "-o", str(tmp_path / "x.wav")])
    with pytest.raises(SystemExit, match="error: can't read"):
        cli.main(["analyze", str(tmp_path / "missing.wav")])


def test_voices(capsys):
    run("voices")
    assert json.loads(capsys.readouterr().out)["default_voice"] == (
        tts.DEFAULT_VOICE
    )


def test_download(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        download,
        "download",
        lambda store, specs, force: calls.append(
            (store.root, [s.name for s in specs], force),
        ),
    )
    monkeypatch.setenv("VOICE_MODELS_DIR", str(tmp_path))
    run(
        "download",
        "--asr-model",
        "small",
        "--asr-model",
        "turbo",
        "--force",
    )
    assert calls == [
        (
            tmp_path,
            [
                "kokoro-82m",
                "crisperwhisper-small",
                "crisperwhisper-turbo",
                "wav2vec2-phonemes",
            ],
            True,
        ),
    ]


def test_only_runpod_takes_unknown_options(service, monkeypatch, capsys):
    started = []
    monkeypatch.setattr(
        "voice_service.runpod_handler.start",
        lambda service: started.append(service),
    )
    run("runpod", "--test_input", "{}")
    assert len(started) == 1
    with pytest.raises(SystemExit):
        cli.main(["voices", "--test_input", "{}"])
    assert "No such option" in capsys.readouterr().err


def test_download_sizes_from_the_environment(monkeypatch):
    calls = []
    monkeypatch.setattr(
        download,
        "download",
        lambda store, specs, force: calls.extend(s.name for s in specs),
    )
    monkeypatch.setenv("VOICE_ASR_MODEL", "small turbo")
    run("download")
    assert "crisperwhisper-small" in calls
    assert "crisperwhisper-turbo" in calls


def test_bad_settings_are_usage_errors(service, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VOICE_DEVICE", "bogus")
    with pytest.raises(SystemExit) as e:
        cli.main(["say", "Hello", "-o", str(tmp_path / "x.wav")])
    assert e.value.code == 2
    assert "VOICE_DEVICE" in capsys.readouterr().err

    monkeypatch.delenv("VOICE_DEVICE")
    monkeypatch.setenv("VOICE_WORKERS", "many")
    with pytest.raises(SystemExit) as e:
        cli.main(["serve"])
    assert e.value.code == 2
    assert "VOICE_WORKERS" in capsys.readouterr().err


def test_settings_a_command_ignores_cant_break_it(monkeypatch, capsys):
    monkeypatch.setenv("VOICE_WORKERS", "many")
    monkeypatch.setenv("VOICE_DEVICE", "bogus")
    run("voices")
    assert "default_voice" in capsys.readouterr().out


def test_serve_settings_from_the_environment(service, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "voice_service.grpc_server.serve",
        lambda *args: calls.append(args[1:]),
    )
    monkeypatch.setenv("VOICE_ADDRESS", "localhost:1234")
    monkeypatch.setenv("VOICE_WORKERS", "2")
    monkeypatch.setenv("VOICE_MAX_MESSAGE_MB", "8")
    monkeypatch.setenv("VOICE_LOG_LEVEL", "warning")
    run("serve")
    assert calls == [("localhost:1234", 2, 8)]


def test_serve_instances_from_the_environment(monkeypatch, capsys):
    created = []
    monkeypatch.setattr(
        cli,
        "service",
        lambda *args, **instances: created.append(instances),
    )
    monkeypatch.setattr("voice_service.grpc_server.serve", lambda *args: None)
    run("serve")
    assert created == [
        {"tts_instances": 1, "asr_instances": 1, "phoneme_instances": 1},
    ]

    monkeypatch.setenv("VOICE_TTS_INSTANCES", "3")
    monkeypatch.setenv("VOICE_ASR_INSTANCES", "2")
    run("serve", "--phoneme-instances", "4")
    assert created[-1] == {
        "tts_instances": 3,
        "asr_instances": 2,
        "phoneme_instances": 4,
    }

    monkeypatch.setenv("VOICE_ASR_INSTANCES", "0")
    with pytest.raises(SystemExit) as e:
        cli.main(["serve"])
    assert e.value.code == 2
    assert "VOICE_ASR_INSTANCES" in capsys.readouterr().err
