"""The command line, with the models and downloads faked out."""

import json

import pytest

from fakes import fake_service, wav
from voice_service import cli, download, tts


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr(cli, "service", lambda args: fake_service())


def test_say(service, tmp_path, capsys):
    out = tmp_path / "hello.wav"
    cli.main(["say", "Hello", "-o", str(out)])
    assert out.read_bytes().startswith(b"RIFF")
    assert capsys.readouterr().out == "ipa of Hello\n"


def test_analyze(service, tmp_path, capsys):
    recording = tmp_path / "speech.wav"
    recording.write_bytes(wav(2.0))
    cli.main(["analyze", str(recording), "--no-pronunciation"])
    report = json.loads(capsys.readouterr().out)
    assert report["intended"] == "I think"
    assert report["pronunciation"] is None


def test_bad_input_exits_with_the_message(service, tmp_path):
    with pytest.raises(SystemExit, match="error: no text"):
        cli.main(["say", " ", "-o", str(tmp_path / "x.wav")])
    with pytest.raises(SystemExit, match="error: can't read"):
        cli.main(["analyze", str(tmp_path / "missing.wav")])


def test_voices(capsys):
    cli.main(["voices"])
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
    cli.main(["download", "--asr-model", "small", "turbo", "--force"])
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
    cli.main(["runpod", "--test_input", "{}"])
    assert len(started) == 1
    with pytest.raises(SystemExit):
        cli.main(["voices", "--test_input", "{}"])
    assert "unrecognized arguments" in capsys.readouterr().err
