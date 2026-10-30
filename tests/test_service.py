"""The service layer, with the models faked out."""

import io

import pytest
import soundfile as sf

from fakes import NO_MODELS, FakeAnalyzer, fake_service, wav
from voice_service import tts
from voice_service.errors import InvalidInput, ModelMissing
from voice_service.service import VoiceService


def test_synthesize_applies_defaults_and_encodes_wav():
    speech = fake_service().synthesize("Hello")
    samples, sample_rate = sf.read(io.BytesIO(speech.audio))
    assert sample_rate == speech.sample_rate == tts.SAMPLE_RATE
    assert len(samples) / sample_rate == pytest.approx(speech.duration_seconds)
    assert speech.ipa == ["ipa of Hello"]


def test_analyze_reports_fluency_and_pronunciation():
    report = fake_service().analyze(wav(2.0))
    assert report.duration_seconds == pytest.approx(2.0)
    assert [(w.text, w.filler, w.event) for w in report.words] == [
        ("I", False, False),
        ("[um]", True, True),
        ("think", False, False),
    ]
    assert report.fluency.fillers == {"um": 1}
    assert [p.before_word for p in report.fluency.pauses] == ["think"]
    assert report.pronunciation is not None
    issue = report.pronunciation.issues[0]
    assert (issue.word, issue.heard, issue.differences) == (
        "think",
        "tɪŋk",
        ["θ→t"],
    )


def test_analyze_options():
    service = fake_service()
    report = service.analyze(wav(2.0), skip_pronunciation=True)
    assert report.pronunciation is None
    # The only gap, 1 s, is shorter than this.
    assert service.analyze(wav(2.0), pause_min_seconds=1.5).fluency.pauses == []
    with pytest.raises(InvalidInput, match="negative"):
        service.analyze(wav(1.0), pause_min_seconds=-1)
    with pytest.raises(InvalidInput, match="decode"):
        service.analyze(b"not audio")


def test_missing_models_and_check(caplog):
    service = VoiceService(tts.Synthesizer(NO_MODELS), FakeAnalyzer(NO_MODELS))
    with pytest.raises(ModelMissing, match="Kokoro"):
        service.synthesize("Hello")
    assert not service.check_models()
    assert "kokoro-82m isn't installed" in caplog.text
    service.load()  # logs what it can't load rather than failing
    assert "can't load" in caplog.text


def test_voices():
    voices = fake_service().voices()
    assert voices.default_voice in [v.name for v in voices.voices]
