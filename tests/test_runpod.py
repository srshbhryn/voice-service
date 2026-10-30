"""The RunPod worker's job handling, with the models faked out."""

import base64
import io

import pytest
import soundfile as sf

from fakes import NO_MODELS, FakeAnalyzer, fake_service, wav
from voice_service import tts
from voice_service.runpod_handler import handle
from voice_service.service import VoiceService


@pytest.fixture
def run():
    service = fake_service()
    return lambda job_input: handle(service, job_input)


def test_synthesize(run):
    output = run({"operation": "synthesize", "text": "Hello", "speed": 1})
    audio = base64.b64decode(output.pop("audio_base64"))
    assert sf.read(io.BytesIO(audio))[1] == tts.SAMPLE_RATE
    assert output == {
        "sample_rate": tts.SAMPLE_RATE,
        "duration_seconds": pytest.approx(0.1),
        "ipa": ["ipa of Hello"],
    }


def test_analyze(run):
    output = run(
        {
            "operation": "analyze",
            "audio_base64": base64.b64encode(wav(2.0)).decode(),
            "skip_pronunciation": True,
        },
    )
    assert output["verbatim"] == "I [um] think"
    assert output["words"][1] == {
        "text": "[um]",
        "start_seconds": 0.3,
        "end_seconds": 0.5,
        "event": True,
        "filler": True,
        "false_start": False,
        "heard_phones": [],
    }
    assert output["fluency"]["fillers"] == {"um": 1}
    assert output["pronunciation"] is None


def test_voices(run):
    output = run({"operation": "voices"})
    assert output["default_voice"] in [v["name"] for v in output["voices"]]


@pytest.mark.parametrize(
    ("job_input", "error"),
    [
        ("text", "must be an object"),
        ({}, "unknown operation None"),
        ({"operation": "sing"}, "unknown operation 'sing'"),
        ({"operation": "voices", "text": "Hi"}, "takes no 'text'"),
        ({"operation": "synthesize", "text": 5}, "text must be a string"),
        ({"operation": "synthesize", "text": "Hi", "speed": True}, "number"),
        ({"operation": "synthesize", "text": " "}, "no text"),
        ({"operation": "analyze", "audio_base64": "%%"}, "valid base64"),
        ({"operation": "analyze"}, "no audio"),
    ],
)
def test_bad_input_is_an_error_output(run, job_input, error):
    assert error in run(job_input)["error"]


def test_missing_models_are_an_error_output():
    service = VoiceService(tts.Synthesizer(NO_MODELS), FakeAnalyzer(NO_MODELS))
    output = handle(service, {"operation": "synthesize", "text": "Hello"})
    assert "isn't installed" in output["error"]
