"""RunPod serverless frontend: python -m voice_service runpod

A job's input names an operation and its arguments, named as in the gRPC API
(proto/voice/v1/voice.proto), with audio files as base64:

    {"operation": "synthesize", "text": "Hello", "voice": "bf_emma",
     "speed": 0.9}
    {"operation": "analyze", "audio_base64": "UklGR...", "language": "en",
     "skip_pronunciation": false, "pause_min_seconds": 0.5}
    {"operation": "voices"}

Only `operation` (and `text` or `audio_base64`) is required; the others
default as in the API. The output is the matching response, also named as in
the API, with `audio_base64` for the audio and `pronunciation` null when
skipped. Bad input, or a model that isn't installed, gives
{"error": "..."}, which RunPod reports as a failed job.
"""

import base64
import binascii
import dataclasses
from typing import Any

from .errors import InvalidInput, ModelMissing
from .service import VoiceService

# Each operation's arguments and their JSON types.
OPERATIONS: dict[str, dict[str, type]] = {
    "synthesize": {"text": str, "voice": str, "speed": float},
    "analyze": {
        "audio_base64": str,
        "language": str,
        "skip_pronunciation": bool,
        "pause_min_seconds": float,
    },
    "voices": {},
}
TYPE_NAMES = {str: "a string", float: "a number", bool: "true or false"}


def handle(service: VoiceService, job_input: Any) -> dict[str, Any]:
    """A job's output, for its input."""
    try:
        operation, args = arguments(job_input)
        if operation == "synthesize":
            speech = dataclasses.asdict(service.synthesize(**args))
            audio = speech.pop("audio")
            return {"audio_base64": base64.b64encode(audio).decode(), **speech}
        if operation == "analyze":
            audio = decode_base64(args.pop("audio_base64", ""))
            return dataclasses.asdict(service.analyze(audio, **args))
        return dataclasses.asdict(service.voices())
    except (InvalidInput, ModelMissing) as e:
        return {"error": str(e)}


def arguments(job_input: Any) -> tuple[str, dict[str, Any]]:
    """The operation and its arguments, checked against OPERATIONS."""
    if not isinstance(job_input, dict):
        raise InvalidInput("input must be an object")
    args = dict(job_input)
    operation = args.pop("operation", None)
    if operation not in OPERATIONS:
        raise InvalidInput(
            f"unknown operation {operation!r}; "
            f"use one of: {', '.join(OPERATIONS)}",
        )
    types = OPERATIONS[operation]
    for name, value in args.items():
        if name not in types:
            raise InvalidInput(
                f"{operation} takes no {name!r}; "
                f"it takes: {', '.join(types) or 'nothing'}",
            )
        kind = types[name]
        # Exact types: JSON gives exactly these, and a bool is also an int.
        if kind is float and type(value) is int:
            value = args[name] = float(value)
        if type(value) is not kind:
            raise InvalidInput(f"{name} must be {TYPE_NAMES[kind]}")
    return operation, args


def decode_base64(data: str) -> bytes:
    try:
        return base64.b64decode(data, validate=True)
    except binascii.Error:
        raise InvalidInput("audio_base64 isn't valid base64") from None


def start(service: VoiceService) -> None:
    """Take jobs from RunPod until it stops the worker."""
    import runpod

    service.check_models()
    service.load()
    runpod.serverless.start(
        {"handler": lambda job: handle(service, job["input"])},
    )
