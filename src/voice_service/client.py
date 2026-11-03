"""Command-line client for VoiceService.

Handy for testing, and a reference for other clients:

\b
    python -m voice_service.client voices
    python -m voice_service.client say "Walk me through it?" -o out.wav
    python -m voice_service.client analyze recording.wav > analysis.json
    python -m voice_service.client health

The server address comes from --address or VOICE_SERVER (default
localhost:50051).
"""

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import click
import grpc
from google.protobuf import json_format
from google.protobuf.message import Message
from grpc_health.v1 import health_pb2, health_pb2_grpc

from voice.v1 import voice_pb2, voice_pb2_grpc

MAX_MESSAGE = 64 * 1024 * 1024
# CPU transcription of a few minutes of audio can take a while.
ANALYZE_TIMEOUT = 600


def to_json(message: Message) -> str:
    return json.dumps(
        json_format.MessageToDict(message, preserving_proto_field_name=True),
        ensure_ascii=False,
        indent=2,
    )


def main(argv: Sequence[str] | None = None) -> None:
    try:
        root.main(argv)
    except grpc.RpcError as e:
        sys.exit(f"{e.code().name}: {e.details()}")


@click.group(
    help=__doc__,
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.option(
    "--address",
    envvar="VOICE_SERVER",
    show_envvar=True,
    default="localhost:50051",
    show_default=True,
)
@click.pass_context
def root(ctx: click.Context, address: str) -> None:
    ctx.obj = grpc.insecure_channel(
        address,
        options=[
            ("grpc.max_receive_message_length", MAX_MESSAGE),
            ("grpc.max_send_message_length", MAX_MESSAGE),
        ],
    )


@root.command(help="list voices")
@click.pass_obj
def voices(channel: grpc.Channel) -> None:
    stub = voice_pb2_grpc.VoiceServiceStub(channel)
    print(to_json(stub.ListVoices(voice_pb2.ListVoicesRequest())))


@root.command(help="synthesize text to a WAV file; prints its IPA")
@click.argument("text")
@click.option(
    "-o",
    "--out",
    type=click.Path(path_type=Path),
    required=True,
)
@click.option("-v", "--voice", default="")
@click.option("-s", "--speed", default=0.0)
@click.pass_obj
def say(
    channel: grpc.Channel,
    text: str,
    out: Path,
    voice: str,
    speed: float,
) -> None:
    response = voice_pb2_grpc.VoiceServiceStub(channel).Synthesize(
        voice_pb2.SynthesizeRequest(text=text, voice=voice, speed=speed),
    )
    out.write_bytes(response.audio)
    print("\n".join(response.ipa))


@root.command(help="analyze an audio file; prints JSON")
@click.argument(
    "audio",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option("--language", default="")
@click.option("--no-pronunciation", is_flag=True)
@click.option("--pause", default=0.0, help="min pause length in seconds")
@click.pass_obj
def analyze(
    channel: grpc.Channel,
    audio: Path,
    language: str,
    no_pronunciation: bool,
    pause: float,
) -> None:
    request = voice_pb2.AnalyzeRequest(
        audio=audio.read_bytes(),
        language=language,
        skip_pronunciation=no_pronunciation,
        pause_min_seconds=pause,
    )
    stub = voice_pb2_grpc.VoiceServiceStub(channel)
    print(to_json(stub.Analyze(request, timeout=ANALYZE_TIMEOUT)))


@root.command(help="exit 0 if the server is serving")
@click.pass_obj
def health(channel: grpc.Channel) -> None:
    status = (
        health_pb2_grpc.HealthStub(channel)
        .Check(health_pb2.HealthCheckRequest(), timeout=3)
        .status
    )
    print(health_pb2.HealthCheckResponse.ServingStatus.Name(status))
    sys.exit(0 if status == health_pb2.HealthCheckResponse.SERVING else 1)


if __name__ == "__main__":
    main()
