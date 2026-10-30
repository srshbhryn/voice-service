"""Command-line client for VoiceService.

Handy for testing, and a reference for other clients:

    python -m voice_service.client voices
    python -m voice_service.client say "Walk me through it?" -o out.wav
    python -m voice_service.client analyze recording.wav > analysis.json
    python -m voice_service.client health

The server address comes from --address or VOICE_SERVER (default
localhost:50051).
"""

import argparse
import json
import os
import sys
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--address",
        default=os.environ.get("VOICE_SERVER", "localhost:50051"),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("voices", help="list voices")

    say = commands.add_parser(
        "say",
        help="synthesize text to a WAV file; prints its IPA",
    )
    say.add_argument("text")
    say.add_argument("-o", "--out", type=Path, required=True)
    say.add_argument("-v", "--voice", default="")
    say.add_argument("-s", "--speed", type=float, default=0.0)

    analyze = commands.add_parser(
        "analyze",
        help="analyze an audio file; prints JSON",
    )
    analyze.add_argument("audio", type=Path)
    analyze.add_argument("--language", default="")
    analyze.add_argument("--no-pronunciation", action="store_true")
    analyze.add_argument(
        "--pause",
        type=float,
        default=0.0,
        help="min pause length in seconds",
    )

    commands.add_parser("health", help="exit 0 if the server is serving")
    args = parser.parse_args()

    channel = grpc.insecure_channel(
        args.address,
        options=[
            ("grpc.max_receive_message_length", MAX_MESSAGE),
            ("grpc.max_send_message_length", MAX_MESSAGE),
        ],
    )
    stub = voice_pb2_grpc.VoiceServiceStub(channel)
    try:
        if args.command == "voices":
            print(to_json(stub.ListVoices(voice_pb2.ListVoicesRequest())))
        elif args.command == "say":
            response = stub.Synthesize(
                voice_pb2.SynthesizeRequest(
                    text=args.text,
                    voice=args.voice,
                    speed=args.speed,
                ),
            )
            args.out.write_bytes(response.audio)
            print("\n".join(response.ipa))
        elif args.command == "analyze":
            request = voice_pb2.AnalyzeRequest(
                audio=args.audio.read_bytes(),
                language=args.language,
                skip_pronunciation=args.no_pronunciation,
                pause_min_seconds=args.pause,
            )
            print(to_json(stub.Analyze(request, timeout=ANALYZE_TIMEOUT)))
        elif args.command == "health":
            status = (
                health_pb2_grpc.HealthStub(channel)
                .Check(health_pb2.HealthCheckRequest(), timeout=3)
                .status
            )
            print(health_pb2.HealthCheckResponse.ServingStatus.Name(status))
            sys.exit(
                0 if status == health_pb2.HealthCheckResponse.SERVING else 1,
            )
    except grpc.RpcError as e:
        sys.exit(f"{e.code().name}: {e.details()}")


if __name__ == "__main__":
    main()
