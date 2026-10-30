"""Command line: python -m voice_service <command> [options]

Serve over gRPC or as a RunPod worker, install the models, or run each
operation here, without a server. Every option can also be set with an
environment variable (shown in `<command> --help`).
"""

import argparse
import dataclasses
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import analysis, models, tts
from .errors import InvalidInput, SetupError
from .service import VoiceService


def main(argv: Sequence[str] | None = None) -> None:
    root = parser()
    args, unknown = root.parse_known_args(argv)
    # The RunPod library reads its own options (--test_input, --rp_serve_api,
    # …) from the command line.
    if unknown and args.run is not runpod:
        root.error(f"unrecognized arguments: {' '.join(unknown)}")
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Hugging Face's HTTP clients log every request at INFO.
    for name in ("httpx", "httpx2", "huggingface_hub"):
        logging.getLogger(name).setLevel(
            max(logging.WARNING, logging.getLogger().level),
        )
    try:
        args.run(args)
    except (InvalidInput, SetupError) as e:
        sys.exit(f"error: {e}")


def service(args: argparse.Namespace) -> VoiceService:
    """The service, for commands that run models."""
    offline()
    return VoiceService.create(args.models_dir, args.device, args.asr_model)


def serve(args: argparse.Namespace) -> None:
    # Imported here so other commands work before `make proto`.
    from .grpc_server import serve

    serve(
        service(args),
        args.address,
        args.workers,
        args.max_message_mb,
        args.preload,
    )


def runpod(args: argparse.Namespace) -> None:
    from .runpod_handler import start

    start(service(args))


def voices(args: argparse.Namespace) -> None:
    # Listing voices needs no models, so no device either.
    print_json(VoiceService.create(args.models_dir, "cpu").voices())


def say(args: argparse.Namespace) -> None:
    speech = service(args).synthesize(args.text, args.voice, args.speed)
    args.out.write_bytes(speech.audio)
    print("\n".join(speech.ipa))


def analyze(args: argparse.Namespace) -> None:
    try:
        audio = args.audio.read_bytes()
    except OSError as e:
        raise InvalidInput(f"can't read {args.audio}: {e.strerror}") from None
    report = service(args).analyze(
        audio,
        args.language,
        args.no_pronunciation,
        args.pause,
    )
    print_json(report)


def print_json(result: Any) -> None:
    """A service result as JSON, as the RunPod worker returns it."""
    print(
        json.dumps(dataclasses.asdict(result), ensure_ascii=False, indent=2),
    )


def download(args: argparse.Namespace) -> None:
    from .download import download

    specs = [
        tts.MODEL,
        *(analysis.whisper_model_spec(size) for size in args.asr_model),
        analysis.PHONEME_MODEL,
    ]
    download(models.ModelStore(args.models_dir), specs, args.force)


def offline() -> None:
    """Make sure nothing but `download` fetches models.

    The engines load from the models directory only; this stops the libraries
    under them from quietly downloading anything they find missing.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"


def parser() -> argparse.ArgumentParser:
    env = os.environ.get
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--models-dir",
        type=Path,
        default=models.default_dir(),
        help="where the models are installed "
        f"(VOICE_MODELS_DIR, default {models.DEFAULT_DIR})",
    )
    common.add_argument(
        "--log-level",
        default=env("VOICE_LOG_LEVEL", "INFO"),
        help="(VOICE_LOG_LEVEL, default INFO)",
    )
    # For commands that run the models.
    engines = argparse.ArgumentParser(add_help=False)
    engines.add_argument(
        "--device",
        choices=models.DEVICES,
        default=env("VOICE_DEVICE", "auto"),
        help="where models run; auto = the GPU if there is one, else the CPU "
        "(VOICE_DEVICE, default auto)",
    )
    engines.add_argument(
        "--asr-model",
        choices=analysis.MODEL_SIZES,
        default=env("VOICE_ASR_MODEL", "medium"),
        help="CrisperWhisper size (VOICE_ASR_MODEL, default medium)",
    )

    root = argparse.ArgumentParser(
        prog="voice_service",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = root.add_subparsers(
        title="commands",
        metavar="<command>",
        required=True,
    )

    cmd = commands.add_parser(
        "serve",
        parents=[common, engines],
        help="run the gRPC server",
        description="Serve VoiceService over gRPC. Models load from the "
        "models directory only; requests that need a model that isn't "
        "installed fail with FAILED_PRECONDITION.",
    )
    cmd.set_defaults(run=serve)
    cmd.add_argument(
        "--address",
        default=env("VOICE_ADDRESS", "[::]:50051"),
        help="host:port to listen on (VOICE_ADDRESS, default [::]:50051)",
    )
    cmd.add_argument(
        "--workers",
        type=int,
        default=int(env("VOICE_WORKERS", "4")),
        help="request threads (VOICE_WORKERS, default 4)",
    )
    cmd.add_argument(
        "--max-message-mb",
        type=int,
        default=int(env("VOICE_MAX_MESSAGE_MB", "64")),
        help="largest request/response (VOICE_MAX_MESSAGE_MB, default 64)",
    )
    cmd.add_argument(
        "--preload",
        action=argparse.BooleanOptionalAction,
        default=env("VOICE_PRELOAD", "0") == "1",
        help="load all models before reporting healthy (VOICE_PRELOAD=1)",
    )

    cmd = commands.add_parser(
        "runpod",
        parents=[common, engines],
        help="run as a RunPod serverless worker",
        description="Take jobs from RunPod; see runpod_handler.py for their "
        "input and output. Loads the installed models first. The RunPod "
        "library's own options (--test_input, --rp_serve_api, …) are "
        "passed on to it.",
    )
    cmd.set_defaults(run=runpod)

    cmd = commands.add_parser(
        "download",
        parents=[common],
        help="install the models into the models directory",
        description="Download the models from Hugging Face into the models "
        "directory. Models already installed are skipped, unless --force.",
    )
    cmd.set_defaults(run=download)
    cmd.add_argument(
        "--asr-model",
        nargs="+",
        choices=analysis.MODEL_SIZES,
        default=[env("VOICE_ASR_MODEL", "medium")],
        help="CrisperWhisper sizes to install "
        "(default: VOICE_ASR_MODEL, or medium)",
    )
    cmd.add_argument(
        "--force",
        action="store_true",
        help="download and install again even if already installed",
    )

    cmd = commands.add_parser(
        "voices",
        parents=[common],
        help="list the voices `say` accepts, as JSON",
    )
    cmd.set_defaults(run=voices)

    cmd = commands.add_parser(
        "say",
        parents=[common, engines],
        help="synthesize text to a WAV file; prints its IPA",
        description="Synthesize text in this process, without a server.",
    )
    cmd.set_defaults(run=say)
    cmd.add_argument("text")
    cmd.add_argument("-o", "--out", type=Path, required=True)
    cmd.add_argument("-v", "--voice", default="", help="default af_heart")
    cmd.add_argument("-s", "--speed", type=float, default=0.0)

    cmd = commands.add_parser(
        "analyze",
        parents=[common, engines],
        help="analyze an audio file; prints JSON",
        description="Analyze a recording in this process, without a server.",
    )
    cmd.set_defaults(run=analyze)
    cmd.add_argument("audio", type=Path)
    cmd.add_argument("--language", default="", help="default en")
    cmd.add_argument("--no-pronunciation", action="store_true")
    cmd.add_argument(
        "--pause",
        type=float,
        default=0.0,
        help="min pause length in seconds (default 0.5)",
    )
    return root
