"""Command line: python -m voice_service <command> [options]

    serve      run the gRPC server
    download   install the models into the models directory

Every option can also be set with an environment variable (shown in
`<command> --help`).
"""

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from . import analysis, models, tts
from .errors import SetupError


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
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
    except SetupError as e:
        sys.exit(f"error: {e}")


def serve(args: argparse.Namespace) -> None:
    offline()
    # Imported here so --help works before `make proto`.
    from .server import serve

    store = models.ModelStore(args.models_dir)
    device = models.resolve_device(args.device)
    serve(
        tts.Synthesizer(store, device),
        analysis.Analyzer(store, args.asr_model, device),
        args.address,
        args.workers,
        args.max_message_mb,
        args.preload,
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
    return root
