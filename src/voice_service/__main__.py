"""Run the server: python -m voice_service [options]

Every option can also be set with an environment variable (shown in --help).
"""

import argparse
import logging
import os

from . import analysis


def main() -> None:
    env = os.environ.get
    parser = argparse.ArgumentParser(
        prog="voice_service",
        description="Speech services over gRPC.",
    )
    parser.add_argument(
        "--address",
        default=env("VOICE_ADDRESS", "[::]:50051"),
        help="host:port to listen on (VOICE_ADDRESS, default [::]:50051)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(env("VOICE_WORKERS", "4")),
        help="request threads (VOICE_WORKERS, default 4)",
    )
    parser.add_argument(
        "--asr-model",
        choices=analysis.MODEL_SIZES,
        default=env("VOICE_ASR_MODEL", "medium"),
        help="CrisperWhisper size (VOICE_ASR_MODEL, default medium)",
    )
    parser.add_argument(
        "--max-message-mb",
        type=int,
        default=int(env("VOICE_MAX_MESSAGE_MB", "64")),
        help="largest request/response (VOICE_MAX_MESSAGE_MB, default 64)",
    )
    parser.add_argument(
        "--preload",
        action=argparse.BooleanOptionalAction,
        default=env("VOICE_PRELOAD", "0") == "1",
        help="load all models before reporting healthy (VOICE_PRELOAD=1)",
    )
    parser.add_argument(
        "--log-level",
        default=env("VOICE_LOG_LEVEL", "INFO"),
        help="(VOICE_LOG_LEVEL, default INFO)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Hugging Face's HTTP clients log every request at INFO.
    for name in ("httpx", "httpx2", "huggingface_hub"):
        logging.getLogger(name).setLevel(
            max(logging.WARNING, logging.getLogger().level),
        )
    # Imported here so --help works before `make proto`.
    from .server import serve

    serve(
        args.address,
        args.workers,
        args.asr_model,
        args.max_message_mb,
        args.preload,
    )


if __name__ == "__main__":
    main()
