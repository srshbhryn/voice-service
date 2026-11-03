"""Command line: python -m voice_service <command> [options]

Serve over gRPC or as a RunPod worker, install the models, or run each
operation here, without a server. Every option can also be set with an
environment variable (shown in `<command> --help`).
"""

import dataclasses
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import click

from . import analysis, models, tts
from .analysis import phonemes, whisper
from .errors import InvalidInput, SetupError
from .service import VoiceService
from .utils import logs

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

# Commands whose output on stdout is their result: they log to stderr, so
# that the output stays parseable (`analyze speech.wav | jq`). The rest log
# to stdout.
PRINTS_RESULTS = frozenset({"voices", "say", "analyze"})

Decorator = Callable[[Any], Any]


def main(argv: Sequence[str] | None = None) -> None:
    try:
        root.main(argv)
    except (InvalidInput, SetupError) as e:
        sys.exit(f"error: {e}")


@click.group(
    help=__doc__,
    context_settings={"help_option_names": ["-h", "--help"]},
)
def root() -> None:
    pass


def setting(flags: str, envvar: str, **attrs: Any) -> Decorator:
    """An option that an environment variable can set too."""
    return click.option(
        flags,
        envvar=envvar,
        show_envvar=True,
        show_default=True,
        **attrs,
    )


def options(*decorators: Decorator) -> Decorator:
    """Several options as one decorator, for commands to share."""

    def apply(command: Any) -> Any:
        for decorator in reversed(decorators):
            command = decorator(command)
        return command

    return apply


def set_up_logging(
    ctx: click.Context,
    _param: click.Parameter,
    level: str,
) -> None:
    logs.set_up(level, stdout=ctx.command.name not in PRINTS_RESULTS)


common = options(
    setting(
        "--models-dir",
        "VOICE_MODELS_DIR",
        type=click.Path(path_type=Path),
        default=models.DEFAULT_DIR,
        help="where the models are installed",
    ),
    setting(
        "--log-level",
        "VOICE_LOG_LEVEL",
        type=click.Choice(LOG_LEVELS, case_sensitive=False),
        default="INFO",
        callback=set_up_logging,
        help="logs are JSON lines, on stdout (on stderr for commands that "
        "print a result)",
        expose_value=False,
    ),
)

# For commands that run the models.
engines = options(
    setting(
        "--device",
        "VOICE_DEVICE",
        type=click.Choice(models.DEVICES),
        default="auto",
        help="where models run; auto = the GPU if there is one, else the CPU",
    ),
    setting(
        "--asr-model",
        "VOICE_ASR_MODEL",
        type=click.Choice(analysis.MODEL_SIZES),
        default="medium",
        help="CrisperWhisper size",
    ),
)


def service(
    models_dir: Path,
    device: str,
    asr_model: str,
    **instances: int,
) -> VoiceService:
    """The service, for commands that run models.

    `instances`: VoiceService.create's `*_instances`.
    """
    offline()
    return VoiceService.create(models_dir, device, asr_model, **instances)


def instances(flags: str, envvar: str, model: str) -> Decorator:
    """How many copies of a model `serve` keeps."""
    return setting(
        flags,
        envvar,
        type=click.IntRange(min=1),
        default=1,
        help=f"copies of the {model} to keep loaded, each serving one "
        "request at a time; each takes the model's memory again",
    )


@root.command(
    short_help="run the gRPC server",
    help="Serve VoiceService over gRPC. Loads the models from the models "
    "directory, and only then reports healthy; requests that need a model "
    "that isn't installed fail with FAILED_PRECONDITION. Requests that need "
    "a model whose copies are all busy wait for one; keep --workers above "
    "the copies in all, so that waiting requests leave threads for the rest.",
)
@common
@engines
@setting(
    "--address",
    "VOICE_ADDRESS",
    default="[::]:50051",
    help="host:port to listen on",
)
@setting("--workers", "VOICE_WORKERS", default=4, help="request threads")
@setting(
    "--max-message-mb",
    "VOICE_MAX_MESSAGE_MB",
    default=64,
    help="largest request/response",
)
@instances("--tts-instances", "VOICE_TTS_INSTANCES", "text-to-speech model")
@instances("--asr-instances", "VOICE_ASR_INSTANCES", "speech-to-text model")
@instances(
    "--phoneme-instances",
    "VOICE_PHONEME_INSTANCES",
    "phoneme recognizer",
)
def serve(
    models_dir: Path,
    device: str,
    asr_model: str,
    address: str,
    workers: int,
    max_message_mb: int,
    tts_instances: int,
    asr_instances: int,
    phoneme_instances: int,
) -> None:
    # Imported here so other commands work before `make proto`.
    from .grpc_server import serve

    serve(
        service(
            models_dir,
            device,
            asr_model,
            tts_instances=tts_instances,
            asr_instances=asr_instances,
            phoneme_instances=phoneme_instances,
        ),
        address,
        workers,
        max_message_mb,
    )


# The RunPod library reads its own options (--test_input, --rp_serve_api, …)
# from the command line.
@root.command(
    short_help="run as a RunPod serverless worker",
    help="Take jobs from RunPod; see runpod_handler.py for their input and "
    "output. Loads the installed models first. The RunPod library's own "
    "options (--test_input, --rp_serve_api, …) are passed on to it.",
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
)
@common
@engines
def runpod(models_dir: Path, device: str, asr_model: str) -> None:
    from .runpod_handler import start

    start(service(models_dir, device, asr_model))


@root.command(help="list the voices `say` accepts, as JSON")
@common
def voices(models_dir: Path) -> None:
    # Listing voices needs no models, so no device either.
    print_json(VoiceService.create(models_dir, "cpu").voices())


@root.command(
    short_help="synthesize text to a WAV file; prints its IPA",
    help="Synthesize text in this process, without a server.",
)
@common
@engines
@click.argument("text")
@click.option(
    "-o",
    "--out",
    type=click.Path(path_type=Path),
    required=True,
)
@click.option("-v", "--voice", default="", help="default af_heart")
@click.option("-s", "--speed", default=0.0)
def say(
    models_dir: Path,
    device: str,
    asr_model: str,
    text: str,
    out: Path,
    voice: str,
    speed: float,
) -> None:
    speech = service(models_dir, device, asr_model).synthesize(
        text,
        voice,
        speed,
    )
    out.write_bytes(speech.audio)
    print("\n".join(speech.ipa))


@root.command(
    short_help="analyze an audio file; prints JSON",
    help="Analyze a recording in this process, without a server.",
)
@common
@engines
@click.argument("audio", type=click.Path(path_type=Path))
@click.option("--language", default="", help="default en")
@click.option("--no-pronunciation", is_flag=True)
@click.option(
    "--pause",
    default=0.0,
    help="min pause length in seconds (default 0.5)",
)
def analyze(
    models_dir: Path,
    device: str,
    asr_model: str,
    audio: Path,
    language: str,
    no_pronunciation: bool,
    pause: float,
) -> None:
    try:
        recording = audio.read_bytes()
    except OSError as e:
        raise InvalidInput(f"can't read {audio}: {e.strerror}") from None
    report = service(models_dir, device, asr_model).analyze(
        recording,
        language,
        no_pronunciation,
        pause,
    )
    print_json(report)


def print_json(result: Any) -> None:
    """A service result as JSON, as the RunPod worker returns it."""
    print(
        json.dumps(dataclasses.asdict(result), ensure_ascii=False, indent=2),
    )


@root.command(
    short_help="install the models into the models directory",
    help="Download the models from Hugging Face into the models directory. "
    "Models already installed are skipped, unless --force.",
)
@common
@setting(
    "--asr-model",
    "VOICE_ASR_MODEL",
    type=click.Choice(analysis.MODEL_SIZES),
    multiple=True,
    default=("medium",),
    help="CrisperWhisper sizes to install; repeat the flag for several",
)
@click.option(
    "--force",
    is_flag=True,
    help="download and install again even if already installed",
)
def download(
    models_dir: Path,
    asr_model: tuple[str, ...],
    force: bool,
) -> None:
    from .download import download

    specs = [
        tts.MODEL,
        *(whisper.model_spec(size) for size in asr_model),
        phonemes.MODEL,
    ]
    download(models.ModelStore(models_dir), specs, force)


def offline() -> None:
    """Make sure nothing but `download` fetches models.

    The engines load from the models directory only; this stops the libraries
    under them from quietly downloading anything they find missing.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
