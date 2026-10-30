"""Model files: what each model needs, where it lives, which device runs it.

Every model is a plain directory under the models directory
(VOICE_MODELS_DIR), filled by `python -m voice_service download`. The service
itself never downloads anything: using a model that isn't installed raises
ModelMissing.
"""

import logging
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .errors import ModelMissing, SetupError

log = logging.getLogger(__name__)

DEFAULT_DIR = Path.home() / ".cache" / "voice-service"
DEVICES = ("auto", "cpu", "cuda")


@dataclass(frozen=True)
class ModelSpec:
    name: str  # its directory under the models directory
    description: str
    repo: str  # the Hugging Face repo it is downloaded from
    patterns: tuple[str, ...]  # what to download from the repo
    required: tuple[str, ...]  # files that must exist once it's installed
    # Turns the downloaded directory (first argument) into the installed one
    # (second, not existing yet); None installs the files as downloaded.
    convert: Callable[[Path, Path], None] | None = None


class ModelStore:
    """The models directory."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, spec: ModelSpec) -> Path:
        return self.root / spec.name

    def has(self, spec: ModelSpec) -> bool:
        path = self.path(spec)
        return all((path / name).is_file() for name in spec.required)

    def require(self, spec: ModelSpec) -> Path:
        """The model's directory; ModelMissing if it isn't installed."""
        if not self.has(spec):
            raise ModelMissing(
                f"the {spec.description} isn't installed; install it with "
                "`python -m voice_service download`",
            )
        return self.path(spec)

    def missing(self, specs: Iterable[ModelSpec]) -> list[ModelSpec]:
        return [spec for spec in specs if not self.has(spec)]


def default_dir() -> Path:
    return Path(os.environ.get("VOICE_MODELS_DIR", DEFAULT_DIR))


def resolve_device(requested: str) -> str:
    """The device to run on, "cpu" or "cuda", for a requested one.

    "auto" is "cuda" if there is a GPU, else "cpu".
    """
    if requested not in DEVICES:
        raise ValueError(
            f"unknown device {requested!r}; use one of: {', '.join(DEVICES)}",
        )
    if requested == "cpu":
        return "cpu"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if requested == "cuda":
        raise SetupError("device cuda: no CUDA GPU is available")
    log.info("no CUDA GPU available; running on CPU")
    return "cpu"
