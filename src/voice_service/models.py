"""Model files: what each model needs, where it lives, which device runs it.

Every model is a plain directory under the models directory
(VOICE_MODELS_DIR), filled by `python -m voice_service download`. The service
itself never downloads anything: using a model that isn't installed raises
ModelMissing.
"""

import contextlib
import logging
import queue
import threading
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from .errors import ModelMissing, SetupError

log = logging.getLogger(__name__)

DEFAULT_DIR = Path.home() / ".cache" / "voice-service"
DEVICES = ("auto", "cpu", "cuda")

T = TypeVar("T")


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


class Pool(Generic[T]):
    """Up to `size` instances of a model, each used by one caller at a time.

    The models aren't known to be thread-safe, so an instance is never shared;
    separate instances run in parallel. Instances are created on `load`, or
    else when every existing one is busy, and kept for the life of the
    process. Each is a full copy of the model, in memory or on the GPU.
    """

    def __init__(self, create: Callable[[], T], size: int = 1) -> None:
        if size < 1:
            raise ValueError(f"a pool needs at least one instance, not {size}")
        self.size = size
        self._create = create
        self._idle: queue.SimpleQueue[T] = queue.SimpleQueue()
        self._created = 0
        self._lock = threading.Lock()

    def load(self) -> None:
        """Create the instances not created yet."""
        while (instance := self._new()) is not None:
            self._idle.put(instance)

    @contextlib.contextmanager
    def take(self) -> Iterator[T]:
        """An instance to use, waiting for one if all `size` are busy."""
        try:
            instance = self._idle.get_nowait()
        except queue.Empty:
            new = self._new()
            instance = self._idle.get() if new is None else new
        try:
            yield instance
        finally:
            self._idle.put(instance)

    def _new(self) -> T | None:
        """A new instance; None if there are `size` already."""
        with self._lock:
            if self._created == self.size:
                return None
            self._created += 1
        try:
            return self._create()
        except BaseException:
            with self._lock:
                self._created -= 1
            raise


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
