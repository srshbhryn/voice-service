"""Install models into the models directory, from Hugging Face.

The only part of the service that downloads anything; run it with
`python -m voice_service download`.
"""

import logging
import shutil
from collections.abc import Iterable
from pathlib import Path

from .models import ModelSpec, ModelStore

log = logging.getLogger(__name__)


def download(
    store: ModelStore,
    specs: Iterable[ModelSpec],
    force: bool = False,
) -> list[ModelSpec]:
    """Install `specs`; returns the ones that were downloaded.

    Models already installed are skipped, unless `force` is set.
    """
    store.root.mkdir(parents=True, exist_ok=True)
    installed = []
    for spec in specs:
        if store.has(spec) and not force:
            log.info(
                "%s: already installed",
                spec.name,
                extra={"model": spec.name},
            )
            continue
        install(store, spec)
        installed.append(spec)
    return installed


def install(store: ModelStore, spec: ModelSpec) -> None:
    """Download and install one model, replacing any installed copy.

    Staged next to its final place and moved there once complete, so an
    interrupted download never looks installed.
    """
    staging = store.root / f".{spec.name}.partial"
    shutil.rmtree(staging, ignore_errors=True)
    log.info(
        "%s: downloading %s",
        spec.name,
        spec.repo,
        extra={"model": spec.name},
    )
    files = fetch(spec.repo, spec.patterns, staging / "download")
    if spec.convert:
        log.info("%s: converting", spec.name, extra={"model": spec.name})
        spec.convert(files, staging / "converted")
        files = staging / "converted"
    missing = [name for name in spec.required if not (files / name).is_file()]
    if missing:
        raise RuntimeError(
            f"{spec.name}: {spec.repo} didn't provide {', '.join(missing)}",
        )
    target = store.path(spec)
    shutil.rmtree(target, ignore_errors=True)
    files.rename(target)
    shutil.rmtree(staging)
    log.info(
        "%s: installed in %s",
        spec.name,
        target,
        extra={"model": spec.name},
    )


def fetch(repo: str, patterns: Iterable[str], directory: Path) -> Path:
    """Download the files of `repo` matching `patterns` into `directory`."""
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo,
        local_dir=directory,
        allow_patterns=list(patterns),
    )
    # Hugging Face's bookkeeping for the download, not part of the model.
    shutil.rmtree(directory / ".cache", ignore_errors=True)
    return directory
