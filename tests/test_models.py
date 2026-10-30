"""The models directory and the downloader, with Hugging Face faked out."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from voice_service import download
from voice_service.errors import ModelMissing, SetupError
from voice_service.models import ModelSpec, ModelStore, resolve_device

PLAIN = ModelSpec(
    name="plain",
    description="plain model",
    repo="org/plain",
    patterns=("*",),
    required=("weights", "config.json"),
)


def convert(source: Path, target: Path) -> None:
    target.mkdir()
    (target / "converted").write_text((source / "weights").read_text())


CONVERTED = ModelSpec(
    name="converted",
    description="converted model",
    repo="org/converted",
    patterns=("*",),
    required=("converted",),
    convert=convert,
)


@pytest.fixture
def fetched(monkeypatch):
    """Fakes downloads: each writes the repo's files; returns the repos."""
    repos = []

    def fetch(repo, patterns, directory):
        repos.append(repo)
        directory.mkdir(parents=True)
        (directory / "weights").write_text(f"{repo} #{len(repos)}")
        (directory / "config.json").write_text("{}")
        return directory

    monkeypatch.setattr(download, "fetch", fetch)
    return repos


def test_store_requires_every_file(tmp_path):
    store = ModelStore(tmp_path)
    assert store.missing([PLAIN]) == [PLAIN]
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "weights").write_text("")
    with pytest.raises(ModelMissing, match="plain model.*download"):
        store.require(PLAIN)
    (tmp_path / "plain" / "config.json").write_text("")
    assert store.require(PLAIN) == tmp_path / "plain"
    assert store.missing([PLAIN]) == []


def test_download_installs_and_converts(tmp_path, fetched):
    store = ModelStore(tmp_path / "models")
    assert download.download(store, [PLAIN, CONVERTED]) == [PLAIN, CONVERTED]
    assert store.missing([PLAIN, CONVERTED]) == []
    assert (tmp_path / "models" / "converted" / "converted").read_text() == (
        "org/converted #2"
    )
    # Only the installed models are left: no staging, no download metadata.
    assert sorted(p.name for p in store.root.iterdir()) == [
        "converted",
        "plain",
    ]


def test_download_skips_installed_models_unless_forced(tmp_path, fetched):
    store = ModelStore(tmp_path)
    download.download(store, [PLAIN])
    assert download.download(store, [PLAIN, CONVERTED]) == [CONVERTED]
    assert fetched == ["org/plain", "org/converted"]

    assert download.download(store, [PLAIN], force=True) == [PLAIN]
    assert (tmp_path / "plain" / "weights").read_text() == "org/plain #3"


def test_download_replaces_an_incomplete_model(tmp_path, fetched):
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "weights").write_text("half")
    download.download(ModelStore(tmp_path), [PLAIN])
    assert (tmp_path / "plain" / "weights").read_text() == "org/plain #1"


def test_download_rejects_a_repo_without_the_files(tmp_path, fetched):
    spec = ModelSpec("odd", "odd model", "org/odd", ("*",), ("missing.bin",))
    store = ModelStore(tmp_path)
    with pytest.raises(RuntimeError, match="missing.bin"):
        download.download(store, [spec])
    assert not store.path(spec).exists()


@pytest.fixture
def gpu(monkeypatch):
    """Fakes torch; set `gpu.available` to say whether it sees a GPU."""
    cuda = SimpleNamespace(available=False)
    cuda.is_available = lambda: cuda.available
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    return cuda


def test_auto_device_falls_back_to_cpu(gpu):
    assert resolve_device("auto") == "cpu"
    assert resolve_device("cpu") == "cpu"
    gpu.available = True
    assert resolve_device("auto") == resolve_device("cuda") == "cuda"
    assert resolve_device("cpu") == "cpu"


def test_cuda_device_requires_a_gpu(gpu):
    with pytest.raises(SetupError, match="no CUDA GPU"):
        resolve_device("cuda")
    with pytest.raises(ValueError, match="unknown device"):
        resolve_device("tpu")
