"""Build steps pyproject.toml can't express.

Generating the `voice.v1` stubs, and the requirements they imply.

The stubs (src/voice/, gitignored) are generated from proto/ whenever the
package is built, so a wheel always matches the .proto it was built from.
Generated code refuses to run on a grpcio or protobuf older than the
grpcio-tools that generated it, so the runtime requirements are taken from
that grpcio-tools.
"""

import re
from importlib.metadata import requires
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.egg_info import egg_info

ROOT = Path(__file__).parent.resolve()
PROTO_DIR = ROOT / "proto"
OUT_DIR = ROOT / "src"


def generate_stubs() -> None:
    from grpc_tools import protoc

    protos = sorted(str(p) for p in PROTO_DIR.rglob("*.proto"))
    args = [
        "grpc_tools.protoc",
        f"-I{PROTO_DIR}",
        f"--python_out={OUT_DIR}",
        f"--pyi_out={OUT_DIR}",
        f"--grpc_python_out={OUT_DIR}",
        *protos,
    ]
    if protoc.main(args) != 0:
        raise RuntimeError("protoc failed to generate the gRPC stubs")
    # Regular packages, so they install like any other.
    for package in {
        p.parent for p in OUT_DIR.joinpath("voice").rglob("*_pb2.py")
    } | {OUT_DIR / "voice"}:
        package.joinpath("__init__.py").touch()


def runtime_requirements() -> list[str]:
    stub_requirements = [
        r
        for r in requires("grpcio-tools") or []
        if re.match(r"(grpcio|protobuf)\b(?!-)", r, re.IGNORECASE)
    ]
    return stub_requirements + ["grpcio-health-checking>=1.66"]


class EggInfo(egg_info):
    # Runs first for every build (sdist, wheel, editable): the stub packages
    # must exist before files are listed.
    def run(self):
        generate_stubs()
        super().run()


class BuildPy(build_py):
    def run(self):
        generate_stubs()
        super().run()


setup(
    install_requires=runtime_requirements(),
    cmdclass={"egg_info": EggInfo, "build_py": BuildPy},
)
