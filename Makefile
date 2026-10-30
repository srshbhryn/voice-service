PYTHON ?= .venv/bin/python
IMAGE ?= voice-service
PROTOS := $(shell find proto -name '*.proto')

.PHONY: proto run download test lint format dist docker docker-cpu docker-gpu \
	docker-gpu-baked docker-test

# Stubs go to src/voice/ (gitignored), importable as voice.v1.voice_pb2.
proto:
	$(PYTHON) -m grpc_tools.protoc -Iproto --python_out=src --pyi_out=src --grpc_python_out=src $(PROTOS)

run: proto
	PYTHONPATH=src $(PYTHON) -m voice_service serve

# Install the models (into VOICE_MODELS_DIR, default ~/.cache/voice-service).
download:
	PYTHONPATH=src $(PYTHON) -m voice_service download

test: proto
	$(PYTHON) -m pytest

# Ruff warns that COM812 may conflict with its formatter; it's on on purpose:
# trailing commas make the formatter put one item per line.
lint: proto
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -m mypy

# Format first so long lines are split, then add the trailing commas, then
# format again to put one item per line.
format:
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

# The client library's sdist and wheel (voice-client), into dist/.
dist:
	rm -rf dist build
	$(PYTHON) -m build

# Images (see the Dockerfile): CPU only; GPU with CPU fallback; GPU only with
# the models inside.
docker: docker-cpu

docker-cpu:
	docker build -t $(IMAGE):cpu .

docker-gpu:
	docker build --build-arg VARIANT=gpu -t $(IMAGE):gpu .

docker-gpu-baked:
	docker build --build-arg VARIANT=gpu --target baked -t $(IMAGE):gpu-baked .

docker-test:
	docker build --target test -t $(IMAGE):test .
	docker run --rm $(IMAGE):test
