PYTHON ?= .venv/bin/python
IMAGE ?= voice-service
PROTOS := $(shell find proto -name '*.proto')

.PHONY: proto run test dist docker docker-test

# Stubs go to src/voice/ (gitignored), importable as voice.v1.voice_pb2.
proto:
	$(PYTHON) -m grpc_tools.protoc -Iproto --python_out=src --pyi_out=src --grpc_python_out=src $(PROTOS)

run: proto
	PYTHONPATH=src $(PYTHON) -m voice_service

test: proto
	$(PYTHON) -m pytest

# The client library's sdist and wheel (voice-client), into dist/.
dist:
	rm -rf dist build
	$(PYTHON) -m build

docker:
	docker build -t $(IMAGE) .

docker-test:
	docker build --target test -t $(IMAGE):test .
	docker run --rm $(IMAGE):test
