# syntax=docker/dockerfile:1

# One image per hardware variant. Each runs the gRPC server by default, or a
# RunPod serverless worker with `python -m voice_service runpod`:
#
#   make docker-cpu        voice-service:cpu        CPU only
#   make docker-gpu        voice-service:gpu        GPU, falls back to the CPU
#   make docker-gpu-baked  voice-service:gpu-baked  GPU only, models inside
#
# i.e. docker build [--build-arg VARIANT=gpu] [--target baked] .

# cpu or gpu: which PyTorch build to install.
ARG VARIANT=cpu


FROM python:3.12-slim AS base
# espeak-ng: dictionary pronunciations for analysis, and Kokoro's fallback for
# words it doesn't know.
RUN apt-get update \
 && apt-get install -y --no-install-recommends espeak-ng \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app


# CPU-only PyTorch: much smaller than the CUDA build.
FROM base AS torch-cpu
RUN pip install --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/cpu
ENV VOICE_DEVICE=cpu


# PyTorch for CUDA 12, not PyPI's default CUDA 13 build: CTranslate2 (speech
# to text) is built for CUDA 12. Runs on the GPU when the container gets one
# (--gpus all), on the CPU otherwise. The host needs only the NVIDIA driver.
FROM base AS torch-gpu
RUN pip install --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/cu126
ENV VOICE_DEVICE=auto


FROM torch-${VARIANT} AS app
# The PyTorch installed above satisfies requirements.txt's `torch`.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY proto proto
COPY src src
RUN python -m grpc_tools.protoc -Iproto --python_out=src --pyi_out=src --grpc_python_out=src \
    $(find proto -name '*.proto')

# Models are installed in /models by `python -m voice_service download`
# (the `download` service in compose.yaml); the server only reads it.
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    VOICE_MODELS_DIR=/models


FROM app AS test
COPY requirements-dev.txt pytest.ini ./
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY tests tests
CMD ["python", "-m", "pytest"]


FROM app AS server
RUN useradd --create-home --uid 1000 app && mkdir /models && chown app /models
USER app
EXPOSE 50051
# Start period: with VOICE_PRELOAD=1 the server reports healthy only once the
# models are loaded.
HEALTHCHECK --interval=30s --timeout=5s --start-period=5m \
    CMD ["python", "-m", "voice_service.client", "health"]
CMD ["python", "-m", "voice_service", "serve"]


# The models built into the image, for hosts without a models volume, such
# as RunPod serverless (no download at cold start). GPU only by default:
# VOICE_DEVICE=cuda refuses to start without one; --build-arg DEVICE=auto
# allows the CPU.
FROM server AS baked
ARG ASR_MODEL=medium
ARG DEVICE=cuda
# Hugging Face's own cache isn't needed once the models are installed.
RUN python -m voice_service download --asr-model ${ASR_MODEL} \
 && rm -rf /home/app/.cache/huggingface
ENV VOICE_ASR_MODEL=${ASR_MODEL} \
    VOICE_DEVICE=${DEVICE} \
    VOICE_PRELOAD=1


# The default target: models come from a volume on /models.
FROM server AS runtime
