# syntax=docker/dockerfile:1

# Shared by the runtime image (default) and the test image (--target test).
FROM python:3.12-slim AS base

# espeak-ng: dictionary pronunciations for analysis, and Kokoro's fallback for
# words it doesn't know.
RUN apt-get update \
 && apt-get install -y --no-install-recommends espeak-ng \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY proto proto
COPY src src
RUN python -m grpc_tools.protoc -Iproto --python_out=src --pyi_out=src --grpc_python_out=src \
    $(find proto -name '*.proto')

# Models are installed in /models by `python -m voice_service download`;
# mount a volume there. The server only reads it.
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    VOICE_MODELS_DIR=/models


FROM base AS test
COPY requirements-dev.txt pytest.ini ./
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY tests tests
CMD ["python", "-m", "pytest"]


FROM base AS runtime
RUN useradd --create-home app && mkdir /models && chown app /models
USER app
VOLUME /models
EXPOSE 50051
# Start period: with VOICE_PRELOAD=1 the server reports healthy only once the
# models are loaded.
HEALTHCHECK --interval=30s --timeout=5s --start-period=5m \
    CMD ["python", "-m", "voice_service.client", "health"]
CMD ["python", "-m", "voice_service", "serve"]
