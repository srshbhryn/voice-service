# voice-service

A gRPC service for speech, running locally on CPU or GPU:

- **Text-to-speech**: text in, a WAV recording out (Kokoro, English US/UK voices).
- **Speech analysis**: a recording in; a verbatim and cleaned-up transcript,
  word timings, fluency stats and pronunciation hints out.

The service never records or plays audio: clients send and receive encoded
audio files (WAV, FLAC, OGG, MP3), and record and play them themselves.

This repository holds the server and `voice-client`, a Python client library
for using it from other projects.

## API

The contract is [proto/voice/v1/voice.proto](proto/voice/v1/voice.proto)
(package `voice.v1`, service `VoiceService`); its comments document every
field.

| RPC | Takes | Returns |
|---|---|---|
| `Synthesize` | text, voice, speed | WAV bytes, sample rate, duration, the IPA it was pronounced with |
| `Analyze` | an audio file, language, skip pronunciation, min pause length | verbatim and intended text, words with timings, fluency stats, pronunciation issues |
| `ListVoices` | | the voices `Synthesize` accepts, and the default |

Unset fields (empty string, 0) mean "use the default". Bad input fails with
`INVALID_ARGUMENT` and a readable message; a call that needs a model the
server doesn't have installed fails with `FAILED_PRECONDITION`. The server also serves the
standard gRPC health service (`SERVING` once ready) and reflection.

Pronunciation results are approximate: a single flagged word is a hint,
differences that recur across words are the signal. Stress is not measured.

## Run the server

### With Docker Compose (easiest)

```bash
docker compose up
```

[compose.yaml](compose.yaml) runs two services that share a `models` volume:
`download` installs the models that are missing (about 2.3 GB, once) and
exits, then `server` starts with the volume mounted read-only, since it never
downloads anything, and reports healthy once the models are loaded.

```bash
docker compose run --rm download --force         # reinstall the models
VOICE_ASR_MODEL=small docker compose up          # another speech-to-text size
docker compose -f compose.yaml -f compose.gpu.yaml up   # on the GPU
```

### Docker images

One Dockerfile, three images. Each runs the gRPC server by default and the
RunPod worker with `python -m voice_service runpod`, so gRPC and RunPod need
no separate images.

| Make target | Image | Runs on | Models |
|---|---|---|---|
| `make docker-cpu` (`make docker`) | `voice-service:cpu` | CPU | volume on `/models` |
| `make docker-gpu` | `voice-service:gpu` | GPU, or CPU without one | volume on `/models` |
| `make docker-gpu-baked` | `voice-service:gpu-baked` | GPU only | in the image |

```bash
docker run --rm -v voice-models:/models voice-service:cpu python -m voice_service download
docker run --rm -p 50051:50051 -v voice-models:/models:ro voice-service:cpu
docker run --rm -p 50051:50051 --gpus all -v voice-models:/models:ro voice-service:gpu
docker run --rm -p 50051:50051 --gpus all voice-service:gpu-baked
```

The GPU images need the NVIDIA driver and Container Toolkit on the host; they
use PyTorch for CUDA 12, which the speech-to-text engine (CTranslate2)
requires. `gpu-baked` contains the models (`--build-arg ASR_MODEL=small` for
another size) and refuses to start without a GPU; build it with
`--build-arg DEVICE=auto` to allow the CPU, or from `VARIANT=cpu` (and
`DEVICE=cpu`) for a CPU image with the models inside.

### Locally

Needs Python 3.12 and `espeak-ng` (`sudo apt install espeak-ng`).

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
make proto      # generate the gRPC stubs into src/voice/
make download   # install the models into ~/.cache/voice-service
make run        # serve on [::]:50051
```

For a smaller, faster speech-to-text model:

```bash
PYTHONPATH=src .venv/bin/python -m voice_service download --asr-model small
PYTHONPATH=src .venv/bin/python -m voice_service serve --asr-model small
```

### Models

The server loads models only from the models directory (`--models-dir`,
`VOICE_MODELS_DIR`) and never downloads them; a request that needs a model
that isn't installed fails with `FAILED_PRECONDITION`, and the server logs
the missing ones at startup. Install them with `download`:

```bash
python -m voice_service download                      # what's missing
python -m voice_service download --force              # everything, again
python -m voice_service download --asr-model small --asr-model turbo
```

Each model is a directory in the models directory: `kokoro-82m`,
`crisperwhisper-<size>` (converted for CTranslate2 once, at download time)
and `wav2vec2-phonemes`. A download that is interrupted leaves no partial
model behind.

### GPU

`--device auto` (the default) runs the models on the GPU when torch sees
one, and on the CPU otherwise; `--device cuda` refuses to start without a
GPU, `--device cpu` never uses one. A local GPU install needs a CUDA build of
torch (`requirements.txt` installs the CPU build):

```bash
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu126
```

### Settings

| Flag | Env var | Default |
|---|---|---|
| `--models-dir` | `VOICE_MODELS_DIR` | `~/.cache/voice-service` (`/models` in Docker) |
| `--device` (`auto`, `cpu`, `cuda`) | `VOICE_DEVICE` | `auto` |
| `--asr-model` (`small`, `medium`, `turbo`, `large`) | `VOICE_ASR_MODEL` | `medium` |
| `--log-level` | `VOICE_LOG_LEVEL` | `INFO` |
| `--address` (`serve`) | `VOICE_ADDRESS` | `[::]:50051` |
| `--workers` (`serve`) | `VOICE_WORKERS` | `4` |
| `--max-message-mb` (`serve`) | `VOICE_MAX_MESSAGE_MB` | `64` |
| `--tts-instances` (`serve`) | `VOICE_TTS_INSTANCES` | `1` |
| `--asr-instances` (`serve`) | `VOICE_ASR_INSTANCES` | `1` |
| `--phoneme-instances` (`serve`) | `VOICE_PHONEME_INSTANCES` | `1` |

With Docker, pass them as env vars: `docker run -e VOICE_ASR_MODEL=small …`.

Logs are JSON, one object per line (`time`, `level`, `logger`, `message`,
plus fields of their own), written to stdout; `voices`, `say` and `analyze`
write them to stderr instead, since their stdout is the result.

#### Instances

Each model instance serves one request at a time; a request that needs a
model whose instances are all busy waits for one. To run more requests at once,
keep more instances of a model: text-to-speech for `Synthesize`, and
speech-to-text and the phoneme recognizer for `Analyze` (it uses one of each,
in turn). The server loads them all at startup. Each instance takes the
model's memory again, in RAM or on the GPU, and on the CPU the instances share
its cores. Keep `--workers` above the instances in all, so requests waiting for
a model leave threads for the rest:

```bash
VOICE_TTS_INSTANCES=2 VOICE_ASR_INSTANCES=2 VOICE_WORKERS=8 make run
```

A request waiting for a model still holds a worker thread. With the defaults
(4 workers, one speech-to-text instance), 4 `Analyze` calls arriving together
take the whole pool: one runs, three wait, and health checks and `ListVoices`
queue behind them, so a long analysis can make the Docker healthcheck time
out. Raise `--workers` above the slow requests you expect in flight at once.
The server doesn't yet cap concurrent calls (`maximum_concurrent_rpcs`), so
excess calls queue rather than fail fast with `RESOURCE_EXHAUSTED`.

### Without a server

Each operation also runs in process, from the command line, with the same
models and settings (`--models-dir`, `--device`, `--asr-model`):

```bash
PYTHONPATH=src .venv/bin/python -m voice_service voices
PYTHONPATH=src .venv/bin/python -m voice_service say "Hello there" -o hello.wav
PYTHONPATH=src .venv/bin/python -m voice_service analyze hello.wav > analysis.json
```

`analyze` prints the same JSON as the RunPod worker returns.

## RunPod serverless

`python -m voice_service runpod` runs the service as a
[RunPod](https://www.runpod.io/) serverless worker: it loads the installed
models, then takes jobs. A job's `input` names an `operation` and its
arguments, named as in the gRPC API, with audio files as base64:

```json
{"input": {"operation": "synthesize", "text": "Hello", "voice": "bf_emma"}}
{"input": {"operation": "analyze", "audio_base64": "UklGR...", "skip_pronunciation": true}}
{"input": {"operation": "voices"}}
```

The output is the matching gRPC response as JSON (proto field names), with
`audio_base64` for synthesized audio and `pronunciation: null` when skipped.
Bad input, or a model that isn't installed, gives `{"error": "..."}`, which
RunPod reports as a failed job. RunPod's own options for trying a worker
locally are passed on:

```bash
PYTHONPATH=src .venv/bin/python -m voice_service runpod \
    --test_input '{"input": {"operation": "synthesize", "text": "Hello"}}'
```

To deploy, push an image to a registry and create a serverless endpoint
from it, with `python -m voice_service runpod` as the container start
command:

- `voice-service:gpu-baked`: models inside the image, so workers start
  without downloading anything. Keep that image in a private registry: it
  redistributes the model weights, and CrisperWhisper's license limits that
  (see [Licenses](#licenses)).
- `voice-service:gpu` with a network volume: set
  `VOICE_MODELS_DIR=/runpod-volume/models` and install the models into it
  once, e.g. from a pod with the volume attached
  (`python -m voice_service download`).

## Python client: `voice-client`

A small library for calling the service from other projects. It depends only
on `grpcio`, `protobuf` and `grpcio-health-checking` (none of the server's
models), needs Python 3.10+, and returns plain dataclasses.

### Install

From a checkout of this repository, or straight from git:

```bash
pip install /path/to/voice-service
pip install "voice-client @ git+https://github.com/srshbhryn/voice-service.git"
```

The package contains only the client: `voice_client` and the `voice.v1` gRPC
stubs, generated from the `.proto` when it is built.

### Use

```python
from pathlib import Path
from voice_client import VoiceClient

with VoiceClient("localhost:50051") as voice:
    if not voice.is_ready():
        raise SystemExit("server not ready yet")

    print("voices:", [v.name for v in voice.list_voices().voices])

    # Text -> recording
    speech = voice.synthesize("Could you walk me through it?")
    Path("question.wav").write_bytes(speech.audio)
    print(f"{speech.duration_seconds:.1f}s, IPA: {speech.ipa}")

    # Recording -> analysis (bytes or a path)
    result = voice.analyze("question.wav")
    print("verbatim:", result.verbatim)
    print("wpm:", result.fluency.words_per_minute)
    for issue in result.pronunciation.issues:
        print(
            issue.word, issue.expected_ipa, "->", issue.heard, issue.differences
        )
```

| Method | Returns |
|---|---|
| `VoiceClient(address="localhost:50051", *, max_message_mb=64, credentials=None)` | a client; pass `credentials` (e.g. `grpc.ssl_channel_credentials()`) for TLS |
| `synthesize(text, *, voice="", speed=0.0, timeout=120)` | `Speech`: `audio` (WAV bytes), `sample_rate`, `duration_seconds`, `ipa` |
| `analyze(audio, *, language="", skip_pronunciation=False, pause_min_seconds=0.0, timeout=600)` | `Analysis`: `verbatim`, `intended`, `words`, `fluency`, `pronunciation` (`None` when skipped) |
| `list_voices(*, timeout=10)` | `Voices`: `voices` (name, language, description), `default` |
| `is_ready(*, timeout=3)` | `True` once the server is up and serving |

One client is thread-safe and should be reused. Failed calls raise
`voice_client.VoiceError`: `InvalidInputError` for bad input (the message
says why), `ServiceUnavailableError` when the server can't be reached,
`ModelsUnavailableError` when the server doesn't have a model installed.

The server loads its models at startup, and `is_ready()` is false until it
has. Calls made before that wait for them; the default timeouts allow for it.

### Build

```bash
make dist   # sdist and wheel into dist/
```

## Other clients

**Command line**, from this repository (after `make proto`):

```bash
PYTHONPATH=src .venv/bin/python -m voice_service.client health
PYTHONPATH=src .venv/bin/python -m voice_service.client voices
PYTHONPATH=src .venv/bin/python -m voice_service.client say "Hello there" -o hello.wav
PYTHONPATH=src .venv/bin/python -m voice_service.client analyze hello.wav
```

The server address comes from `--address` or `VOICE_SERVER` (default
`localhost:50051`).

**Other languages**: generate a client from
[proto/voice/v1/voice.proto](proto/voice/v1/voice.proto) with your language's
gRPC tooling. Thanks to reflection, `grpcurl` works without the `.proto` file:

```bash
grpcurl -plaintext localhost:50051 list
grpcurl -plaintext -d '{"text": "Hello"}' localhost:50051 voice.v1.VoiceService/Synthesize
```

## Development

```bash
make test          # tests, locally
make lint          # ruff (lint and format check) and mypy
make format        # ruff: fix what it can, reformat
make docker-test   # tests, in Docker
```

The models are faked in tests, so nothing is downloaded. Contributor notes
(layout, conventions, evolving the API) are in [CLAUDE.md](CLAUDE.md).

## Licenses

The code in this repository is under the [MIT License](LICENSE). The models
and some libraries it runs have licenses of their own, which apply when you
download or deploy them:

| Component | Used for | License |
|---|---|---|
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | text-to-speech | Apache-2.0 |
| [CrisperWhisper 2.0](https://huggingface.co/nyralabs/CrisperWhisper2.0_medium) | speech-to-text | Nyra Health non-commercial research license |
| [wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | heard phones | Apache-2.0 |
| espeak-ng, `phonemizer-fork` | dictionary pronunciations | GPL-3.0 |

CrisperWhisper's weights are for non-commercial research only: commercial
use of `Analyze` needs a license from Nyra Health or another speech-to-text
model. Read each model card's terms before deploying.
