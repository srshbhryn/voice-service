# voice-service

A gRPC service for speech, running locally on CPU:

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
`INVALID_ARGUMENT` and a readable message. The server also serves the
standard gRPC health service (`SERVING` once ready) and reflection.

Pronunciation results are approximate: a single flagged word is a hint,
differences that recur across words are the signal. Stress is not measured.

## Run the server

### With Docker (easiest)

```bash
make docker
docker run --rm -p 50051:50051 -v voice-models:/models -e VOICE_PRELOAD=1 voice-service
```

The first start downloads the models (a few GB) into the `voice-models`
volume, which can take several minutes; with `VOICE_PRELOAD=1` the server
reports ready only once they are loaded. Later starts reuse the volume.

### Locally

Needs Python 3.12 and `espeak-ng` (`sudo apt install espeak-ng`).

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
make proto   # generate the gRPC stubs into src/voice/
make run     # serve on [::]:50051
```

For a smaller, faster speech-to-text model and to load everything up front:

```bash
PYTHONPATH=src .venv/bin/python -m voice_service --asr-model small --preload
```

Models download on first use to `HF_HOME` (default `~/.cache/huggingface`),
and the speech-to-text model is converted once into `CRISPERWHISPER_CACHE`
(default `~/.cache/crisperwhisper`).

### Settings

| Flag | Env var | Default |
|---|---|---|
| `--address` | `VOICE_ADDRESS` | `[::]:50051` |
| `--workers` | `VOICE_WORKERS` | `4` |
| `--asr-model` (`small`, `medium`, `turbo`, `large`) | `VOICE_ASR_MODEL` | `medium` |
| `--max-message-mb` | `VOICE_MAX_MESSAGE_MB` | `64` |
| `--preload` | `VOICE_PRELOAD=1` | off |
| `--log-level` | `VOICE_LOG_LEVEL` | `INFO` |

With Docker, pass them as env vars: `docker run -e VOICE_ASR_MODEL=small …`.

## Python client: `voice-client`

A small library for calling the service from other projects. It depends only
on `grpcio`, `protobuf` and `grpcio-health-checking` (none of the server's
models), needs Python 3.10+, and returns plain dataclasses.

### Install

From a checkout of this repository, or straight from git:

```bash
pip install /path/to/voice-service
pip install "voice-client @ git+<repo-url>"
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
says why), `ServiceUnavailableError` when the server can't be reached.

If the server didn't preload the models, the first `synthesize` or `analyze`
call is slow while they load; the default timeouts allow for that.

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
