# voice-service

A gRPC service for speech, running locally on CPU:

- **Text-to-speech**: text in, a WAV recording out (Kokoro, English US/UK voices).
- **Speech analysis**: a recording in; a verbatim and cleaned-up transcript,
  word timings, fluency stats and pronunciation hints out.

The service never records or plays audio: clients send and receive encoded
audio files (WAV, FLAC, OGG, MP3). The API is
[proto/voice/v1/voice.proto](proto/voice/v1/voice.proto).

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

Settings (flag / env var / default):

| Flag | Env var | Default |
|---|---|---|
| `--address` | `VOICE_ADDRESS` | `[::]:50051` |
| `--workers` | `VOICE_WORKERS` | `4` |
| `--asr-model` (`small`, `medium`, `turbo`, `large`) | `VOICE_ASR_MODEL` | `medium` |
| `--max-message-mb` | `VOICE_MAX_MESSAGE_MB` | `64` |
| `--preload` | `VOICE_PRELOAD=1` | off |
| `--log-level` | `VOICE_LOG_LEVEL` | `INFO` |

## Use a client

The client examples below run from this repository and need the stubs from
`make proto` (also when the server runs in Docker).

### Command line

```bash
PYTHONPATH=src .venv/bin/python -m voice_service.client health
PYTHONPATH=src .venv/bin/python -m voice_service.client voices
PYTHONPATH=src .venv/bin/python -m voice_service.client say "Hello there" -o hello.wav
PYTHONPATH=src .venv/bin/python -m voice_service.client analyze hello.wav
```

The server address comes from `--address` or `VOICE_SERVER` (default
`localhost:50051`).

### Python library

`voice_client` is a small client library for other projects. It depends only
on `grpcio`, `protobuf` and `grpcio-health-checking`, and returns plain
dataclasses. Install it in the other project's environment, from a checkout
of this repository or straight from git:

```bash
pip install /path/to/voice-service
pip install "voice-client @ git+<repo-url>"
```

The `voice-client` distribution contains only the client: `voice_client` and
the `voice.v1` gRPC stubs, generated from the `.proto` when it is built. To
build an sdist and wheel into `dist/` (to publish, or install elsewhere):

```bash
make dist
```

Within this repository you can also skip installing it and put `src/` on
`PYTHONPATH`, as below.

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
        print(issue.word, issue.expected_ipa, "->", issue.heard, issue.differences)
```

```bash
PYTHONPATH=src .venv/bin/python example.py
```

Failed calls raise `voice_client.VoiceError`: `InvalidInputError` for bad
input (the message says why), `ServiceUnavailableError` when the server can't
be reached.

If the server didn't preload the models, the first `synthesize` or `analyze`
call is slow while they load; the default timeouts (120 s and 600 s) allow
for that.

### Other languages

Generate a client from [proto/voice/v1/voice.proto](proto/voice/v1/voice.proto)
with your language's gRPC tooling. The server also supports reflection, so
`grpcurl` works without the `.proto` file:

```bash
grpcurl -plaintext localhost:50051 list
grpcurl -plaintext -d '{"text": "Hello"}' localhost:50051 voice.v1.VoiceService/Synthesize
```

## Tests

```bash
make test          # locally
make docker-test   # in Docker
```

The models are faked in tests, so nothing is downloaded.
