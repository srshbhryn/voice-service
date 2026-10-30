# voice-service

A standalone gRPC service for speech: text-to-speech, and analysis of
recorded speech (verbatim transcript, word timings, fluency, pronunciation
hints). It runs on CPU and is meant to sit behind any client: a CLI, an
agent, a web backend.

**The service never records or plays audio.** Clients capture and play sound
themselves and exchange encoded audio files (WAV, FLAC, OGG, MP3) with the
service. Keep it that way: no microphone, speaker, or UI code in this repo.

## API

The contract is [proto/voice/v1/voice.proto](proto/voice/v1/voice.proto)
(package `voice.v1`, service `VoiceService`):

- `Synthesize(text, voice, speed)` → WAV bytes, sample rate, duration, and the
  IPA the text was pronounced with.
- `Analyze(audio, language, skip_pronunciation, pause_min_seconds)` →
  verbatim and intended text, words with timings and flags, fluency stats,
  and pronunciation issues plus the differences that recur across words.
- `ListVoices()` → voices `Synthesize` accepts, and the default.

The server also serves the standard `grpc.health.v1.Health` service
(`SERVING` once it is ready) and server reflection, so `grpcurl` works
without the `.proto` file.

Bad input is `INVALID_ARGUMENT` with a readable message; a model the call
needs that isn't installed is `FAILED_PRECONDITION`. Unset fields (empty
string, 0) mean "use the default", as documented in the proto.

### Evolving the API

- Never renumber or reuse field numbers; add new fields with new numbers.
  Mark removed fields `reserved`.
- Breaking changes go in a new package (`voice.v2`), not into `v1`.
- Keep the proto comments complete: for clients they are the documentation.

## Models

All local, loaded lazily on first use (or at startup with `--preload`),
cached for the life of the process, and each engine is guarded by a lock,
since the models aren't known to be thread-safe. They run on the GPU or CPU
(`--device auto|cpu|cuda`; `auto` uses the GPU when torch sees one).

- Text-to-speech: Kokoro-82M (English voices, US and UK).
- Speech-to-text: CrisperWhisper 2.0 (verbatim + intended transcripts, word
  timestamps). Size: `small`, `medium` (default), `turbo`, `large`.
- Heard phones: wav2vec2 phoneme recognizer
  (`facebook/wav2vec2-lv-60-espeak-cv-ft`).
- Dictionary pronunciations: espeak-ng (system package) via `phonemizer`.

**The service never downloads models.** `python -m voice_service download`
installs them, each as a plain directory under the models directory
(`VOICE_MODELS_DIR`, default `~/.cache/voice-service`; `/models` in Docker):
`kokoro-82m/`, `crisperwhisper-<size>/` (converted to CTranslate2 int8 at
download time; the GPU computes in float16 on top of it), and
`wav2vec2-phonemes/`. Each engine declares its `models.ModelSpec`s and loads
only through `ModelStore.require`, which raises `errors.ModelMissing` for a
model that isn't installed. Commands that run models set `HF_HUB_OFFLINE=1`
so the libraries underneath can't download either.

Phoneme results are approximate: a single flagged word is a hint, recurring
differences are the signal. Stress is not measured.

## Layout

```
proto/voice/v1/voice.proto   # the API
src/voice_service/
  __main__.py   # `python -m voice_service <command>`, see cli.py
  cli.py        # commands (serve, download), flags / VOICE_* env vars
  server.py     # gRPC servicer, proto conversion, server setup
  models.py     # model specs, the models directory, device choice
  download.py   # installs models into the models directory
  tts.py        # Kokoro synthesis, voice list
  analysis.py   # transcription, fluency, pronunciation; per-language settings
  audio.py      # decode uploaded files, encode WAV
  errors.py     # InvalidInput, ModelMissing: bad requests and setups vs.
                # server failures
  client.py     # reference CLI client (also the Docker healthcheck)
src/voice_client/  # client library for other projects (the `voice-client` distribution)
src/voice/      # generated stubs (gitignored), from `make proto`
tests/          # pytest; models are faked, nothing is downloaded
```

The engines (`tts.Synthesizer`, `analysis.Analyzer`) know nothing about
gRPC: they take and return plain Python/numpy values. `server.py` is the only
module that touches protobuf.

Raise `errors.InvalidInput` for a bad request (the servicer turns it into
`INVALID_ARGUMENT` with its message), never a bare `ValueError`: anything else
that escapes is a server failure and must not be reported as the client's
fault. `errors.ModelMissing` becomes `FAILED_PRECONDITION`.

## Running

Python 3.12 (Kokoro doesn't support 3.13 yet) and `espeak-ng` installed.

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
make proto     # generate stubs into src/voice/ (again after any .proto change)
make download  # install the models (once; skips those already installed)
make run       # serve on [::]:50051
make test
make lint    # ruff check, ruff format --check, mypy
make format  # ruff check --fix, ruff format
```

Commands: `serve` (gRPC) and `download` (`--force` to reinstall,
`--asr-model small medium …` for several sizes). Configuration (flag / env
var / default): `--models-dir` `VOICE_MODELS_DIR` `~/.cache/voice-service`;
`--device` `VOICE_DEVICE` auto; `--asr-model` `VOICE_ASR_MODEL` medium;
`--log-level` `VOICE_LOG_LEVEL` INFO; for `serve` also `--address`
`VOICE_ADDRESS` `[::]:50051`; `--workers` `VOICE_WORKERS` 4;
`--max-message-mb` `VOICE_MAX_MESSAGE_MB` 64; `--preload` `VOICE_PRELOAD=1`.

Client, against a running server (`VOICE_SERVER`, default `localhost:50051`):

```
PYTHONPATH=src .venv/bin/python -m voice_service.client voices
PYTHONPATH=src .venv/bin/python -m voice_service.client say "Hello there" -o hello.wav
PYTHONPATH=src .venv/bin/python -m voice_service.client analyze speech.wav
```

### Client package

`pyproject.toml` / `setup.py` / `MANIFEST.in` build only the client library,
as `voice-client`: `voice_client` plus the `voice.v1` stubs, generated from
`proto/` at build time (`setup.py` runs protoc). Its grpcio and protobuf
requirements are taken from the grpcio-tools that generated the stubs, since
generated code refuses older runtimes. The server is not packaged.

```
make dist                 # sdist + wheel into dist/
pip install .             # or `pip install -e .` while developing
```

Bump `version` in `pyproject.toml` when the client or the proto changes.

### Docker

```
make docker          # image `voice-service` (runtime target)
make docker-test     # build the test target and run pytest in it
docker run --rm -p 50051:50051 -v voice-models:/models -e VOICE_PRELOAD=1 voice-service
```

The `voice-models` volume keeps downloaded models between runs; without it
every new container downloads them again (a few GB). The image runs as a
non-root user and has a healthcheck based on the gRPC health service.

## Extending

- **New analysis language**: add an entry to `analysis.LANGUAGES` (Whisper
  code, espeak voice, fillers, function words). Check the phoneme diff on
  real recordings; `LOOSE` and `SPLIT` were tuned for English.
- **New TTS voice or language**: add it to `tts.VOICES`. Kokoro's non-English
  pipelines need extra packages; add them to `requirements.txt`.
- **New RPC**: proto first, then `make proto`, then the engine (plain
  Python), then the servicer method and its proto conversion, then a test in
  `tests/test_server.py` with a fake engine.

## Conventions

- Keep engines free of I/O and gRPC; keep the servicer thin.
- Keep `voice_client` independent of the server: it may import only grpcio,
  protobuf, grpcio-health-checking and the `voice.v1` stubs, and returns its
  own dataclasses, not protobuf messages. Mirror proto changes in its types.
- Lines are at most 80 characters; `make lint` must pass. When a call,
  signature or collection doesn't fit on one line, put each item on its own
  line with a trailing comma, never aligned continuation lines:

  ```python
  result = analyzer.analyze(
      samples,
      language,
      pronunciation=True,
  )
  ```

  Ruff enforces this (COM812 plus the formatter). Wrap long comments and
  docstrings by hand.
- Log with `logging`, never `print`, in server code.
- Tests must not download models: fake engines by overriding `_generate` /
  `_run`, as `tests/test_server.py` does, and fake `download.fetch`.
- Don't commit generated code (`src/voice/`) or model files.
- Small, meaningful commits: each does one thing, can be described by a
  short imperative subject line, and leaves the project working (tests and
  `make lint` pass at every commit). Split unrelated changes into separate
  commits.
