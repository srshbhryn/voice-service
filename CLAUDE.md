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

All local, and cached for the life of the process. `serve` and `runpod` load
them at startup, before reporting healthy or taking jobs; `say` and `analyze`
load only what they use, on first use. The models aren't known to be
thread-safe, so each instance serves one request at a time: an engine keeps a
`models.Pool` per model, sized by `serve`'s `--tts-instances`,
`--asr-instances` and `--phoneme-instances` (1 each by default), and a request
waits for a free instance. espeak's backends are shared, behind
`analysis.dictionary.espeak_lock`. They run on the GPU or CPU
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
  cli.py        # commands, flags / VOICE_* env vars
  service.py    # VoiceService: the operations every frontend calls
  grpc_server.py     # frontend: gRPC servicer, proto conversion, setup
  runpod_handler.py  # frontend: RunPod serverless jobs (JSON)
  models.py     # model specs, the models directory, device choice
  download.py   # installs models into the models directory
  tts.py        # Kokoro synthesis, voice list
  analysis/     # the analysis engine, one file per step:
    analyzer.py       # Analyzer: runs the steps; Analysis, its result
    whisper.py        # speech-to-text (CrisperWhisper)
    phonemes.py       # heard phones (wav2vec2), assigned to words
    dictionary.py     # dictionary pronunciations (espeak-ng)
    pronunciation.py  # heard vs. dictionary phones; recurring differences
    fluency.py        # speech rate, fillers, repeats, pauses
    languages.py      # per-language settings
    words.py          # a transcribed word
  audio.py      # decode uploaded files, encode WAV
  errors.py     # InvalidInput, ModelMissing: bad requests and setups vs.
                # server failures
  utils/        # helpers that belong to no single layer:
    logs.py           # logs as JSON lines, on stdout
  client.py     # reference CLI client (also the Docker healthcheck)
src/voice_client/  # client library for other projects (the `voice-client` distribution)
src/voice/      # generated stubs (gitignored), from `make proto`
tests/          # pytest; models are faked, nothing is downloaded
Dockerfile, compose.yaml, compose.gpu.yaml  # images and a demo deployment
```

Three layers:

- **Engines** (`tts.Synthesizer`, `analysis.Analyzer`) run the models on
  plain Python/numpy values (samples, not files).
- **The service** (`service.VoiceService`) is what every frontend calls:
  audio in and out as encoded files (bytes), arguments and results named and
  shaped like the proto, empty arguments meaning the API's defaults.
- **Frontends** only translate between the service and a wire format:
  `grpc_server.py` (protobuf; the only module that touches it),
  `runpod_handler.py` (JSON jobs, audio as base64), and the `say` /
  `analyze` / `voices` commands in `cli.py` (files and JSON, in process).
  The RunPod output and the CLI's JSON are `dataclasses.asdict` of the
  service's results, so they match the proto's field names.

Raise `errors.InvalidInput` for a bad request (gRPC: `INVALID_ARGUMENT` with
its message; RunPod: `{"error": message}`; CLI: exits with it), never a bare
`ValueError`: anything else that escapes is a server failure and must not be
reported as the client's fault. `errors.ModelMissing` is reported the same
way, as `FAILED_PRECONDITION` in gRPC.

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

Commands: `serve` (gRPC), `runpod` (RunPod serverless worker), `download`
(`--force` to reinstall, `--asr-model small --asr-model medium` for several sizes),
and `voices`, `say`, `analyze`, which run in process, without a server. Configuration (flag / env
var / default): `--models-dir` `VOICE_MODELS_DIR` `~/.cache/voice-service`;
`--device` `VOICE_DEVICE` auto; `--asr-model` `VOICE_ASR_MODEL` medium;
`--log-level` `VOICE_LOG_LEVEL` INFO; for `serve` also `--address`
`VOICE_ADDRESS` `[::]:50051`; `--workers` `VOICE_WORKERS` 4;
`--max-message-mb` `VOICE_MAX_MESSAGE_MB` 64; `--tts-instances`
`VOICE_TTS_INSTANCES`, `--asr-instances` `VOICE_ASR_INSTANCES`,
`--phoneme-instances` `VOICE_PHONEME_INSTANCES`, 1 each.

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
make docker-cpu        # voice-service:cpu        (also `make docker`)
make docker-gpu        # voice-service:gpu        GPU, CPU fallback
make docker-gpu-baked  # voice-service:gpu-baked  GPU only, models inside
make docker-test       # build the test target and run pytest in it
docker compose up      # download the models into a volume, then serve
```

One Dockerfile: `ARG VARIANT=cpu|gpu` picks the PyTorch build (GPU: the
CUDA 12 index, since CTranslate2 is built for CUDA 12; PyPI's default torch
is CUDA 13) and the default `VOICE_DEVICE`. Targets: `runtime` (default,
models from a volume on `/models`), `baked` (runs `download` at build time;
`ASR_MODEL` and `DEVICE` build args), `test`. Every image runs `serve` by
default and `runpod` when told to, so gRPC and RunPod share images. Don't
declare `VOLUME /models`: build steps after it would lose their writes to it,
which breaks `baked`.

`compose.yaml` runs `download` (one-shot) and then `server`, which mounts the
models volume read-only; `compose.gpu.yaml` overrides both to the GPU image
and gives the server the GPU. The images run as uid 1000 (non-root) and have
a healthcheck based on the gRPC health service.

## Extending

- **New analysis language**: add an entry to `analysis.LANGUAGES` in
  `analysis/languages.py` (Whisper code, espeak voice, fillers, function
  words). Check the phoneme diff on real recordings; `LOOSE` and `SPLIT`
  (`analysis/pronunciation.py`) were tuned for English.
- **New TTS voice or language**: add it to `tts.VOICES`. Kokoro's non-English
  pipelines need extra packages; add them to `requirements.txt`.
- **New operation**: proto first, then `make proto`, then the engine (plain
  Python), then the `VoiceService` method and its result dataclasses (named
  like the proto), then each frontend: the servicer method and its proto
  conversion, the RunPod operation (`runpod_handler.OPERATIONS`), the CLI
  command; then tests with fake engines (`tests/fakes.py`).

## Conventions

- Keep engines free of I/O and gRPC; keep the frontends thin: defaults,
  validation and shaping results belong in the service.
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
- Log with `logging`, never `print`, in server code. Logs are JSON lines
  (`utils/logs.py`), on stdout, or stderr for the commands whose stdout is
  their result (`voices`, `say`, `analyze`). Put values worth filtering on in
  `extra=` fields, which become keys of the line.
- Tests must not download models: fake engines by overriding `_generate` /
  `_run`, as `tests/fakes.py` does, and fake `download.fetch`. Engines take an
  instance from their pools inside those methods, so fakes never load one.
- Don't commit generated code (`src/voice/`) or model files.
- Small, meaningful commits: each does one thing, can be described by a
  short imperative subject line, and leaves the project working (tests and
  `make lint` pass at every commit). Split unrelated changes into separate
  commits.
