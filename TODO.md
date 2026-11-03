# TODO

## Requests waiting for a model instance can starve the worker pool

A request waiting for a busy model still holds a worker thread. With 4
workers and one speech-to-text instance, if 4 `Analyze` requests arrive
together, one runs and three sit idle waiting, which uses up the whole pool. Health checks and `ListVoices` then wait behind
them. A long analysis could cause the Docker healthcheck to time out.

If that becomes a problem, there are two fixes:

- Raise `--workers` above the number of slow requests you expect to have in
  flight at once (and above the model instances in all, see `--*-instances`).
- Set `maximum_concurrent_rpcs` on `grpc.server` (in `grpc_server.py`) so clients
  get an immediate `RESOURCE_EXHAUSTED` error instead of piling up in the
  queue.
