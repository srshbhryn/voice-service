"""Logs as JSON, one object per line.

Each line has `time` (UTC, ISO 8601), `level`, `logger` and `message`, plus
any fields passed with `extra=` and, for a logged exception, `exception`:

    log.info("call done", extra={"duration_ms": 12})
    {"time": "…", "level": "INFO", …, "message": "call done",
     "duration_ms": 12}
"""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any, TextIO

# The attributes every LogRecord has; anything else came from `extra=`.
STANDARD_FIELDS = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__,
) | {"message", "asctime"}

# Libraries that log too much at INFO: Hugging Face's HTTP clients log every
# request.
NOISY_LOGGERS = ("httpx", "httpx2", "huggingface_hub")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds",
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in STANDARD_FIELDS:
                entry[key] = value
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            entry["stack"] = self.formatStack(record.stack_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


class ConsoleHandler(logging.StreamHandler):
    """Writes to sys.stdout or sys.stderr, whatever they are at the time.

    Looking the stream up on each write follows redirections made after
    logging was set up (pytest's capture, for one).
    """

    def __init__(self, stdout: bool) -> None:
        self.stdout = stdout
        super().__init__()

    @property
    def stream(self) -> TextIO:
        return sys.stdout if self.stdout else sys.stderr

    @stream.setter
    def stream(self, _value: TextIO) -> None:
        pass


def set_up(level: str, stdout: bool = True) -> None:
    """Log JSON at `level` and above, to stdout (or stderr if not `stdout`).

    Replaces a handler an earlier call installed, leaving others alone.
    """
    root = logging.getLogger()
    for handler in root.handlers[:]:
        if isinstance(handler, ConsoleHandler):
            root.removeHandler(handler)
    handler = ConsoleHandler(stdout)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(level.upper())
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(max(logging.WARNING, root.level))
