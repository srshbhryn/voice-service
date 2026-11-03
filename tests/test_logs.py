"""Logs as JSON lines on stdout (or stderr)."""

import json
import logging

import pytest

from voice_service import cli
from voice_service.utils import logs


def lines(text):
    return [json.loads(line) for line in text.splitlines()]


def test_logs_are_json_lines_on_stdout(capsys):
    logs.set_up("INFO")
    log = logging.getLogger("test.logs")
    log.info("took %d ms", 12, extra={"duration_ms": 12})
    log.debug("not shown")
    captured = capsys.readouterr()
    [entry] = lines(captured.out)
    assert captured.err == ""
    assert entry["level"] == "INFO"
    assert entry["logger"] == "test.logs"
    assert entry["message"] == "took 12 ms"
    assert entry["duration_ms"] == 12
    assert entry["time"].endswith("+00:00")


def test_exceptions_are_logged_with_their_traceback(capsys):
    logs.set_up("INFO")
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        logging.getLogger("test.logs").exception("failed")
    [entry] = lines(capsys.readouterr().out)
    assert entry["message"] == "failed"
    assert "RuntimeError: boom" in entry["exception"]


def test_values_json_cant_encode_are_logged_as_text(capsys):
    logs.set_up("INFO")
    logging.getLogger("test.logs").info("x", extra={"value": {1, 2}})
    logging.getLogger("test.logs").info("x", extra={"value": object()})
    entries = lines(capsys.readouterr().out)
    assert all(isinstance(e["value"], str) for e in entries)


def test_set_up_again_replaces_its_handler():
    logs.set_up("INFO")
    logs.set_up("DEBUG")
    root = logging.getLogger()
    assert sum(isinstance(h, logs.ConsoleHandler) for h in root.handlers) == 1
    assert root.level == logging.DEBUG


def test_commands_that_print_results_log_to_stderr(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["voices", "--models-dir", str(tmp_path)])
    logging.getLogger("test.logs").warning("note")
    captured = capsys.readouterr()
    assert "default_voice" in json.loads(captured.out)
    assert lines(captured.err)[0]["message"] == "note"
