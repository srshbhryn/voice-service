import logging

import pytest


@pytest.fixture(autouse=True)
def restore_root_logger():
    """Undo the logging setup of CLI commands a test runs."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
