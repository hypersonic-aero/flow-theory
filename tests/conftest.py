"""Shared fixtures for the flow-theory tests."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest


# --------------------------------------------------
# logger state
# --------------------------------------------------
@pytest.fixture(autouse=True)
def restore_flow_theory_logger() -> Iterator[None]:
    """Undo the logger setup of a CLI call, so that no test depends on the order.

    The CLI callback adds a handler to the "flow-theory" logger and switches
    propagation off, which hides later records from caplog.
    """

    # keep the state before the test
    logger = logging.getLogger("flow-theory")
    level, propagate, handlers = logger.level, logger.propagate, logger.handlers[:]

    yield

    # restore it after the test
    logger.setLevel(level)
    logger.propagate = propagate
    logger.handlers[:] = handlers
