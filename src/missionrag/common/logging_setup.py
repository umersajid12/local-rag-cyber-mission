"""Structured logging configuration for MissionRAG.

Every component imports `get_logger` from here so log formatting is consistent.
"""

from __future__ import annotations

import logging
import sys

_LOG_FORMAT = "%(asctime)s %(levelname)-8s [%(name)s] %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"


def configure_logging(level: int | str = logging.INFO, stream=None) -> None:
    """Set up root logger once at application startup.

    Call this from CLI entry-points or service ``main()`` functions.
    Tests that want quiet output can call ``configure_logging(logging.WARNING)``.
    """
    logging.basicConfig(
        level=level,
        format=_LOG_FORMAT,
        datefmt=_DATE_FORMAT,
        stream=stream or sys.stderr,
        force=True,
    )


def get_logger(name: str, level: int | None = None) -> logging.Logger:
    """Return a named logger.

    Parameters
    ----------
    name:
        Typically ``__name__`` of the calling module.
    level:
        Optional override; inherits root level if not given.
    """
    logger = logging.getLogger(name)
    if level is not None:
        logger.setLevel(level)
    return logger
