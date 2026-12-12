"""Shared logging setup.

Convention (docs/architecture.md, section 8): library code uses ``get_logger(__name__)``,
never ``print``. Only command-line entry points call ``setup_logging``.
"""

from __future__ import annotations

import logging
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"
_HANDLER_TAG = "_svmscale_handler"


def get_logger(name: str) -> logging.Logger:
    """Logger named after the module."""
    return logging.getLogger(name)


def setup_logging(level: int | str = "INFO", log_file: str | Path | None = None) -> None:
    """Attach handlers to the root logger of the ``svmscale`` package.

    Safe to call more than once: handlers added by earlier calls are replaced.
    """
    logger = logging.getLogger("svmscale")
    logger.setLevel(level)
    logger.propagate = False

    for h in list(logger.handlers):
        if getattr(h, _HANDLER_TAG, False):
            logger.removeHandler(h)
            h.close()

    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    for h in handlers:
        h.setFormatter(formatter)
        setattr(h, _HANDLER_TAG, True)
        logger.addHandler(h)
