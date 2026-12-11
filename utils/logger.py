"""Structured logging setup — stdlib only, no third-party dependency."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

_INITIALISED = False


class _RequestIdFilter(logging.Filter):
    """Attach the current request_id to every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        from utils.request_context import get_request_id  # avoid circular import
        record.request_id = get_request_id() or "-"
        return True


def setup_logging() -> None:
    """Configure root logger. Safe to call multiple times."""
    global _INITIALISED
    if _INITIALISED:
        return

    from config.settings import settings  # delayed import to avoid cycles

    log_dir = Path(settings.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_format = (
        "%(asctime)s | %(levelname)-7s | %(name)s | req=%(request_id)s | %(message)s"
    )
    formatter = logging.Formatter(log_format, datefmt="%Y-%m-%d %H:%M:%S")

    root = logging.getLogger()
    root.setLevel(settings.log_level.upper())
    root.handlers.clear()
    root.addFilter(_RequestIdFilter())

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    console.addFilter(_RequestIdFilter())
    root.addHandler(console)

    file_handler = logging.FileHandler(log_dir / "app.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.addFilter(_RequestIdFilter())
    root.addHandler(file_handler)

    # Trim noisy libraries
    for noisy in ("pymongo", "urllib3", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _INITIALISED = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)
