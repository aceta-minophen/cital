import logging
import os
from typing import Optional

import logging.handlers

DEFAULT_FORMAT = "%(asctime)s %(filename)s:%(lineno)d %(levelname)s: %(message)s"
DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


def _ensure_dir_for_file(path: str) -> None:
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def _has_handler_for_file(logger: logging.Logger, filename: str) -> bool:
    for h in logger.handlers:
        if isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None) == os.path.abspath(filename):
            return True
    return False


def get_logger(
    name: Optional[str] = None,
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    fmt: str = DEFAULT_FORMAT,
    datefmt: str = DEFAULT_DATEFMT,
    use_rotating_file: bool = True,
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5,
) -> logging.Logger:
    """
    Create or return a configured logger.

    Logs include timestamp and the calling filename (and line number).

    Args:
        name: logger name (pass __name__ from caller). Defaults to "app" if None.
        level: logging level.
        log_file: optional path to a file to write logs.
        fmt: log message format (defaults to include asctime and filename).
        datefmt: timestamp format.
        use_rotating_file: if True and log_file is provided, use RotatingFileHandler.
        max_bytes: rotation size in bytes.
        backup_count: number of rotated files to keep.

    Returns:
        Configured logging.Logger instance.
    """
    logger_name = name or "app"
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False  # avoid double logging if root logger configured elsewhere

    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)

    # Add a stream handler if none exists
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    # Add file handler if requested and not already added for that file
    if log_file:
        _ensure_dir_for_file(log_file)
        if not _has_handler_for_file(logger, log_file):
            if use_rotating_file:
                fh = logging.handlers.RotatingFileHandler(
                    log_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
                )
            else:
                fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setLevel(level)
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    return logger


# Convenience module-level logger (caller may replace or call get_logger(__name__) instead)
logger = get_logger(__name__)