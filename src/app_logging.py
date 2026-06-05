from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


DEFAULT_LOG_DIR = "logs"
DEFAULT_LOG_FILE = "app.log"


def setup_logging(base_dir: str | None = None) -> logging.Logger:
    root = logging.getLogger()
    if root.handlers:
        return logging.getLogger("ai_agnt")

    base_path = Path(base_dir or os.getcwd()).resolve()
    log_dir = base_path / DEFAULT_LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / DEFAULT_LOG_FILE

    root.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    file_handler = RotatingFileHandler(
        str(log_path),
        maxBytes=2_000_000,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    logger = logging.getLogger("ai_agnt")
    logger.info("Logging initialized at %s", log_path)
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)

