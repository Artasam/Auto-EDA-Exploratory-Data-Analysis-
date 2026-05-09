"""
Structured Logging for AutoEDA Pro.
Outputs JSON logs for observability / production use.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_obj: Dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "run_id"):
            log_obj["run_id"] = record.run_id
        if hasattr(record, "agent"):
            log_obj["agent"] = record.agent
        if hasattr(record, "extra_data"):
            log_obj["data"] = record.extra_data
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_obj)


def get_logger(
    name: str,
    run_id: Optional[str] = None,
    log_dir: str = "logs",
    level: int = logging.INFO,
) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = JsonFormatter()

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_file = Path(log_dir) / "pipeline.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


class AgentLogger:
    """Thin wrapper that binds agent name + run_id to every log call."""

    def __init__(self, agent_name: str, run_id: str = "", log_dir: str = "logs"):
        self._logger = get_logger(agent_name, run_id=run_id, log_dir=log_dir)
        self._run_id = run_id
        self._agent = agent_name

    def _emit(self, level: int, msg: str, data: Optional[Dict] = None) -> None:
        extra: Dict[str, Any] = {"run_id": self._run_id, "agent": self._agent}
        if data:
            extra["extra_data"] = data
        self._logger.log(level, msg, extra=extra)

    def info(self, msg: str, data: Optional[Dict] = None) -> None:
        self._emit(logging.INFO, msg, data)

    def warning(self, msg: str, data: Optional[Dict] = None) -> None:
        self._emit(logging.WARNING, msg, data)

    def error(self, msg: str, data: Optional[Dict] = None) -> None:
        self._emit(logging.ERROR, msg, data)

    def debug(self, msg: str, data: Optional[Dict] = None) -> None:
        self._emit(logging.DEBUG, msg, data)

    def exception(self, msg: str) -> None:
        self._logger.exception(msg, extra={"run_id": self._run_id, "agent": self._agent})