"""
Config Loader — reads pipeline_config.yaml and merges with env overrides.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "pipeline_config.yaml"


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    config_path = Path(path) if path else _DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path) as f:
        config: Dict[str, Any] = yaml.safe_load(f)
    _apply_env_overrides(config)
    return config


def _apply_env_overrides(config: Dict[str, Any]) -> None:
    """Allow environment variables to override config values."""
    # LLM
    if groq_key := os.getenv("GROQ_API_KEY"):
        config.setdefault("llm", {})["api_key"] = groq_key
    if model := os.getenv("GROQ_MODEL"):
        config.setdefault("llm", {})["model"] = model
    # Pipeline
    if chunk := os.getenv("CHUNK_SIZE"):
        config.setdefault("pipeline", {})["chunk_size"] = int(chunk)
    if sample := os.getenv("SAMPLE_SIZE"):
        config.setdefault("pipeline", {})["sample_size"] = int(sample)


def get_nested(config: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur = config
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k, default)
        if cur is None:
            return default
    return cur
