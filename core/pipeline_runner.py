"""
Pipeline Runner — AutoEDA Pro
Main entry point that wires together all components.
"""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

from core.config_loader import load_config
from core.llm_client import GroqClient
from core.logger import get_logger
from core.state import PipelineState
from agents.orchestrator import OrchestratorAgent
from tools.data_loader import load_dataset, detect_target_column_hint
from tools.report_generator import ReportGenerator

logger = get_logger("PipelineRunner")


class AutoEDAPipeline:
    """
    Main interface for AutoEDA Pro.
    Usage:
        pipeline = AutoEDAPipeline()
        result = pipeline.run(file_bytes=data, file_name="data.csv")
    """

    def __init__(self, config_path: Optional[str] = None):
        self.config = load_config(config_path)
        self._ensure_dirs()
        self.llm = GroqClient(
            api_key=self.config.get("llm", {}).get("api_key") or os.getenv("GROQ_API_KEY", ""),
            model=self.config["llm"]["model"],
            fallback_model=self.config["llm"]["fallback_model"],
            temperature=self.config["llm"]["temperature"],
            max_tokens=self.config["llm"]["max_tokens"],
            timeout=self.config["llm"]["timeout"],
        )

    def run(
        self,
        file_bytes: Optional[bytes] = None,
        file_path: Optional[str] = None,
        file_name: str = "dataset.csv",
        target_column: Optional[str] = None,
        natural_language_query: Optional[str] = None,
    ) -> Dict[str, Any]:
        start = time.time()
        state = PipelineState()
        state.config = self.config
        state.file_name = file_name
        state.natural_language_query = natural_language_query

        logger.info(f"[{state.run_id}] Pipeline started for: {file_name}")

        # Load dataset
        try:
            source: Union[bytes, str]
            if file_bytes is not None:
                source = file_bytes
            elif file_path is not None:
                source = file_path
                state.file_path = file_path
            else:
                raise ValueError("Must provide file_bytes or file_path")

            chunk_size = self.config["pipeline"]["chunk_size"]
            df, fn, fmt = load_dataset(source, file_name, chunk_size=chunk_size)
            state.file_format = fmt
            state.set_dataset("raw_v1", df)

            # Set target column
            if target_column and target_column in df.columns:
                state.target_column = target_column
            else:
                hint = detect_target_column_hint(df, file_name)
                if hint:
                    state.target_column = hint
                    logger.info(f"Auto-detected target column: {hint}")

        except Exception as e:
            logger.error(f"Dataset loading failed: {e}")
            return {"error": str(e), "status": "failed"}

        # Run orchestrator
        orchestrator = OrchestratorAgent(state=state, llm=self.llm, config=self.config)
        result = orchestrator.run()

        # Generate reports
        duration = time.time() - start
        report_gen = ReportGenerator(state, self.config, duration=duration)
        report_paths = report_gen.generate_all()
        result["report_paths"] = report_paths
        result["duration_seconds"] = round(duration, 2)

        logger.info(
            f"[{state.run_id}] Pipeline complete in {round(duration,2)}s | "
            f"Status: {state.status.value}"
        )
        return result

    def _ensure_dirs(self) -> None:
        out = self.config.get("output", {})
        for key in ["data_dir", "reports_dir", "artifacts_dir", "logs_dir"]:
            Path(out.get(key, key.replace("_dir", ""))).mkdir(parents=True, exist_ok=True)
        Path(out.get("artifacts_dir", "artifacts") + "/plots").mkdir(parents=True, exist_ok=True)
