"""
Base Agent — all AutoEDA agents inherit from this.
Provides: retry logic, timing, result recording, tool execution loop.
"""

from __future__ import annotations

import time
import traceback
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from core.logger import AgentLogger
from core.llm_client import GroqClient
from core.state import AgentResult, AgentStatus, PipelineState


class BaseAgent(ABC):
    name: str = "BaseAgent"

    def __init__(
        self,
        state: PipelineState,
        llm: GroqClient,
        config: Dict[str, Any],
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        self.state = state
        self.llm = llm
        self.config = config
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.logger = AgentLogger(
            self.name,
            run_id=state.run_id,
            log_dir=config.get("output", {}).get("logs_dir", "logs"),
        )
        self._errors: List[str] = []
        self._warnings: List[str] = []

    # ------------------------------------------------------------------
    # Public run — wraps _execute with retry + timing
    # ------------------------------------------------------------------

    def run(self) -> AgentResult:
        self.logger.info(f"Starting {self.name}")
        start = time.time()

        for attempt in range(1, self.max_retries + 1):
            try:
                self._errors = []
                self._warnings = []
                output = self._execute()
                duration = time.time() - start
                result = AgentResult(
                    agent_name=self.name,
                    status=AgentStatus.COMPLETED,
                    duration_seconds=round(duration, 2),
                    output=output or {},
                    errors=self._errors,
                    warnings=self._warnings,
                    retry_count=attempt - 1,
                )
                self.state.record_agent_result(result)
                self.logger.info(
                    f"{self.name} completed",
                    data={"duration_s": result.duration_seconds, "attempt": attempt},
                )
                return result

            except Exception as exc:
                tb = traceback.format_exc()
                self.logger.error(f"Attempt {attempt} failed: {exc}", data={"traceback": tb})
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * attempt)
                else:
                    duration = time.time() - start
                    result = AgentResult(
                        agent_name=self.name,
                        status=AgentStatus.FAILED,
                        duration_seconds=round(duration, 2),
                        errors=[str(exc), tb],
                        retry_count=attempt,
                    )
                    self.state.record_agent_result(result)
                    self.state.errors.append(f"{self.name}: {exc}")
                    return result

        # Should never reach here
        return AgentResult(
            agent_name=self.name,
            status=AgentStatus.FAILED,
            duration_seconds=0,
        )

    # ------------------------------------------------------------------
    # To implement
    # ------------------------------------------------------------------

    @abstractmethod
    def _execute(self) -> Dict[str, Any]:
        """Core agent logic. Must return an output dict."""

    # ------------------------------------------------------------------
    # Shared utilities
    # ------------------------------------------------------------------

    def warn(self, msg: str) -> None:
        self._warnings.append(msg)
        self.logger.warning(msg)
        self.state.warnings.append(f"{self.name}: {msg}")

    def err(self, msg: str) -> None:
        self._errors.append(msg)
        self.logger.error(msg)

    def llm_reason(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
    ) -> Any:
        """
        ReAct-style single LLM call. Returns parsed JSON if json_mode else raw string.
        """
        messages = [{"role": "user", "content": user_prompt}]
        if json_mode:
            return self.llm.complete_json(messages, system_prompt=system_prompt)
        return self.llm.complete(messages, system_prompt=system_prompt)
