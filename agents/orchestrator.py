"""
Orchestrator Agent — AutoEDA Pro
ReAct-style reasoning: Think → Act → Observe → Iterate.
Controls which agents run, handles failures, manages the full pipeline.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from agents.base_agent import BaseAgent
from agents.profiling_agent import DataProfilingAgent
from agents.cleaning_agent import DataCleaningAgent
from agents.analysis_agent import AdvancedAnalysisAgent
from agents.visualization_agent import VisualizationAgent
from agents.validation_agent import ValidationAgent
from core.logger import AgentLogger
from core.llm_client import GroqClient
from core.state import AgentStatus, PipelineState, PipelineStatus


ORCHESTRATOR_SYSTEM = """You are an AI pipeline orchestrator for AutoEDA Pro.
Given the current state of a data analysis pipeline, decide what actions to take.
You must return JSON with:
- "next_action": one of ["run_agent", "retry_agent", "skip_agent", "terminate", "complete"]
- "agent": the agent to act on (if applicable)
- "reasoning": your thought process
- "confidence": 0-1 score
"""


class OrchestratorAgent:
    """
    The brain of AutoEDA Pro.
    Uses ReAct-style reasoning to decide agent execution order and handle failures.
    """

    name = "OrchestratorAgent"

    AGENT_ORDER = [
        "DataProfilingAgent",
        "DataCleaningAgent",
        "ValidationAgent",
        "AdvancedAnalysisAgent",
        "VisualizationAgent",
    ]

    def __init__(self, state: PipelineState, llm: GroqClient, config: Dict[str, Any]):
        self.state = state
        self.llm = llm
        self.config = config
        self.logger = AgentLogger(
            self.name,
            run_id=state.run_id,
            log_dir=config.get("output", {}).get("logs_dir", "logs"),
        )
        self._agent_map = {
            "DataProfilingAgent": DataProfilingAgent,
            "DataCleaningAgent": DataCleaningAgent,
            "ValidationAgent": ValidationAgent,
            "AdvancedAnalysisAgent": AdvancedAnalysisAgent,
            "VisualizationAgent": VisualizationAgent,
        }
        self._max_retries = config.get("pipeline", {}).get("max_retries", 3)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        start = time.time()
        self.logger.info("Orchestrator starting pipeline", data={"run_id": self.state.run_id})
        self.state.status = PipelineStatus.RUNNING
        self.state.execution_plan = list(self.AGENT_ORDER)

        # ReAct loop
        completed_agents: List[str] = []
        for agent_name in self.AGENT_ORDER:
            # Think: should we run this agent?
            decision = self._think(agent_name, completed_agents)
            self.logger.info(
                f"[ReAct] Decision for {agent_name}",
                data={"decision": decision},
            )

            if decision["next_action"] == "skip_agent":
                self.logger.info(f"Skipping {agent_name}: {decision['reasoning']}")
                continue

            if decision["next_action"] == "terminate":
                self.logger.error(f"Terminating pipeline: {decision['reasoning']}")
                self.state.status = PipelineStatus.FAILED
                break

            # Act: run the agent
            success = self._act(agent_name)

            # Observe: check result
            observation = self._observe(agent_name)
            self.logger.info(f"[ReAct] Observation for {agent_name}", data={"observation": observation})

            if success:
                completed_agents.append(agent_name)
            else:
                # Decide whether to retry
                if observation.get("should_retry") and self.state.retry_counts.get(agent_name, 0) < self._max_retries:
                    self.logger.info(f"Retrying {agent_name}")
                    self.state.retry_counts[agent_name] = self.state.retry_counts.get(agent_name, 0) + 1
                    success = self._act(agent_name)
                    if not success:
                        self.logger.error(f"{agent_name} failed after retry — continuing pipeline")
                else:
                    self.logger.error(f"{agent_name} failed — continuing with partial results")

        # Finalize
        self._finalize(completed_agents)
        duration = time.time() - start
        self.logger.info(
            "Pipeline complete",
            data={"duration_s": round(duration, 2), "agents_completed": len(completed_agents)},
        )
        return self._build_final_output(completed_agents, duration)

    # ------------------------------------------------------------------
    # ReAct: Think
    # ------------------------------------------------------------------

    def _think(self, agent_name: str, completed: List[str]) -> Dict[str, Any]:
        """LLM decides whether to run, skip, or terminate."""
        state_summary = {
            "current_agent": agent_name,
            "completed_agents": completed,
            "dataset_loaded": self.state.get_raw() is not None,
            "data_quality_score": self.state.data_quality_score,
            "errors_so_far": self.state.errors,
            "target_column": self.state.target_column,
            "agent_results": {
                k: v.status.value for k, v in self.state.agent_results.items()
            },
        }

        # Fast-track: if no LLM available, use deterministic logic
        if not self.llm.api_key:
            return self._deterministic_think(agent_name, completed)

        prompt = f"""Pipeline state:
{json.dumps(state_summary, indent=2)}

Decide what to do for agent: {agent_name}
Options: run_agent, skip_agent, terminate
Return JSON: {{"next_action": ..., "agent": "{agent_name}", "reasoning": ..., "confidence": ...}}
"""
        try:
            result = self.llm.complete_json(
                [{"role": "user", "content": prompt}],
                system_prompt=ORCHESTRATOR_SYSTEM,
            )
            if "next_action" in result:
                return result
        except Exception as e:
            self.logger.warning(f"LLM think failed: {e}")

        return self._deterministic_think(agent_name, completed)

    def _deterministic_think(self, agent_name: str, completed: List[str]) -> Dict[str, Any]:
        """Rule-based fallback for when LLM is unavailable."""
        # Always need profiling first
        if agent_name == "DataProfilingAgent":
            if self.state.get_raw() is None:
                return {"next_action": "terminate", "agent": agent_name,
                        "reasoning": "No dataset loaded", "confidence": 1.0}
            return {"next_action": "run_agent", "agent": agent_name,
                    "reasoning": "Profiling is first step", "confidence": 1.0}

        # Cleaning requires profiling
        if agent_name == "DataCleaningAgent":
            if "DataProfilingAgent" not in completed:
                return {"next_action": "skip_agent", "agent": agent_name,
                        "reasoning": "Profiling failed — skipping cleaning", "confidence": 0.9}

        # Validation requires cleaning
        if agent_name == "ValidationAgent":
            if "DataCleaningAgent" not in completed:
                return {"next_action": "skip_agent", "agent": agent_name,
                        "reasoning": "Cleaning failed — skipping validation", "confidence": 0.9}

        # Skip analysis/viz if no agents succeeded at all
        if agent_name in ("AdvancedAnalysisAgent", "VisualizationAgent"):
            if not completed:
                return {"next_action": "skip_agent", "agent": agent_name,
                        "reasoning": "No prior agents succeeded", "confidence": 0.8}

        return {"next_action": "run_agent", "agent": agent_name,
                "reasoning": "Standard pipeline progression", "confidence": 0.9}

    # ------------------------------------------------------------------
    # ReAct: Act
    # ------------------------------------------------------------------

    def _act(self, agent_name: str) -> bool:
        AgentClass = self._agent_map.get(agent_name)
        if AgentClass is None:
            self.logger.error(f"Unknown agent: {agent_name}")
            return False

        self.state.current_agent = agent_name
        agent_instance = AgentClass(
            state=self.state,
            llm=self.llm,
            config=self.config,
            max_retries=self._max_retries,
        )
        result = agent_instance.run()
        return result.status == AgentStatus.COMPLETED

    # ------------------------------------------------------------------
    # ReAct: Observe
    # ------------------------------------------------------------------

    def _observe(self, agent_name: str) -> Dict[str, Any]:
        result = self.state.agent_results.get(agent_name)
        if result is None:
            return {"success": False, "should_retry": True}

        obs = {
            "success": result.status == AgentStatus.COMPLETED,
            "duration": result.duration_seconds,
            "errors": result.errors,
            "should_retry": (
                result.status == AgentStatus.FAILED
                and result.retry_count < self._max_retries
                and not any("CRITICAL" in e for e in result.errors)
            ),
        }

        # Agent-specific observations
        if agent_name == "ValidationAgent":
            vr = self.state.validation_report
            obs["quality_improved"] = vr.get("quality_scores", {}).get("improved", True)
            obs["flags"] = vr.get("flags", [])
        elif agent_name == "DataProfilingAgent":
            obs["quality_score"] = self.state.data_quality_score
            obs["target_found"] = self.state.target_column is not None

        return obs

    # ------------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------------

    def _finalize(self, completed: List[str]) -> None:
        # Save cleaned dataset
        cleaned_df = self.state.get_cleaned()
        if cleaned_df is not None:
            data_dir = Path(self.config.get("output", {}).get("data_dir", "data"))
            data_dir.mkdir(parents=True, exist_ok=True)
            out_path = data_dir / "cleaned_v1.csv"
            cleaned_df.to_csv(out_path, index=False)
            self.logger.info(f"Cleaned dataset saved: {out_path}")

        # Save insights JSON
        if self.state.insights:
            reports_dir = Path(self.config.get("output", {}).get("reports_dir", "reports"))
            reports_dir.mkdir(parents=True, exist_ok=True)
            # Remove non-serializable parts
            safe_insights = self._make_serializable(self.state.insights)
            with open(reports_dir / "insights.json", "w", encoding="utf-8") as f:
                json.dump(safe_insights, f, indent=2, ensure_ascii=False)

        # Determine final status
        if len(completed) == len(self.AGENT_ORDER):
            self.state.status = PipelineStatus.COMPLETED
        elif len(completed) > 0:
            self.state.status = PipelineStatus.PARTIAL
        else:
            self.state.status = PipelineStatus.FAILED

    # ------------------------------------------------------------------
    # Final output builder
    # ------------------------------------------------------------------

    def _build_final_output(self, completed: List[str], duration: float) -> Dict[str, Any]:
        return {
            "run_id": self.state.run_id,
            "status": self.state.status.value,
            "duration_seconds": round(duration, 2),
            "agents_completed": completed,
            "summary": self.state.to_summary_dict(),
            "schema": self.state.schema_json,
            "insights": self._make_serializable(self.state.insights),
            "validation": self.state.validation_report,
            "plot_paths": self.state.plot_paths,
            "transformation_log": [
                {
                    "step": t.step,
                    "agent": t.agent,
                    "description": t.description,
                    "rows_before": t.rows_before,
                    "rows_after": t.rows_after,
                }
                for t in self.state.transformation_log
            ],
        }

    @staticmethod
    def _make_serializable(obj: Any) -> Any:
        """Recursively make an object JSON-serializable."""
        import math
        if isinstance(obj, dict):
            return {k: OrchestratorAgent._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [OrchestratorAgent._make_serializable(v) for v in obj]
        elif isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return None
            return round(obj, 6)
        elif isinstance(obj, (pd.DataFrame, pd.Series)):
            return None  # Don't serialize large objects
        elif hasattr(obj, "tolist"):
            return obj.tolist()
        elif hasattr(obj, "item"):
            return obj.item()
        return obj