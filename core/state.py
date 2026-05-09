"""
Core State Management — Shared Memory for AutoEDA Pro Pipeline
Central data store that all agents read from and write to.
"""

from __future__ import annotations

import copy
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import pandas as pd


class PipelineStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PARTIAL = "partial"


class AgentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class ColumnProfile:
    name: str
    dtype_raw: str
    dtype_inferred: str
    missing_count: int
    missing_pct: float
    unique_count: int
    cardinality: str          # low / medium / high
    is_numeric: bool
    is_categorical: bool
    is_datetime: bool
    is_text: bool
    is_id_like: bool
    stats: Dict[str, Any] = field(default_factory=dict)
    issues: List[str] = field(default_factory=list)
    quality_score: float = 1.0


@dataclass
class DataLineageEntry:
    step: str
    agent: str
    description: str
    columns_affected: List[str]
    rows_before: int
    rows_after: int
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    agent_name: str
    status: AgentStatus
    duration_seconds: float
    output: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    retry_count: int = 0


class PipelineState:
    """
    Central shared memory / state for the entire AutoEDA pipeline.
    All agents receive a reference to this object.
    """

    def __init__(self, run_id: Optional[str] = None):
        self.run_id: str = run_id or str(uuid.uuid4())[:8]
        self.status: PipelineStatus = PipelineStatus.PENDING
        self.created_at: float = time.time()
        self.updated_at: float = time.time()

        # ---------- Dataset versions ----------
        self.datasets: Dict[str, pd.DataFrame] = {}
        self.active_dataset_key: str = "raw_v1"
        self.file_path: Optional[str] = None
        self.file_name: Optional[str] = None
        self.file_format: Optional[str] = None

        # ---------- Profiling outputs ----------
        self.column_profiles: Dict[str, ColumnProfile] = {}
        self.schema_json: Dict[str, Any] = {}
        self.data_quality_score: float = 0.0
        self.target_column: Optional[str] = None
        self.datetime_columns: List[str] = []
        self.id_columns: List[str] = []

        # ---------- Cleaning outputs ----------
        self.transformation_log: List[DataLineageEntry] = []
        self.cleaning_strategies: Dict[str, Any] = {}
        self.cleaning_recipe: Dict[str, Any] = {}
        self.outlier_indices: Dict[str, List[int]] = {}
        self.imputation_map: Dict[str, str] = {}
        self.encoding_map: Dict[str, str] = {}

        # ---------- Analysis outputs ----------
        self.insights: Dict[str, Any] = {}
        self.correlation_matrices: Dict[str, Any] = {}
        self.feature_importances: Dict[str, float] = {}
        self.vif_scores: Dict[str, float] = {}
        self.skewness_report: Dict[str, float] = {}
        self.class_imbalance_report: Dict[str, Any] = {}
        self.baseline_model_report: Dict[str, Any] = {}

        # ---------- Visualization outputs ----------
        self.plot_paths: List[str] = []
        self.plot_metadata: List[Dict[str, Any]] = []

        # ---------- Validation outputs ----------
        self.validation_report: Dict[str, Any] = {}
        self.quality_improved: bool = False

        # ---------- Agent results ----------
        self.agent_results: Dict[str, AgentResult] = {}

        # ---------- Orchestrator ----------
        self.execution_plan: List[str] = []
        self.current_agent: Optional[str] = None
        self.retry_counts: Dict[str, int] = {}
        self.errors: List[str] = []
        self.warnings: List[str] = []

        # ---------- Config ----------
        self.config: Dict[str, Any] = {}
        self.natural_language_query: Optional[str] = None

    # ------------------------------------------------------------------
    # Dataset helpers
    # ------------------------------------------------------------------

    def set_dataset(self, key: str, df: pd.DataFrame) -> None:
        self.datasets[key] = df.copy()
        self.active_dataset_key = key
        self.updated_at = time.time()

    def get_dataset(self, key: Optional[str] = None) -> Optional[pd.DataFrame]:
        k = key or self.active_dataset_key
        return self.datasets.get(k)

    def get_raw(self) -> Optional[pd.DataFrame]:
        return self.datasets.get("raw_v1")

    def get_cleaned(self) -> Optional[pd.DataFrame]:
        keys = [k for k in self.datasets if "cleaned" in k]
        if not keys:
            return self.get_raw()
        latest = sorted(keys)[-1]
        return self.datasets[latest]

    def snapshot_dataset(self, label: str, df: pd.DataFrame) -> str:
        """Save a versioned snapshot; returns the key."""
        existing = [k for k in self.datasets if k.startswith(label)]
        version = len(existing) + 1
        key = f"{label}_v{version}"
        self.set_dataset(key, df)
        return key

    # ------------------------------------------------------------------
    # Lineage helpers
    # ------------------------------------------------------------------

    def log_transformation(
        self,
        step: str,
        agent: str,
        description: str,
        columns_affected: List[str],
        df_before: pd.DataFrame,
        df_after: pd.DataFrame,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        entry = DataLineageEntry(
            step=step,
            agent=agent,
            description=description,
            columns_affected=columns_affected,
            rows_before=len(df_before),
            rows_after=len(df_after),
            metadata=metadata or {},
        )
        self.transformation_log.append(entry)
        self.updated_at = time.time()

    # ------------------------------------------------------------------
    # Agent result helpers
    # ------------------------------------------------------------------

    def record_agent_result(self, result: AgentResult) -> None:
        self.agent_results[result.agent_name] = result
        self.updated_at = time.time()

    def agent_succeeded(self, agent_name: str) -> bool:
        r = self.agent_results.get(agent_name)
        return r is not None and r.status == AgentStatus.COMPLETED

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def to_summary_dict(self) -> Dict[str, Any]:
        raw_df = self.get_raw()
        cleaned_df = self.get_cleaned()
        return {
            "run_id": self.run_id,
            "status": self.status.value,
            "file": self.file_name,
            "raw_shape": list(raw_df.shape) if raw_df is not None else None,
            "cleaned_shape": list(cleaned_df.shape) if cleaned_df is not None else None,
            "data_quality_score": round(self.data_quality_score, 3),
            "quality_improved": self.quality_improved,
            "agents_run": list(self.agent_results.keys()),
            "total_transformations": len(self.transformation_log),
            "plots_generated": len(self.plot_paths),
            "target_column": self.target_column,
            "errors": self.errors,
            "warnings": self.warnings,
        }
