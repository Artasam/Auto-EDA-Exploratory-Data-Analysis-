"""
Data Profiling Agent — AutoEDA Pro
Infers schema, detects types, scores quality, and produces structured JSON diagnostics.
"""

from __future__ import annotations

import json
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from agents.base_agent import BaseAgent
from core.state import ColumnProfile
from core.privacy import PrivacySanitizer

warnings.filterwarnings("ignore")


SYSTEM_PROMPT = """You are a senior data scientist specializing in dataset profiling.
Given column statistics and samples, you must:
1. Confirm or correct inferred data types
2. Identify data quality issues (mixed types, encoding errors, suspicious patterns)
3. Suggest the most likely semantic meaning of each column
4. Identify probable target/label columns for ML
5. Return ONLY valid JSON, no markdown, no explanation outside the JSON.
"""


class DataProfilingAgent(BaseAgent):
    name = "DataProfilingAgent"

    def _execute(self) -> Dict[str, Any]:
        df = self.state.get_dataset("raw_v1")
        if df is None:
            raise ValueError("No raw dataset found in state")

        cfg = self.config.get("agents", {}).get("profiling", {})
        cardinality_threshold = cfg.get("cardinality_threshold", 50)

        self.logger.info("Profiling dataset", data={"shape": list(df.shape)})

        mask_pii = self.config.get("privacy", {}).get("mask_pii", False)
        column_profiles: Dict[str, ColumnProfile] = {}
        diagnostics: List[Dict[str, Any]] = []

        for col in df.columns:
            profile, diag = self._profile_column(df, col, cardinality_threshold, mask_pii)
            column_profiles[col] = profile
            diagnostics.append(diag)

        # LLM reasoning pass — semantic understanding + target detection
        llm_insights = self._llm_semantic_pass(df, diagnostics)

        # Apply LLM corrections
        target_col = llm_insights.get("target_column")
        datetime_cols = llm_insights.get("datetime_columns", [])
        id_cols = llm_insights.get("id_columns", [])
        semantic_types = llm_insights.get("semantic_types", {})

        for col, profile in column_profiles.items():
            if col in datetime_cols:
                profile.is_datetime = True
                profile.dtype_inferred = "datetime"
            if col in id_cols:
                profile.is_id_like = True
            sem = semantic_types.get(col)
            if sem:
                profile.stats["semantic_type"] = sem

        # Compute overall data quality score
        quality_score = self._compute_quality_score(column_profiles, df)

        # Persist to state
        self.state.column_profiles = column_profiles
        self.state.data_quality_score = quality_score
        self.state.target_column = target_col if target_col in df.columns else None
        self.state.datetime_columns = [c for c in datetime_cols if c in df.columns]
        self.state.id_columns = [c for c in id_cols if c in df.columns]
        self.state.schema_json = {
            "columns": {c: self._profile_to_dict(p) for c, p in column_profiles.items()},
            "shape": list(df.shape),
            "quality_score": quality_score,
            "target_column": self.state.target_column,
            "datetime_columns": self.state.datetime_columns,
            "id_columns": self.state.id_columns,
            "llm_insights": llm_insights,
        }

        self.logger.info(
            "Profiling complete",
            data={"quality_score": quality_score, "target": self.state.target_column},
        )

        return {"schema": self.state.schema_json}

    # ------------------------------------------------------------------
    # Column-level profiling
    # ------------------------------------------------------------------

    def _profile_column(
        self, df: pd.DataFrame, col: str, cardinality_threshold: int, mask_pii: bool = False
    ) -> Tuple[ColumnProfile, Dict[str, Any]]:
        series = df[col]
        n = len(series)
        missing = int(series.isna().sum())
        missing_pct = missing / n if n > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))

        # ---- Type inference ----
        dtype_raw = str(series.dtype)
        is_numeric, is_cat, is_dt, is_text, is_id = False, False, False, False, False

        if pd.api.types.is_numeric_dtype(series):
            is_numeric = True
            dtype_inferred = "float" if series.dtype == float else "integer"
        elif pd.api.types.is_datetime64_any_dtype(series):
            is_dt = True
            dtype_inferred = "datetime"
        else:
            # Try numeric conversion
            non_null = series.dropna().astype(str)
            numeric_ratio = non_null.apply(self._is_numeric_str).mean() if len(non_null) else 0
            dt_ratio = self._detect_datetime_ratio(non_null)

            if numeric_ratio > 0.85:
                is_numeric = True
                dtype_inferred = "numeric_string"
            elif dt_ratio > 0.7:
                is_dt = True
                dtype_inferred = "datetime_string"
            elif unique_count / max(n, 1) < 0.05 and unique_count <= cardinality_threshold:
                is_cat = True
                dtype_inferred = "categorical"
            elif unique_count > cardinality_threshold and non_null.str.len().mean() > 20:
                is_text = True
                dtype_inferred = "text"
            else:
                is_cat = True
                dtype_inferred = "categorical_high_card"

        # ID-like detection
        if is_numeric and unique_count == n:
            is_id = True
        elif not is_numeric and unique_count > 0.9 * n and n > 100:
            is_id = True

        # Cardinality label
        ratio = unique_count / max(n, 1)
        if unique_count <= 10:
            cardinality = "low"
        elif unique_count <= cardinality_threshold:
            cardinality = "medium"
        else:
            cardinality = "high"

        # Statistics
        stats: Dict[str, Any] = {"unique_count": unique_count}
        issues: List[str] = []

        if is_numeric:
            valid = pd.to_numeric(series, errors="coerce").dropna()
            if len(valid):
                stats.update({
                    "mean": round(float(valid.mean()), 4),
                    "std": round(float(valid.std()), 4),
                    "min": round(float(valid.min()), 4),
                    "max": round(float(valid.max()), 4),
                    "median": round(float(valid.median()), 4),
                    "skewness": round(float(valid.skew()), 4),
                    "kurtosis": round(float(valid.kurtosis()), 4),
                    "q1": round(float(valid.quantile(0.25)), 4),
                    "q3": round(float(valid.quantile(0.75)), 4),
                })
                # Outlier estimate (IQR)
                q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
                iqr = q3 - q1
                outliers = ((valid < q1 - 1.5 * iqr) | (valid > q3 + 1.5 * iqr)).sum()
                stats["estimated_outliers"] = int(outliers)
                if outliers / max(len(valid), 1) > 0.05:
                    issues.append(f"High outlier rate: {outliers} ({outliers/len(valid)*100:.1f}%)")
        elif is_cat:
            vc = series.value_counts(dropna=True).head(10)
            stats["top_values"] = vc.to_dict()
            stats["entropy"] = round(float(self._entropy(series)), 4)
            
        if is_text:
            non_null = series.dropna().astype(str)
            if len(non_null):
                stats["avg_word_count"] = round(float(non_null.str.split().str.len().mean()), 2)
                stats["avg_char_length"] = round(float(non_null.str.len().mean()), 2)

        if missing_pct > 0.3:
            issues.append(f"High missing rate: {missing_pct*100:.1f}%")
        if missing_pct > 0:
            issues.append(f"{missing} missing values ({missing_pct*100:.1f}%)")
        if dtype_raw == "object" and is_numeric:
            issues.append("Numeric values stored as strings")
        if is_id:
            issues.append("Column appears to be an ID — consider dropping before ML")

        # Quality score per column (0-1)
        score = 1.0
        score -= missing_pct * 0.4
        if is_id:
            score -= 0.1
        if dtype_raw == "object" and is_numeric:
            score -= 0.1
        score = max(0.0, score)

        profile = ColumnProfile(
            name=col,
            dtype_raw=dtype_raw,
            dtype_inferred=dtype_inferred,
            missing_count=missing,
            missing_pct=round(missing_pct, 4),
            unique_count=unique_count,
            cardinality=cardinality,
            is_numeric=is_numeric,
            is_categorical=is_cat,
            is_datetime=is_dt,
            is_text=is_text,
            is_id_like=is_id,
            stats=stats,
            issues=issues,
            quality_score=round(score, 3),
        )

        diag: Dict[str, Any] = {
            "column": col,
            "dtype_inferred": dtype_inferred,
            "missing_pct": round(missing_pct, 3),
            "unique_count": unique_count,
            "cardinality": cardinality,
            "sample_values": series.dropna().astype(str).head(5).tolist(),
            "issues": issues,
        }
        if mask_pii:
            diag["sample_values"] = PrivacySanitizer.sanitize_list(diag["sample_values"])
            
        return profile, diag

    # ------------------------------------------------------------------
    # LLM semantic pass
    # ------------------------------------------------------------------

    def _llm_semantic_pass(
        self, df: pd.DataFrame, diagnostics: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        batch_size = 30
        all_insights = {
            "target_column": None,
            "datetime_columns": [],
            "id_columns": [],
            "semantic_types": {},
            "data_summary": ""
        }
        
        for i in range(0, len(diagnostics), batch_size):
            batch_diag = diagnostics[i:i+batch_size]
            summary = {
                "shape": list(df.shape),
                "columns_diagnostics": batch_diag,
            }
            prompt = f"""Analyze this dataset profile and return JSON with:
- "target_column": the most likely ML target column (or null)
- "datetime_columns": list of columns that represent dates/times  
- "id_columns": list of ID/key columns that should be dropped before ML
- "semantic_types": dict mapping column names to semantic meaning (e.g. "age", "price", "customer_name", "nlp_text")
- "data_summary": 2-3 sentence plain-English description of the dataset

Dataset Profile:
{json.dumps(summary, indent=2)[:3500]}
"""
            try:
                result = self.llm_reason(prompt, system_prompt=SYSTEM_PROMPT, json_mode=True)
                if isinstance(result, dict):
                    if result.get("target_column") and not all_insights["target_column"]:
                        all_insights["target_column"] = result.get("target_column")
                    all_insights["datetime_columns"].extend(result.get("datetime_columns", []))
                    all_insights["id_columns"].extend(result.get("id_columns", []))
                    all_insights["semantic_types"].update(result.get("semantic_types", {}))
                    if result.get("data_summary"):
                        all_insights["data_summary"] += " " + result.get("data_summary")
            except Exception as e:
                self.warn(f"LLM semantic pass failed for batch: {e}")
                
        all_insights["data_summary"] = all_insights["data_summary"].strip()
        return all_insights

    # ------------------------------------------------------------------
    # Quality score
    # ------------------------------------------------------------------

    def _compute_quality_score(
        self, profiles: Dict[str, ColumnProfile], df: pd.DataFrame
    ) -> float:
        if not profiles:
            return 0.0
        col_scores = [p.quality_score for p in profiles.values()]
        base = np.mean(col_scores)

        # Penalize for duplicate rows
        dup_ratio = df.duplicated().sum() / max(len(df), 1)
        penalty = dup_ratio * 0.2

        return round(max(0.0, float(base) - penalty), 3)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _is_numeric_str(s: str) -> bool:
        try:
            float(str(s).replace(",", "").replace("$", "").replace("%", ""))
            return True
        except ValueError:
            return False

    @staticmethod
    def _detect_datetime_ratio(series: pd.Series) -> float:
        if len(series) == 0:
            return 0.0
        patterns = [
            r"\d{4}-\d{2}-\d{2}",
            r"\d{2}/\d{2}/\d{4}",
            r"\d{2}-\d{2}-\d{4}",
            r"\d{4}/\d{2}/\d{2}",
        ]
        combined = "|".join(patterns)
        sample = series.head(200)
        return sample.str.contains(combined, regex=True, na=False).mean()

    @staticmethod
    def _entropy(series: pd.Series) -> float:
        vc = series.value_counts(normalize=True, dropna=True)
        if len(vc) == 0:
            return 0.0
        return float(-(vc * np.log2(vc + 1e-10)).sum())

    @staticmethod
    def _profile_to_dict(p: ColumnProfile) -> Dict[str, Any]:
        return {
            "dtype_raw": p.dtype_raw,
            "dtype_inferred": p.dtype_inferred,
            "missing_count": p.missing_count,
            "missing_pct": p.missing_pct,
            "unique_count": p.unique_count,
            "cardinality": p.cardinality,
            "is_numeric": p.is_numeric,
            "is_categorical": p.is_categorical,
            "is_datetime": p.is_datetime,
            "is_text": p.is_text,
            "is_id_like": p.is_id_like,
            "stats": p.stats,
            "issues": p.issues,
            "quality_score": p.quality_score,
        }
