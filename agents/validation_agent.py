"""
Validation Agent — AutoEDA Pro
Compares raw vs cleaned dataset and validates cleaning improved quality.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from agents.base_agent import BaseAgent

SYSTEM_PROMPT = """You are a data quality validator. Analyze before/after metrics and generate
a concise validation report highlighting improvements, regressions, and recommendations. Return JSON.
"""


class ValidationAgent(BaseAgent):
    name = "ValidationAgent"

    def _execute(self) -> Dict[str, Any]:
        raw_df = self.state.get_raw()
        cleaned_df = self.state.get_cleaned()

        if raw_df is None or cleaned_df is None:
            raise ValueError("Missing raw or cleaned dataset")

        cfg = self.config.get("agents", {}).get("validation", {})
        threshold = cfg.get("quality_degradation_threshold", 0.05)

        self.logger.info(
            "Validating cleaning",
            data={"raw_shape": list(raw_df.shape), "cleaned_shape": list(cleaned_df.shape)},
        )

        report: Dict[str, Any] = {}

        # 1. Shape comparison
        report["shape"] = {
            "raw": list(raw_df.shape),
            "cleaned": list(cleaned_df.shape),
            "rows_removed": len(raw_df) - len(cleaned_df),
            "columns_changed": len(cleaned_df.columns) - len(raw_df.columns),
        }

        # 2. Missing value comparison
        raw_missing = raw_df.isnull().sum().sum()
        cleaned_missing = cleaned_df.isnull().sum().sum()
        missing_improvement = raw_missing - cleaned_missing
        report["missing_values"] = {
            "raw_total": int(raw_missing),
            "cleaned_total": int(cleaned_missing),
            "improvement": int(missing_improvement),
            "pct_reduction": round(missing_improvement / max(raw_missing, 1) * 100, 2),
            "passed": cleaned_missing <= raw_missing,
        }

        # 3. Duplicate check
        raw_dups = raw_df.duplicated().sum()
        cleaned_dups = cleaned_df.duplicated().sum()
        report["duplicates"] = {
            "raw": int(raw_dups),
            "cleaned": int(cleaned_dups),
            "passed": cleaned_dups <= raw_dups,
        }

        # 4. Numeric column statistics comparison
        stat_comparison = self._compare_numeric_stats(raw_df, cleaned_df)
        report["numeric_stats_comparison"] = stat_comparison

        # 5. Data type improvements
        dtype_report = self._dtype_consistency(raw_df, cleaned_df)
        report["dtype_consistency"] = dtype_report

        # 6. Outlier reduction check
        outlier_report = self._outlier_reduction(raw_df, cleaned_df)
        report["outlier_reduction"] = outlier_report

        # 7. Compute quality scores before/after
        raw_quality = self._compute_quality(raw_df)
        cleaned_quality = self._compute_quality(cleaned_df)
        improvement = cleaned_quality - raw_quality
        quality_improved = improvement >= -threshold

        report["quality_scores"] = {
            "raw": round(raw_quality, 4),
            "cleaned": round(cleaned_quality, 4),
            "delta": round(improvement, 4),
            "improved": quality_improved,
        }

        # 8. Flags / Issues
        flags: List[str] = []
        if not report["missing_values"]["passed"]:
            flags.append("WARN: Missing values increased after cleaning!")
        if not report["duplicates"]["passed"]:
            flags.append("WARN: Duplicate rows increased after cleaning!")
        if not quality_improved:
            flags.append(f"CRITICAL: Data quality degraded by {abs(improvement):.3f}")
        if report["shape"]["rows_removed"] > len(raw_df) * 0.1:
            flags.append(f"WARN: >10% rows removed ({report['shape']['rows_removed']} rows)")

        report["flags"] = flags
        report["overall_passed"] = quality_improved and len([f for f in flags if "CRITICAL" in f]) == 0

        # 9. LLM validation summary
        validation_summary = self._llm_validation_summary(report)
        report["validation_summary"] = validation_summary

        # Persist to state
        self.state.validation_report = report
        self.state.quality_improved = quality_improved

        for flag in flags:
            if "CRITICAL" in flag:
                self.err(flag)
            else:
                self.warn(flag)

        self.logger.info(
            "Validation complete",
            data={
                "passed": report["overall_passed"],
                "quality_delta": round(improvement, 4),
                "flags": len(flags),
            },
        )
        return report

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compare_numeric_stats(
        self, raw: pd.DataFrame, cleaned: pd.DataFrame
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        common_num_cols = list(
            set(raw.select_dtypes(include=[np.number]).columns) &
            set(cleaned.select_dtypes(include=[np.number]).columns)
        )[:10]

        for col in common_num_cols:
            raw_series = pd.to_numeric(raw[col], errors="coerce").dropna()
            clean_series = cleaned[col].dropna()
            if len(raw_series) == 0 or len(clean_series) == 0:
                continue
            result[col] = {
                "raw_mean": round(float(raw_series.mean()), 4),
                "cleaned_mean": round(float(clean_series.mean()), 4),
                "raw_std": round(float(raw_series.std()), 4),
                "cleaned_std": round(float(clean_series.std()), 4),
                "raw_missing": int(raw[col].isna().sum()),
                "cleaned_missing": int(cleaned[col].isna().sum()),
            }
        return result

    def _dtype_consistency(
        self, raw: pd.DataFrame, cleaned: pd.DataFrame
    ) -> Dict[str, Any]:
        mixed_type_raw = []
        for col in raw.columns:
            if raw[col].dtype == object:
                sample = raw[col].dropna().head(100)
                types = set(type(v).__name__ for v in sample)
                if len(types) > 1:
                    mixed_type_raw.append(col)
        return {
            "mixed_type_columns_raw": mixed_type_raw,
            "mixed_type_count_raw": len(mixed_type_raw),
        }

    def _outlier_reduction(
        self, raw: pd.DataFrame, cleaned: pd.DataFrame
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        common_num = list(
            set(raw.select_dtypes(include=[np.number]).columns) &
            set(cleaned.select_dtypes(include=[np.number]).columns)
        )[:8]
        for col in common_num:
            r = pd.to_numeric(raw[col], errors="coerce").dropna()
            c = cleaned[col].dropna()
            if len(r) < 4 or len(c) < 4:
                continue
            # IQR outlier count
            def iqr_outliers(s: pd.Series) -> int:
                q1, q3 = s.quantile(0.25), s.quantile(0.75)
                iqr = q3 - q1
                return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())

            raw_out = iqr_outliers(r)
            clean_out = iqr_outliers(c)
            result[col] = {
                "raw_outliers": raw_out,
                "cleaned_outliers": clean_out,
                "reduced": clean_out <= raw_out,
            }
        return result

    @staticmethod
    def _compute_quality(df: pd.DataFrame) -> float:
        n_cells = df.size
        if n_cells == 0:
            return 0.0
        missing_score = 1.0 - df.isnull().sum().sum() / n_cells
        dup_score = 1.0 - df.duplicated().sum() / max(len(df), 1)
        return float((missing_score * 0.7 + dup_score * 0.3))

    def _llm_validation_summary(self, report: Dict[str, Any]) -> str:
        summary_input = {
            "missing_improvement_pct": report["missing_values"]["pct_reduction"],
            "quality_delta": report["quality_scores"]["delta"],
            "rows_removed": report["shape"]["rows_removed"],
            "flags": report["flags"],
            "overall_passed": report["overall_passed"],
        }
        prompt = f"""Generate a 3-4 sentence validation summary for this data cleaning operation:
{json.dumps(summary_input, indent=2)}

Include: what improved, any concerns, and overall recommendation. Plain text, no JSON.
"""
        try:
            return self.llm_reason(prompt, system_prompt=SYSTEM_PROMPT)
        except Exception as e:
            self.warn(f"LLM validation summary failed: {e}")
            passed = "PASSED" if report["overall_passed"] else "FAILED"
            return f"Validation {passed}. Quality delta: {report['quality_scores']['delta']:.3f}. Flags: {report['flags']}"
