"""
Intelligent Data Cleaning Agent — AutoEDA Pro
Dynamic strategy selection, versioned datasets, full data lineage tracking.
"""

from __future__ import annotations

import json
import warnings
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder

from agents.base_agent import BaseAgent
from core.state import ColumnProfile

warnings.filterwarnings("ignore")


SYSTEM_PROMPT = """You are a data cleaning expert. Given column profiles and dataset statistics,
decide the best cleaning strategy for each column. Return ONLY valid JSON.
"""


class DataCleaningAgent(BaseAgent):
    name = "DataCleaningAgent"

    def _execute(self) -> Dict[str, Any]:
        raw_df = self.state.get_dataset("raw_v1")
        if raw_df is None:
            raise ValueError("raw_v1 not found")

        cfg = self.config.get("agents", {}).get("cleaning", {})
        profiles = self.state.column_profiles

        self.logger.info("Starting intelligent cleaning", data={"shape": list(raw_df.shape)})

        df = raw_df.copy()
        transformations: List[str] = []

        # Step 1: Fix dtypes
        df, t = self._fix_dtypes(df, profiles)
        transformations.extend(t)

        # Step 2: Remove duplicate rows
        df, t = self._remove_duplicates(df)
        transformations.extend(t)

        # Step 3: Drop pure-ID columns from cleaning (keep in df but flag)
        id_cols = self.state.id_columns

        # Step 4: LLM decides cleaning strategy per column
        mode = cfg.get("mode", "deterministic")
        if mode == "deterministic":
            strategy = self._heuristic_strategy(profiles, cfg)
            self.logger.info("Using deterministic rule-based cleaning strategy.")
        else:
            strategy = self._decide_strategy_llm(df, profiles, cfg)
            
        self.state.cleaning_strategies = strategy
        self.state.cleaning_recipe = strategy

        # Step 5: Handle missing values
        df, t = self._handle_missing(df, profiles, strategy, cfg)
        transformations.extend(t)

        # Step 6: Outlier treatment
        df, t = self._handle_outliers(df, profiles, strategy, cfg)
        transformations.extend(t)

        # Step 7: Encoding
        df, t = self._encode_categoricals(df, profiles, strategy, cfg)
        transformations.extend(t)

        # Step 8: Text normalization
        df, t = self._normalize_text(df, profiles)
        transformations.extend(t)

        # Step 9: Feature casting cleanup
        df, t = self._final_type_cast(df, profiles)
        transformations.extend(t)

        # Version the cleaned dataset
        key = self.state.snapshot_dataset("cleaned", df)
        self.state.log_transformation(
            step="full_cleaning",
            agent=self.name,
            description=f"Applied {len(transformations)} cleaning steps",
            columns_affected=list(df.columns),
            df_before=raw_df,
            df_after=df,
            metadata={"steps": transformations},
        )

        # Save cleaning recipe
        artifacts_dir = Path(self.config.get("output", {}).get("artifacts_dir", "artifacts"))
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        with open(artifacts_dir / "cleaning_recipe.json", "w") as f:
            json.dump(strategy, f, indent=2)

        self.logger.info(
            "Cleaning complete",
            data={"cleaned_key": key, "shape": list(df.shape), "steps": len(transformations)},
        )
        return {"cleaned_key": key, "transformations": transformations, "strategy": strategy, "recipe_path": str(artifacts_dir / "cleaning_recipe.json")}

    # ------------------------------------------------------------------
    # Step 1: Fix dtypes
    # ------------------------------------------------------------------

    def _fix_dtypes(
        self, df: pd.DataFrame, profiles: Dict[str, ColumnProfile]
    ) -> Tuple[pd.DataFrame, List[str]]:
        t: List[str] = []
        for col, p in profiles.items():
            if col not in df.columns:
                continue
            if p.dtype_inferred == "numeric_string":
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace(",", "").str.replace("$", "").str.replace("%", ""),
                    errors="coerce",
                )
                t.append(f"[{col}] Converted numeric-string to float")
            elif p.dtype_inferred == "datetime_string":
                try:
                    df[col] = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
                    t.append(f"[{col}] Parsed as datetime")
                except Exception:
                    pass
        return df, t

    # ------------------------------------------------------------------
    # Step 2: Duplicates
    # ------------------------------------------------------------------

    def _remove_duplicates(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, List[str]]:
        n_before = len(df)
        df = df.drop_duplicates()
        removed = n_before - len(df)
        t = []
        if removed:
            t.append(f"Removed {removed} duplicate rows")
        return df, t

    # ------------------------------------------------------------------
    # Step 4: LLM strategy decision
    # ------------------------------------------------------------------

    def _decide_strategy_llm(
        self, df: pd.DataFrame, profiles: Dict[str, ColumnProfile], cfg: Dict
    ) -> Dict[str, Any]:
        """Ask LLM to decide imputation + encoding strategy per column."""
        col_summary = []
        for col, p in list(profiles.items())[:25]:
            col_summary.append({
                "column": col,
                "dtype": p.dtype_inferred,
                "missing_pct": p.missing_pct,
                "cardinality": p.cardinality,
                "unique_count": p.unique_count,
                "is_numeric": p.is_numeric,
                "is_categorical": p.is_categorical,
                "skewness": p.stats.get("skewness", 0),
                "sample": df[col].dropna().head(3).astype(str).tolist(),
            })

        prompt = f"""Given these column profiles, decide the best cleaning strategy.
For each column return:
- "imputation": one of ["mean", "median", "knn", "iterative", "mode", "constant", "drop", "none"]
- "outlier": one of ["iqr_cap", "isolation_forest", "none"]
- "encoding": one of ["onehot", "target", "label", "ordinal", "none"]
- "reasoning": brief explanation

Return JSON: {{"column_name": {{"imputation": ..., "outlier": ..., "encoding": ..., "reasoning": ...}}, ...}}

Columns:
{json.dumps(col_summary, indent=2)[:3000]}
"""
        try:
            result = self.llm_reason(prompt, system_prompt=SYSTEM_PROMPT, json_mode=True)
            if isinstance(result, dict) and "raw_response" not in result:
                return result
        except Exception as e:
            self.warn(f"LLM strategy failed, using heuristics: {e}")

        # Fallback heuristic strategy
        return self._heuristic_strategy(profiles, cfg)

    def _heuristic_strategy(
        self, profiles: Dict[str, ColumnProfile], cfg: Dict
    ) -> Dict[str, Any]:
        strategy: Dict[str, Any] = {}
        high_card_thresh = cfg.get("high_cardinality_threshold", 20)
        for col, p in profiles.items():
            col_strat: Dict[str, str] = {}
            # Imputation
            if p.missing_pct == 0:
                col_strat["imputation"] = "none"
            elif p.is_numeric:
                skew = abs(p.stats.get("skewness", 0))
                if p.missing_pct < 0.05:
                    col_strat["imputation"] = "median" if skew > 1 else "mean"
                elif p.missing_pct < 0.2:
                    col_strat["imputation"] = "knn"
                else:
                    col_strat["imputation"] = "iterative"
            elif p.is_categorical:
                col_strat["imputation"] = "mode" if p.missing_pct < 0.3 else "constant"
            else:
                col_strat["imputation"] = "none"

            # Outlier
            if p.is_numeric and not p.is_id_like:
                estimated = p.stats.get("estimated_outliers", 0)
                ratio = estimated / max(p.unique_count, 1)
                col_strat["outlier"] = "isolation_forest" if ratio > 0.1 else "iqr_cap"
            else:
                col_strat["outlier"] = "none"

            # Encoding
            if p.is_categorical:
                if p.unique_count <= high_card_thresh:
                    col_strat["encoding"] = "onehot"
                else:
                    col_strat["encoding"] = "label"
            else:
                col_strat["encoding"] = "none"

            strategy[col] = col_strat
        return strategy

    # ------------------------------------------------------------------
    # Step 5: Missing value handling
    # ------------------------------------------------------------------

    def _handle_missing(
        self,
        df: pd.DataFrame,
        profiles: Dict[str, ColumnProfile],
        strategy: Dict[str, Any],
        cfg: Dict,
    ) -> Tuple[pd.DataFrame, List[str]]:
        t: List[str] = []
        numeric_knn_cols: List[str] = []
        numeric_iterative_cols: List[str] = []

        for col in df.columns:
            p = profiles.get(col)
            if p is None or p.missing_count == 0:
                continue
            strat = strategy.get(col, {})
            method = strat.get("imputation", "none")
            self.state.imputation_map[col] = method

            if method == "mean" and p.is_numeric:
                val = pd.to_numeric(df[col], errors="coerce").mean()
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(val)
                t.append(f"[{col}] Imputed with mean ({val:.4f})")

            elif method == "median" and p.is_numeric:
                val = pd.to_numeric(df[col], errors="coerce").median()
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(val)
                t.append(f"[{col}] Imputed with median ({val:.4f})")

            elif method == "mode":
                val = df[col].mode()
                if len(val):
                    df[col] = df[col].fillna(val[0])
                    t.append(f"[{col}] Imputed with mode ({val[0]})")

            elif method == "constant":
                fill = "MISSING" if not p.is_numeric else -999
                df[col] = df[col].fillna(fill)
                t.append(f"[{col}] Imputed with constant ({fill})")

            elif method == "knn" and p.is_numeric:
                numeric_knn_cols.append(col)

            elif method == "iterative" and p.is_numeric:
                numeric_iterative_cols.append(col)

            elif method == "drop":
                df = df.drop(columns=[col])
                t.append(f"[{col}] Dropped (too many missing)")
                continue

        # Batch KNN imputation
        if numeric_knn_cols:
            df, bt = self._knn_impute(df, numeric_knn_cols)
            t.extend(bt)

        # Batch Iterative imputation
        if numeric_iterative_cols:
            df, bt = self._iterative_impute(df, numeric_iterative_cols)
            t.extend(bt)

        return df, t

    def _knn_impute(
        self, df: pd.DataFrame, cols: List[str]
    ) -> Tuple[pd.DataFrame, List[str]]:
        try:
            imputer = KNNImputer(n_neighbors=5)
            df[cols] = imputer.fit_transform(df[cols])
            return df, [f"KNN imputed: {cols}"]
        except Exception as e:
            self.warn(f"KNN imputation failed: {e}, falling back to median")
            for col in cols:
                df[col] = df[col].fillna(df[col].median())
            return df, [f"Median fallback imputed: {cols}"]

    def _iterative_impute(
        self, df: pd.DataFrame, cols: List[str]
    ) -> Tuple[pd.DataFrame, List[str]]:
        try:
            imputer = IterativeImputer(max_iter=10, random_state=42)
            df[cols] = imputer.fit_transform(df[cols])
            return df, [f"IterativeImputer applied: {cols}"]
        except Exception as e:
            self.warn(f"IterativeImputer failed: {e}, falling back to median")
            for col in cols:
                df[col] = df[col].fillna(df[col].median())
            return df, [f"Median fallback imputed: {cols}"]

    # ------------------------------------------------------------------
    # Step 6: Outlier treatment
    # ------------------------------------------------------------------

    def _handle_outliers(
        self,
        df: pd.DataFrame,
        profiles: Dict[str, ColumnProfile],
        strategy: Dict[str, Any],
        cfg: Dict,
    ) -> Tuple[pd.DataFrame, List[str]]:
        t: List[str] = []
        iso_cols: List[str] = []

        for col in df.columns:
            p = profiles.get(col)
            if p is None or not p.is_numeric or p.is_id_like:
                continue
            method = strategy.get(col, {}).get("outlier", "none")

            if method == "iqr_cap":
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                n_out = ((df[col] < lower) | (df[col] > upper)).sum()
                if n_out > 0:
                    df[col] = df[col].clip(lower, upper)
                    t.append(f"[{col}] IQR capped {n_out} outliers")
                    self.state.outlier_indices[col] = []
            elif method == "isolation_forest":
                iso_cols.append(col)

        # Batch Isolation Forest
        if iso_cols:
            df, bt = self._isolation_forest(df, iso_cols)
            t.extend(bt)

        return df, t

    def _isolation_forest(
        self, df: pd.DataFrame, cols: List[str]
    ) -> Tuple[pd.DataFrame, List[str]]:
        try:
            subset = df[cols].dropna()
            iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
            preds = iso.fit_predict(subset)
            outlier_mask = preds == -1
            n_out = outlier_mask.sum()
            # Cap outliers at column bounds (don't drop rows)
            for col in cols:
                col_data = subset[col]
                cap_low = col_data.quantile(0.01)
                cap_high = col_data.quantile(0.99)
                df.loc[subset.index[outlier_mask], col] = df.loc[
                    subset.index[outlier_mask], col
                ].clip(cap_low, cap_high)
                self.state.outlier_indices[col] = subset.index[outlier_mask].tolist()[:100]
            return df, [f"IsolationForest: treated {n_out} outlier rows in {cols}"]
        except Exception as e:
            self.warn(f"IsolationForest failed: {e}")
            return df, []

    # ------------------------------------------------------------------
    # Step 7: Encoding
    # ------------------------------------------------------------------

    def _encode_categoricals(
        self,
        df: pd.DataFrame,
        profiles: Dict[str, ColumnProfile],
        strategy: Dict[str, Any],
        cfg: Dict,
    ) -> Tuple[pd.DataFrame, List[str]]:
        t: List[str] = []
        target = self.state.target_column

        for col in list(df.columns):
            p = profiles.get(col)
            if p is None or not p.is_categorical:
                continue
            if col == target:
                continue  # Don't encode target
            if col not in df.columns:
                continue

            method = strategy.get(col, {}).get("encoding", "none")
            self.state.encoding_map[col] = method

            if method == "onehot" and p.unique_count <= 20:
                try:
                    dummies = pd.get_dummies(df[col], prefix=col, drop_first=False, dtype=int)
                    df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
                    t.append(f"[{col}] One-hot encoded → {list(dummies.columns)}")
                except Exception as e:
                    self.warn(f"One-hot failed for {col}: {e}")

            elif method in ("label", "target"):
                try:
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col].astype(str))
                    t.append(f"[{col}] Label encoded ({p.unique_count} classes)")
                except Exception as e:
                    self.warn(f"Label encoding failed for {col}: {e}")

        return df, t

    # ------------------------------------------------------------------
    # Step 8: Text normalization
    # ------------------------------------------------------------------

    def _normalize_text(
        self, df: pd.DataFrame, profiles: Dict[str, ColumnProfile]
    ) -> Tuple[pd.DataFrame, List[str]]:
        t: List[str] = []
        for col, p in profiles.items():
            if col not in df.columns:
                continue
            if p.is_text or (p.is_categorical and p.dtype_raw == "object"):
                # 1. Missing value handling
                df[col] = df[col].fillna("").astype(str)
                # 2. Unicode normalization (NFKC)
                df[col] = df[col].apply(lambda x: unicodedata.normalize("NFKC", x) if pd.notnull(x) else x)
                
                # 3. Vectorized structural cleaning (URLs, HTML, Emails, Whitespace)
                df[col] = (
                    df[col]
                    .str.replace(r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+", "", regex=True)
                    .str.replace(r"<[^>]*>", "", regex=True)
                    .str.replace(r"\S+@\S+", "", regex=True)
                    .str.replace(r"\s+", " ", regex=True)
                    .str.strip()
                )
                
                t.append(f"[{col}] Text structurally normalized (URLs/HTML/whitespace removed, NFKC encoding)")
                
                # NLP feature extraction
                if p.is_text:
                    word_count_col = f"{col}_word_count"
                    char_count_col = f"{col}_char_count"
                    uppercase_ratio_col = f"{col}_uppercase_ratio"
                    digit_ratio_col = f"{col}_digit_ratio"
                    
                    df[word_count_col] = df[col].str.split().str.len().fillna(0).astype(int)
                    df[char_count_col] = df[col].str.len().fillna(0).astype(int)
                    
                    # Prevent division by zero
                    lengths = df[col].str.len().replace(0, 1) 
                    df[uppercase_ratio_col] = (df[col].str.count(r"[A-Z]").fillna(0) / lengths).astype(float)
                    df[digit_ratio_col] = (df[col].str.count(r"[0-9]").fillna(0) / lengths).astype(float)
                    
                    t.append(f"[{col}] NLP features extracted: {word_count_col}, {char_count_col}, {uppercase_ratio_col}, {digit_ratio_col}")
        return df, t

    # ------------------------------------------------------------------
    # Step 9: Final type enforcement
    # ------------------------------------------------------------------

    def _final_type_cast(
        self, df: pd.DataFrame, profiles: Dict[str, ColumnProfile]
    ) -> Tuple[pd.DataFrame, List[str]]:
        t: List[str] = []
        for col in df.columns:
            p = profiles.get(col)
            if p is None:
                continue
            if p.is_numeric and df[col].dtype == object:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                t.append(f"[{col}] Cast to numeric")
        return df, t
