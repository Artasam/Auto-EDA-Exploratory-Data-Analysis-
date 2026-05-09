"""
Advanced Analysis Agent — AutoEDA Pro
Correlations, VIF, feature importance, class imbalance, baseline ML model.
"""

from __future__ import annotations

import json
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

warnings.filterwarnings("ignore")


from agents.base_agent import BaseAgent

SYSTEM_PROMPT = """You are a data science expert. Analyze statistical findings and produce
a clear, concise, actionable insight report in JSON format.
"""


class AdvancedAnalysisAgent(BaseAgent):
    name = "AdvancedAnalysisAgent"

    def _execute(self) -> Dict[str, Any]:
        df = self.state.get_cleaned()
        if df is None:
            raise ValueError("No cleaned dataset found")

        cfg = self.config.get("agents", {}).get("analysis", {})
        target = self.state.target_column

        self.logger.info("Starting analysis", data={"shape": list(df.shape), "target": target})

        # Select only numeric columns for analysis
        num_df = df.select_dtypes(include=[np.number])

        insights: Dict[str, Any] = {}

        # 1. Correlation analysis
        corr_result = self._correlations(num_df, cfg)
        insights["correlations"] = corr_result
        self.state.correlation_matrices = corr_result

        # 2. VIF (multicollinearity)
        vif_result = self._compute_vif(num_df)
        insights["vif"] = vif_result
        self.state.vif_scores = vif_result

        # 3. Skewness
        skew_result = self._skewness_report(num_df, cfg)
        insights["skewness"] = skew_result
        self.state.skewness_report = skew_result

        # 4. Class imbalance
        if target and target in df.columns:
            imbalance = self._class_imbalance(df, target)
            insights["class_imbalance"] = imbalance
            self.state.class_imbalance_report = imbalance

        # 5. Feature importance (if target exists)
        if target and target in df.columns:
            fi = self._feature_importance(df, target, num_df.columns.tolist())
            insights["feature_importance"] = fi
            self.state.feature_importances = fi

        # 6. Baseline ML model
        if target and target in df.columns and cfg.get("auto_ml", True):
            baseline = self._baseline_model(df, target)
            insights["baseline_model"] = baseline
            self.state.baseline_model_report = baseline

        # 7. LLM generates human-readable summary
        summary = self._llm_insight_summary(insights)
        insights["human_summary"] = summary

        self.state.insights = insights
        self.logger.info("Analysis complete", data={"insight_keys": list(insights.keys())})
        return insights

    # ------------------------------------------------------------------
    # Correlations
    # ------------------------------------------------------------------

    def _correlations(self, num_df: pd.DataFrame, cfg: Dict) -> Dict[str, Any]:
        methods = cfg.get("correlation_methods", ["pearson", "spearman"])
        result: Dict[str, Any] = {}
        for method in methods:
            try:
                corr = num_df.corr(method=method)
                # Find top correlated pairs
                pairs = self._top_corr_pairs(corr, top_n=10)
                result[method] = {
                    "matrix": corr.round(4).to_dict(),
                    "top_pairs": pairs,
                }
            except Exception as e:
                self.warn(f"Correlation {method} failed: {e}")
        return result

    @staticmethod
    def _top_corr_pairs(corr_matrix: pd.DataFrame, top_n: int = 10) -> List[Dict]:
        pairs = []
        cols = corr_matrix.columns
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = corr_matrix.iloc[i, j]
                if not np.isnan(val):
                    pairs.append({
                        "col1": cols[i],
                        "col2": cols[j],
                        "correlation": round(float(val), 4),
                    })
        pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
        return pairs[:top_n]

    # ------------------------------------------------------------------
    # VIF
    # ------------------------------------------------------------------

    def _compute_vif(self, num_df: pd.DataFrame) -> Dict[str, float]:
        try:
            from statsmodels.stats.outliers_influence import variance_inflation_factor
        except ImportError:
            self.warn("statsmodels not installed — skipping VIF calculation")
            return {}

        cols = num_df.dropna(axis=1).columns.tolist()
        if len(cols) < 2:
            return {}
        try:
            X = num_df[cols].dropna().values
            if X.shape[0] < 10:
                return {}
            vif_data: Dict[str, float] = {}
            for i, col in enumerate(cols):
                try:
                    v = variance_inflation_factor(X, i)
                    vif_data[col] = round(float(v), 3)
                except Exception:
                    vif_data[col] = float("nan")
            return vif_data
        except Exception as e:
            self.warn(f"VIF failed: {e}")
            return {}

    # ------------------------------------------------------------------
    # Skewness
    # ------------------------------------------------------------------

    def _skewness_report(self, num_df: pd.DataFrame, cfg: Dict) -> Dict[str, float]:
        threshold = cfg.get("skewness_threshold", 1.0)
        skew_data: Dict[str, float] = {}
        for col in num_df.columns:
            try:
                s = float(num_df[col].skew())
                skew_data[col] = round(s, 4)
            except Exception:
                pass
        highly_skewed = {k: v for k, v in skew_data.items() if abs(v) > threshold}
        return {"all": skew_data, "highly_skewed": highly_skewed}

    # ------------------------------------------------------------------
    # Class imbalance
    # ------------------------------------------------------------------

    def _class_imbalance(self, df: pd.DataFrame, target: str) -> Dict[str, Any]:
        series = df[target]
        vc = series.value_counts(normalize=True)
        majority = float(vc.iloc[0]) if len(vc) > 0 else 1.0
        minority = float(vc.iloc[-1]) if len(vc) > 0 else 1.0
        ratio = majority / minority if minority > 0 else float("inf")
        is_imbalanced = ratio > 3.0
        return {
            "value_counts": vc.to_dict(),
            "imbalance_ratio": round(ratio, 3),
            "is_imbalanced": is_imbalanced,
            "recommendation": (
                "Consider SMOTE, class_weight='balanced', or oversampling"
                if is_imbalanced else "Class balance is acceptable"
            ),
        }

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def _feature_importance(
        self, df: pd.DataFrame, target: str, num_cols: List[str]
    ) -> Dict[str, float]:
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.preprocessing import LabelEncoder

        feature_cols = [c for c in num_cols if c != target]
        if not feature_cols:
            return {}

        X = df[feature_cols].dropna()
        y = df.loc[X.index, target]

        from pandas.api.types import is_string_dtype, is_object_dtype, is_categorical_dtype
        
        n_unique = y.nunique()
        is_classification = (
            n_unique <= 20
            or is_object_dtype(y)
            or is_string_dtype(y)
            or is_categorical_dtype(y)
            or str(y.dtype).startswith("bool")
        )

        try:
            if is_classification:
                le = LabelEncoder()
                y_enc = le.fit_transform(y.astype(str))
                model = RandomForestClassifier(
                    n_estimators=100, random_state=42, n_jobs=-1, max_samples=0.8
                )
            else:
                y_enc = y.values
                model = RandomForestRegressor(
                    n_estimators=100, random_state=42, n_jobs=-1, max_samples=0.8
                )

            # Subsample for speed
            if len(X) > 10000:
                idx = np.random.choice(len(X), 10000, replace=False)
                X_fit, y_fit = X.iloc[idx], y_enc[idx]
            else:
                X_fit, y_fit = X, y_enc

            model.fit(X_fit, y_fit)
            importances = dict(zip(feature_cols, model.feature_importances_))
            return {k: round(float(v), 6) for k, v in
                    sorted(importances.items(), key=lambda x: x[1], reverse=True)}
        except Exception as e:
            self.warn(f"Feature importance failed: {e}")
            return {}

    # ------------------------------------------------------------------
    # Baseline ML
    # ------------------------------------------------------------------

    def _baseline_model(self, df: pd.DataFrame, target: str) -> Dict[str, Any]:
        from sklearn.model_selection import cross_val_score
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
        from sklearn.preprocessing import LabelEncoder

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in num_cols if c != target]
        if not feature_cols or target not in df.columns:
            return {}

        X = df[feature_cols].dropna()
        y = df.loc[X.index, target].dropna()
        X = X.loc[y.index]

        from pandas.api.types import is_string_dtype, is_object_dtype, is_categorical_dtype

        n_unique = y.nunique()
        is_classification = (
            n_unique <= 20
            or is_object_dtype(y)
            or is_string_dtype(y)
            or is_categorical_dtype(y)
            or str(y.dtype).startswith("bool")
        )

        # Sample for speed
        if len(X) > 15000:
            idx = np.random.choice(len(X), 15000, replace=False)
            X, y = X.iloc[idx], y.iloc[idx]

        try:
            if is_classification:
                le = LabelEncoder()
                y_enc = le.fit_transform(y.astype(str))
                model = GradientBoostingClassifier(n_estimators=50, random_state=42, max_depth=3)
                scoring = "f1_weighted"
                task = "classification"
            else:
                y_enc = y.values.astype(float)
                model = GradientBoostingRegressor(n_estimators=50, random_state=42, max_depth=3)
                scoring = "r2"
                task = "regression"

            scores = cross_val_score(model, X, y_enc, cv=5, scoring=scoring, n_jobs=-1)
            return {
                "task": task,
                "model": type(model).__name__,
                "scoring": scoring,
                "cv_scores": [round(float(s), 4) for s in scores],
                "mean_score": round(float(scores.mean()), 4),
                "std_score": round(float(scores.std()), 4),
                "features_used": feature_cols,
                "n_samples": len(X),
            }
        except Exception as e:
            self.warn(f"Baseline model failed: {e}")
            return {"error": str(e)}

    # ------------------------------------------------------------------
    # LLM summary
    # ------------------------------------------------------------------

    def _llm_insight_summary(self, insights: Dict[str, Any]) -> str:
        summary_input = {
            "top_pearson_pairs": insights.get("correlations", {})
                .get("pearson", {}).get("top_pairs", [])[:5],
            "highly_skewed_columns": insights.get("skewness", {}).get("highly_skewed", {}),
            "vif_high": {k: v for k, v in insights.get("vif", {}).items() if v > 10},
            "class_imbalance": insights.get("class_imbalance", {}),
            "baseline_score": insights.get("baseline_model", {}).get("mean_score"),
            "top_features": list(insights.get("feature_importance", {}).keys())[:5],
        }
        prompt = f"""You are a senior data scientist. Generate a clear, actionable 
insight report (5-8 sentences) covering:
1. Key correlations and multicollinearity
2. Distribution issues (skewness)
3. Class imbalance (if any)
4. Model readiness and baseline performance
5. Top recommendations for the data scientist

Analysis Results:
{json.dumps(summary_input, indent=2)}

Return as plain text, not JSON.
"""
        try:
            return self.llm_reason(prompt, system_prompt=SYSTEM_PROMPT)
        except Exception as e:
            self.warn(f"LLM summary failed: {e}")
            return "Analysis complete. See detailed results in insights JSON."
