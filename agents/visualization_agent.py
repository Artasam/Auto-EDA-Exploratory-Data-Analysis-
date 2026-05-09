"""
Visualization & Code Generation Agent — AutoEDA Pro
Generates plots, saves to /artifacts/, handles large datasets via sampling.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

from agents.base_agent import BaseAgent

warnings.filterwarnings("ignore")

sns.set_theme(style="darkgrid", palette="viridis")
PLOT_DPI = 150
MAX_CATEGORIES = 15


class VisualizationAgent(BaseAgent):
    name = "VisualizationAgent"

    def _execute(self) -> Dict[str, Any]:
        df_raw = self.state.get_raw()
        df_clean = self.state.get_cleaned()
        cfg = self.config.get("agents", {}).get("visualization", {})
        profiles = self.state.column_profiles
        target = self.state.target_column

        artifacts_dir = Path(self.config.get("output", {}).get("artifacts_dir", "artifacts")) / "plots"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        sample_n = cfg.get("sample_for_plots", 5000)
        df = self._sample(df_clean, sample_n)

        plot_paths: List[str] = []
        plot_meta: List[Dict[str, Any]] = []

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if target in cat_cols:
            cat_cols.remove(target)

        self.logger.info("Generating plots", data={"n_numeric": len(num_cols), "n_cat": len(cat_cols)})

        # 1. Missing value heatmap
        if df_raw is not None:
            p = self._plot_missing_heatmap(df_raw, artifacts_dir)
            if p:
                plot_paths.append(p); plot_meta.append({"type": "missing_heatmap", "path": p})

        # 2. Distribution plots for numeric columns
        if num_cols:
            p = self._plot_distributions(df, num_cols, artifacts_dir)
            if p:
                plot_paths.append(p); plot_meta.append({"type": "distributions", "path": p})

        # 3. Correlation heatmap
        if len(num_cols) >= 2:
            p = self._plot_correlation_heatmap(df, num_cols, artifacts_dir)
            if p:
                plot_paths.append(p); plot_meta.append({"type": "correlation_heatmap", "path": p})

        # 4. Categorical bar charts
        if cat_cols:
            p = self._plot_categoricals(df, cat_cols[:6], artifacts_dir)
            if p:
                plot_paths.append(p); plot_meta.append({"type": "categorical_bars", "path": p})

        # 5. Pairplot (sampled, limited features)
        if len(num_cols) >= 2:
            p = self._plot_pairplot(df, num_cols[:5], target, artifacts_dir)
            if p:
                plot_paths.append(p); plot_meta.append({"type": "pairplot", "path": p})

        # 6. Target analysis
        if target and target in df.columns:
            p = self._plot_target_analysis(df, target, num_cols, artifacts_dir)
            if p:
                plot_paths.append(p); plot_meta.append({"type": "target_analysis", "path": p})

        # 7. Outlier box plots
        if num_cols:
            p = self._plot_boxplots(df, num_cols[:10], artifacts_dir)
            if p:
                plot_paths.append(p); plot_meta.append({"type": "boxplots", "path": p})

        # 8. Time-series (if datetime columns exist)
        dt_cols = self.state.datetime_columns
        if dt_cols and num_cols:
            p = self._plot_timeseries(df_clean, dt_cols[0], num_cols[:3], artifacts_dir)
            if p:
                plot_paths.append(p); plot_meta.append({"type": "timeseries", "path": p})

        # 9. Feature importance bar chart
        fi = self.state.feature_importances
        if fi:
            p = self._plot_feature_importance(fi, artifacts_dir)
            if p:
                plot_paths.append(p); plot_meta.append({"type": "feature_importance", "path": p})

        # 10. Before/After cleaning comparison
        if df_raw is not None and df_clean is not None:
            p = self._plot_before_after(df_raw, df_clean, num_cols[:4], artifacts_dir)
            if p:
                plot_paths.append(p); plot_meta.append({"type": "before_after", "path": p})

        self.state.plot_paths = plot_paths
        self.state.plot_metadata = plot_meta

        self.logger.info("Plots generated", data={"count": len(plot_paths)})
        return {"plot_paths": plot_paths, "plot_count": len(plot_paths)}

    # ------------------------------------------------------------------
    # Plot: Missing Value Heatmap
    # ------------------------------------------------------------------

    def _plot_missing_heatmap(self, df: pd.DataFrame, out: Path) -> Optional[str]:
        try:
            missing = df.isnull()
            cols_with_missing = missing.columns[missing.any()].tolist()
            if not cols_with_missing:
                return None

            fig, ax = plt.subplots(figsize=(min(len(cols_with_missing) * 0.7 + 3, 20), 6))
            miss_pct = (df[cols_with_missing].isnull().mean() * 100).sort_values(ascending=False)
            miss_pct.plot(kind="bar", ax=ax, color=sns.color_palette("Reds_r", len(miss_pct)))
            ax.set_title("Missing Values (%) by Column", fontsize=14, fontweight="bold")
            ax.set_ylabel("Missing %")
            ax.yaxis.set_major_formatter(mtick.PercentFormatter())
            ax.tick_params(axis="x", rotation=45)
            plt.tight_layout()
            path = str(out / "01_missing_values.png")
            fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
            plt.close(fig)
            return path
        except Exception as e:
            self.warn(f"Missing heatmap failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Plot: Distributions
    # ------------------------------------------------------------------

    def _plot_distributions(self, df: pd.DataFrame, num_cols: List[str], out: Path) -> Optional[str]:
        try:
            cols = num_cols[:12]
            ncols = 3
            nrows = (len(cols) + ncols - 1) // ncols
            fig, axes = plt.subplots(nrows, ncols, figsize=(18, nrows * 4))
            axes = np.array(axes).flatten()

            for i, col in enumerate(cols):
                ax = axes[i]
                data = df[col].dropna()
                ax.hist(data, bins=40, color=sns.color_palette("viridis", 1)[0], alpha=0.8, edgecolor="white")
                ax.axvline(data.mean(), color="red", linestyle="--", linewidth=1.5, label=f"Mean={data.mean():.2f}")
                ax.axvline(data.median(), color="orange", linestyle=":", linewidth=1.5, label=f"Median={data.median():.2f}")
                ax.set_title(col, fontsize=11, fontweight="bold")
                ax.legend(fontsize=8)
                ax.tick_params(labelsize=8)

            for j in range(len(cols), len(axes)):
                axes[j].set_visible(False)

            fig.suptitle("Numeric Column Distributions", fontsize=16, fontweight="bold", y=1.01)
            plt.tight_layout()
            path = str(out / "02_distributions.png")
            fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
            plt.close(fig)
            return path
        except Exception as e:
            self.warn(f"Distribution plot failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Plot: Correlation Heatmap
    # ------------------------------------------------------------------

    def _plot_correlation_heatmap(self, df: pd.DataFrame, num_cols: List[str], out: Path) -> Optional[str]:
        try:
            cols = num_cols[:20]
            corr = df[cols].corr()
            mask = np.triu(np.ones_like(corr, dtype=bool))
            fig, ax = plt.subplots(figsize=(max(10, len(cols) * 0.7), max(8, len(cols) * 0.6)))
            sns.heatmap(
                corr, mask=mask, annot=len(cols) <= 15, fmt=".2f",
                cmap="coolwarm", center=0, vmin=-1, vmax=1,
                ax=ax, linewidths=0.5, cbar_kws={"shrink": 0.8},
                annot_kws={"size": 8}
            )
            ax.set_title("Pearson Correlation Matrix", fontsize=14, fontweight="bold")
            plt.tight_layout()
            path = str(out / "03_correlation_heatmap.png")
            fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
            plt.close(fig)
            return path
        except Exception as e:
            self.warn(f"Correlation heatmap failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Plot: Categorical Bar Charts
    # ------------------------------------------------------------------

    def _plot_categoricals(self, df: pd.DataFrame, cat_cols: List[str], out: Path) -> Optional[str]:
        try:
            ncols = 2
            nrows = (len(cat_cols) + 1) // 2
            fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 4))
            axes = np.array(axes).flatten()

            for i, col in enumerate(cat_cols):
                ax = axes[i]
                vc = df[col].value_counts().head(MAX_CATEGORIES)
                vc.plot(kind="barh", ax=ax, color=sns.color_palette("viridis", len(vc)))
                ax.set_title(f"{col} (top {len(vc)})", fontsize=11, fontweight="bold")
                ax.set_xlabel("Count")
                ax.tick_params(labelsize=9)

            for j in range(len(cat_cols), len(axes)):
                axes[j].set_visible(False)

            fig.suptitle("Categorical Column Value Counts", fontsize=14, fontweight="bold")
            plt.tight_layout()
            path = str(out / "04_categoricals.png")
            fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
            plt.close(fig)
            return path
        except Exception as e:
            self.warn(f"Categorical plot failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Plot: Pairplot
    # ------------------------------------------------------------------

    def _plot_pairplot(self, df: pd.DataFrame, cols: List[str], target: Optional[str], out: Path) -> Optional[str]:
        try:
            plot_cols = [c for c in cols if c in df.columns][:5]
            if len(plot_cols) < 2:
                return None
            plot_df = df[plot_cols + ([target] if target and target in df.columns else [])].dropna()
            if len(plot_df) > 2000:
                plot_df = plot_df.sample(2000, random_state=42)

            hue = target if target and target in plot_df.columns and plot_df[target].nunique() <= 10 else None
            g = sns.pairplot(plot_df, hue=hue, diag_kind="kde", plot_kws={"alpha": 0.4})
            g.fig.suptitle("Pairplot — Numeric Features", fontsize=14, fontweight="bold", y=1.02)
            path = str(out / "05_pairplot.png")
            g.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
            plt.close("all")
            return path
        except Exception as e:
            self.warn(f"Pairplot failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Plot: Target Analysis
    # ------------------------------------------------------------------

    def _plot_target_analysis(self, df: pd.DataFrame, target: str, num_cols: List[str], out: Path) -> Optional[str]:
        try:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            series = df[target].dropna()

            if series.nunique() <= 20:
                # Classification: bar chart
                vc = series.value_counts()
                vc.plot(kind="bar", ax=axes[0], color=sns.color_palette("Set2", len(vc)))
                axes[0].set_title(f"Target Distribution: {target}", fontsize=12, fontweight="bold")
                axes[0].set_ylabel("Count")
                axes[0].tick_params(axis="x", rotation=45)
                # Pie chart
                axes[1].pie(vc.values, labels=vc.index, autopct="%1.1f%%",
                            colors=sns.color_palette("Set2", len(vc)))
                axes[1].set_title("Target Class Balance", fontsize=12, fontweight="bold")
            else:
                # Regression: histogram + KDE
                sns.histplot(series, ax=axes[0], kde=True, color="teal")
                axes[0].set_title(f"Target Distribution: {target}", fontsize=12, fontweight="bold")
                # Box plot
                sns.boxplot(y=series, ax=axes[1], color="lightblue")
                axes[1].set_title(f"Target Boxplot", fontsize=12, fontweight="bold")

            plt.tight_layout()
            path = str(out / "06_target_analysis.png")
            fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
            plt.close(fig)
            return path
        except Exception as e:
            self.warn(f"Target analysis plot failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Plot: Boxplots
    # ------------------------------------------------------------------

    def _plot_boxplots(self, df: pd.DataFrame, num_cols: List[str], out: Path) -> Optional[str]:
        try:
            cols = [c for c in num_cols if c in df.columns][:10]
            if not cols:
                return None
            fig, ax = plt.subplots(figsize=(max(12, len(cols) * 1.2), 6))
            # Normalize for comparison
            data = df[cols].dropna()
            normalized = (data - data.mean()) / (data.std() + 1e-9)
            normalized.boxplot(ax=ax, vert=True, patch_artist=True,
                               boxprops=dict(facecolor="#4ECDC4", alpha=0.7),
                               medianprops=dict(color="red", linewidth=2))
            ax.set_title("Outlier Detection — Boxplots (Z-normalized)", fontsize=13, fontweight="bold")
            ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
            ax.tick_params(axis="x", rotation=45)
            plt.tight_layout()
            path = str(out / "07_boxplots.png")
            fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
            plt.close(fig)
            return path
        except Exception as e:
            self.warn(f"Boxplot failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Plot: Time-series
    # ------------------------------------------------------------------

    def _plot_timeseries(self, df: pd.DataFrame, dt_col: str, num_cols: List[str], out: Path) -> Optional[str]:
        try:
            if dt_col not in df.columns or not num_cols:
                return None
            ts_df = df[[dt_col] + num_cols].copy()
            ts_df[dt_col] = pd.to_datetime(ts_df[dt_col], errors="coerce")
            ts_df = ts_df.dropna(subset=[dt_col]).sort_values(dt_col)
            if len(ts_df) < 5:
                return None

            fig, axes = plt.subplots(len(num_cols), 1, figsize=(16, 4 * len(num_cols)), squeeze=False)
            for i, col in enumerate(num_cols):
                axes[i][0].plot(ts_df[dt_col], ts_df[col], color=sns.color_palette("viridis", len(num_cols))[i], linewidth=1.2)
                axes[i][0].set_title(f"{col} over time", fontsize=11, fontweight="bold")
                axes[i][0].set_xlabel(dt_col)

            fig.suptitle("Time-Series Analysis", fontsize=14, fontweight="bold")
            plt.tight_layout()
            path = str(out / "08_timeseries.png")
            fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
            plt.close(fig)
            return path
        except Exception as e:
            self.warn(f"Time-series plot failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Plot: Feature Importance
    # ------------------------------------------------------------------

    def _plot_feature_importance(self, fi: Dict[str, float], out: Path) -> Optional[str]:
        try:
            items = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:15]
            names, values = zip(*items)
            fig, ax = plt.subplots(figsize=(10, max(5, len(names) * 0.5)))
            colors = sns.color_palette("viridis", len(names))
            ax.barh(list(names), list(values), color=colors[::-1])
            ax.set_xlabel("Feature Importance")
            ax.set_title("Top Feature Importances (Random Forest)", fontsize=13, fontweight="bold")
            ax.invert_yaxis()
            plt.tight_layout()
            path = str(out / "09_feature_importance.png")
            fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
            plt.close(fig)
            return path
        except Exception as e:
            self.warn(f"Feature importance plot failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Plot: Before/After Cleaning
    # ------------------------------------------------------------------

    def _plot_before_after(
        self, raw: pd.DataFrame, cleaned: pd.DataFrame, num_cols: List[str], out: Path
    ) -> Optional[str]:
        try:
            cols = [c for c in num_cols if c in raw.columns and c in cleaned.columns][:4]
            if not cols:
                return None
            fig, axes = plt.subplots(len(cols), 2, figsize=(12, len(cols) * 3))
            if len(cols) == 1:
                axes = [axes]

            for i, col in enumerate(cols):
                raw_data = pd.to_numeric(raw[col], errors="coerce").dropna()
                clean_data = cleaned[col].dropna()
                axes[i][0].hist(raw_data, bins=40, color="#E74C3C", alpha=0.7, edgecolor="white")
                axes[i][0].set_title(f"{col} — Raw", fontsize=10, fontweight="bold")
                axes[i][1].hist(clean_data, bins=40, color="#2ECC71", alpha=0.7, edgecolor="white")
                axes[i][1].set_title(f"{col} — Cleaned", fontsize=10, fontweight="bold")

            fig.suptitle("Before vs After Cleaning", fontsize=14, fontweight="bold")
            plt.tight_layout()
            path = str(out / "10_before_after_cleaning.png")
            fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
            plt.close(fig)
            return path
        except Exception as e:
            self.warn(f"Before/after plot failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def _sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
        if len(df) > n:
            return df.sample(n, random_state=42)
        return df
