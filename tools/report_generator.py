"""
Report Generator — AutoEDA Pro
Produces: summary.txt, summary.html from pipeline state.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.state import PipelineState


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>AutoEDA Pro — Report</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;700&display=swap');
  :root {{
    --bg: #0d0f14;
    --surface: #161920;
    --border: #252830;
    --accent: #00d4aa;
    --accent2: #7c6ff7;
    --text: #e2e8f0;
    --muted: #64748b;
    --danger: #f87171;
    --warn: #fbbf24;
    --success: #34d399;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'DM Sans', sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
    padding: 2rem;
  }}
  .header {{
    border-bottom: 1px solid var(--border);
    padding-bottom: 2rem;
    margin-bottom: 2rem;
  }}
  .header h1 {{
    font-size: 2.5rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
  }}
  .header .meta {{ color: var(--muted); font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; margin-top: 0.5rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin: 1.5rem 0; }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem;
  }}
  .card .label {{ color: var(--muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.1em; }}
  .card .value {{ font-size: 2rem; font-weight: 700; color: var(--accent); font-family: 'JetBrains Mono', monospace; }}
  .card .sub {{ color: var(--muted); font-size: 0.8rem; margin-top: 0.25rem; }}
  .section {{ margin: 2rem 0; }}
  .section h2 {{
    font-size: 1.25rem;
    font-weight: 600;
    color: var(--accent2);
    border-left: 3px solid var(--accent2);
    padding-left: 0.75rem;
    margin-bottom: 1rem;
  }}
  .badge {{
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
  }}
  .badge-green {{ background: rgba(52, 211, 153, 0.15); color: var(--success); }}
  .badge-red {{ background: rgba(248, 113, 113, 0.15); color: var(--danger); }}
  .badge-yellow {{ background: rgba(251, 191, 36, 0.15); color: var(--warn); }}
  .badge-blue {{ background: rgba(124, 111, 247, 0.15); color: var(--accent2); }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.875rem;
    font-family: 'JetBrains Mono', monospace;
  }}
  th {{
    background: var(--surface);
    color: var(--muted);
    text-transform: uppercase;
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    padding: 0.75rem 1rem;
    text-align: left;
    border-bottom: 1px solid var(--border);
  }}
  td {{
    padding: 0.65rem 1rem;
    border-bottom: 1px solid var(--border);
    color: var(--text);
  }}
  tr:hover td {{ background: var(--surface); }}
  .flag {{ padding: 0.75rem 1rem; border-radius: 8px; margin: 0.5rem 0; font-size: 0.875rem; }}
  .flag-warn {{ background: rgba(251,191,36,0.1); border-left: 3px solid var(--warn); color: var(--warn); }}
  .flag-critical {{ background: rgba(248,113,113,0.1); border-left: 3px solid var(--danger); color: var(--danger); }}
  .flag-ok {{ background: rgba(52,211,153,0.1); border-left: 3px solid var(--success); color: var(--success); }}
  .plots-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem; }}
  .plot-item {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 0.5rem; }}
  .plot-item img {{ width: 100%; border-radius: 4px; }}
  .plot-label {{ color: var(--muted); font-size: 0.75rem; text-align: center; margin-top: 0.5rem; }}
  .summary-box {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    font-size: 0.9rem;
    line-height: 1.8;
  }}
  pre {{
    background: #0a0c10;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem;
    overflow-x: auto;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: var(--accent);
  }}
</style>
</head>
<body>
<div class="header">
  <h1>AutoEDA Pro</h1>
  <div class="meta">
    Run ID: {run_id} &nbsp;|&nbsp;
    Status: {status} &nbsp;|&nbsp;
    File: {file_name} &nbsp;|&nbsp;
    Generated: {generated_at}
  </div>
</div>

<div class="grid">
  <div class="card">
    <div class="label">Raw Shape</div>
    <div class="value">{raw_rows}</div>
    <div class="sub">{raw_cols} columns</div>
  </div>
  <div class="card">
    <div class="label">Cleaned Shape</div>
    <div class="value">{clean_rows}</div>
    <div class="sub">{clean_cols} columns</div>
  </div>
  <div class="card">
    <div class="label">Quality Score</div>
    <div class="value">{quality_score}</div>
    <div class="sub">0–1 scale</div>
  </div>
  <div class="card">
    <div class="label">Plots Generated</div>
    <div class="value">{plot_count}</div>
    <div class="sub">saved to /artifacts/</div>
  </div>
  <div class="card">
    <div class="label">Target Column</div>
    <div class="value" style="font-size:1rem;padding-top:0.5rem">{target}</div>
    <div class="sub">ML target</div>
  </div>
  <div class="card">
    <div class="label">Duration</div>
    <div class="value">{duration}s</div>
    <div class="sub">total pipeline time</div>
  </div>
</div>

{agents_section}
{insights_section}
{validation_section}
{schema_section}
{lineage_section}
{plots_section}

</body>
</html>
"""


class ReportGenerator:
    def __init__(self, state: PipelineState, config: Dict[str, Any], duration: float = 0):
        self.state = state
        self.config = config
        self.duration = duration
        self.reports_dir = Path(config.get("output", {}).get("reports_dir", "reports"))
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def generate_all(self) -> Dict[str, str]:
        paths = {}
        paths["txt"] = self._generate_txt()
        paths["html"] = self._generate_html()
        return paths

    # ------------------------------------------------------------------
    # Text Report
    # ------------------------------------------------------------------

    def _generate_txt(self) -> str:
        s = self.state
        lines: List[str] = []
        sep = "=" * 72

        lines.append(sep)
        lines.append("  AutoEDA Pro — Pipeline Summary Report")
        lines.append(sep)
        lines.append(f"  Run ID   : {s.run_id}")
        lines.append(f"  Status   : {s.status.value.upper()}")
        lines.append(f"  File     : {s.file_name or 'N/A'}")
        lines.append(f"  Duration : {round(self.duration, 2)}s")
        lines.append(f"  Generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
        lines.append(sep)

        # Dataset info
        raw = s.get_raw()
        cleaned = s.get_cleaned()
        lines.append("\n[DATASET]")
        lines.append(f"  Raw shape    : {raw.shape if raw is not None else 'N/A'}")
        lines.append(f"  Cleaned shape: {cleaned.shape if cleaned is not None else 'N/A'}")
        lines.append(f"  Quality score: {s.data_quality_score:.3f}")
        lines.append(f"  Target column: {s.target_column or 'Not identified'}")
        lines.append(f"  Datetime cols: {s.datetime_columns}")

        # Agents
        lines.append("\n[AGENTS]")
        for name, result in s.agent_results.items():
            status_icon = "[OK]" if result.status.value == "completed" else "[FAIL]"
            lines.append(f"  {status_icon} {name:<30} {result.status.value:<12} {result.duration_seconds:.1f}s")
            if result.errors:
                for e in result.errors[:2]:
                    lines.append(f"     WARN: {e[:80]}")

        # Validation
        vr = s.validation_report
        if vr:
            lines.append("\n[VALIDATION]")
            qs = vr.get("quality_scores", {})
            lines.append(f"  Quality: {qs.get('raw', 0):.3f} -> {qs.get('cleaned', 0):.3f} (delta {qs.get('delta', 0):+.3f})")
            lines.append(f"  Missing reduced: {vr.get('missing_values', {}).get('pct_reduction', 0):.1f}%")
            for flag in vr.get("flags", []):
                lines.append(f"  WARN: {flag}")
            if vr.get("validation_summary"):
                lines.append(f"\n  {vr['validation_summary']}")

        # Insights
        insights = s.insights
        if insights:
            lines.append("\n[INSIGHTS]")
            if "human_summary" in insights:
                lines.append(f"  {insights['human_summary']}")
            bl = insights.get("baseline_model", {})
            if bl and bl.get("mean_score") is not None and bl.get("std_score") is not None:
                lines.append(f"\n  Baseline Model: {bl.get('model')} | Task: {bl.get('task')}")
                lines.append(f"  CV Score ({bl.get('scoring')}): {bl.get('mean_score'):.4f} +/- {bl.get('std_score'):.4f}")
            fi = s.feature_importances
            if fi:
                top5 = list(fi.items())[:5]
                lines.append(f"\n  Top Features: {', '.join(f'{k} ({v:.3f})' for k,v in top5)}")

        # Transformations
        if s.transformation_log:
            lines.append(f"\n[TRANSFORMATIONS] ({len(s.transformation_log)} steps)")
            for t in s.transformation_log[:10]:
                lines.append(f"  - [{t.agent}] {t.description}")

        # Plots
        if s.plot_paths:
            lines.append(f"\n[PLOTS] ({len(s.plot_paths)} generated)")
            for p in s.plot_paths:
                lines.append(f"  - {p}")

        # Errors
        if s.errors:
            lines.append("\n[ERRORS]")
            for e in s.errors:
                lines.append(f"  {e}")

        lines.append(f"\n{sep}\n")

        txt = "\n".join(lines)
        path = str(self.reports_dir / "summary.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(txt)
        return path

    # ------------------------------------------------------------------
    # HTML Report
    # ------------------------------------------------------------------

    def _generate_html(self) -> str:
        s = self.state
        raw = s.get_raw()
        cleaned = s.get_cleaned()

        agents_section = self._build_agents_html()
        insights_section = self._build_insights_html()
        validation_section = self._build_validation_html()
        schema_section = self._build_schema_html()
        lineage_section = self._build_lineage_html()
        plots_section = self._build_plots_html()

        qs = s.data_quality_score
        quality_badge = f'<span class="badge badge-green">{qs:.3f}</span>' if qs > 0.7 else f'<span class="badge badge-yellow">{qs:.3f}</span>'

        html = HTML_TEMPLATE.format(
            run_id=s.run_id,
            status=f'<span class="badge badge-{"green" if s.status.value == "completed" else "red"}">{s.status.value.upper()}</span>',
            file_name=s.file_name or "Unknown",
            generated_at=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            raw_rows=f"{len(raw):,}" if raw is not None else "N/A",
            raw_cols=raw.shape[1] if raw is not None else "N/A",
            clean_rows=f"{len(cleaned):,}" if cleaned is not None else "N/A",
            clean_cols=cleaned.shape[1] if cleaned is not None else "N/A",
            quality_score=f"{qs:.3f}",
            plot_count=len(s.plot_paths),
            target=s.target_column or "None",
            duration=round(self.duration, 1),
            agents_section=agents_section,
            insights_section=insights_section,
            validation_section=validation_section,
            schema_section=schema_section,
            lineage_section=lineage_section,
            plots_section=plots_section,
        )

        path = str(self.reports_dir / "summary.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        return path

    def _build_agents_html(self) -> str:
        rows = ""
        for name, r in self.state.agent_results.items():
            status_class = "badge-green" if r.status.value == "completed" else "badge-red"
            err_txt = "; ".join(r.errors[:1])[:80] if r.errors else ""
            rows += f"""
            <tr>
              <td>{name}</td>
              <td><span class="badge {status_class}">{r.status.value}</span></td>
              <td>{r.duration_seconds}s</td>
              <td>{r.retry_count}</td>
              <td style="color:var(--danger);font-size:0.8rem">{err_txt}</td>
            </tr>"""
        return f"""
        <div class="section">
          <h2>Agent Execution</h2>
          <table>
            <thead><tr><th>Agent</th><th>Status</th><th>Duration</th><th>Retries</th><th>Error</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
        </div>"""

    def _build_insights_html(self) -> str:
        insights = self.state.insights
        if not insights:
            return ""
        summary = insights.get("human_summary", "")
        bl = insights.get("baseline_model", {})
        fi_items = list(self.state.feature_importances.items())[:8]
        fi_bars = "".join(
            f'<div style="margin:0.3rem 0;"><span style="display:inline-block;width:120px;color:var(--muted);font-size:0.8rem">{k[:15]}</span>'
            f'<div style="display:inline-block;width:{int(v*300)}px;height:14px;background:var(--accent);border-radius:2px;vertical-align:middle;margin-left:4px"></div>'
            f'<span style="margin-left:6px;font-size:0.8rem;color:var(--accent)">{v:.4f}</span></div>'
            for k, v in fi_items
        )
        bl_html = ""
        if bl and bl.get("mean_score") is not None and bl.get("std_score") is not None:
            bl_html = f"""
            <div class="card" style="margin-top:1rem">
              <div class="label">Baseline {bl.get('task','').title()} Model — {bl.get('model','')}</div>
              <div class="value">{bl.get('mean_score'):.4f}</div>
              <div class="sub">{bl.get('scoring','')} (5-fold CV) ± {bl.get('std_score'):.4f}</div>
            </div>"""

        return f"""
        <div class="section">
          <h2>Analysis Insights</h2>
          <div class="summary-box">{summary}</div>
          {bl_html}
          {"<h3 style='margin-top:1.5rem;margin-bottom:0.75rem;color:var(--muted)'>Feature Importance</h3>" + fi_bars if fi_bars else ""}
        </div>"""

    def _build_validation_html(self) -> str:
        vr = self.state.validation_report
        if not vr:
            return ""
        qs = vr.get("quality_scores", {})
        flags = vr.get("flags", [])
        flags_html = ""
        if flags:
            for f in flags:
                cls = "flag-critical" if "CRITICAL" in f else "flag-warn"
                flags_html += f'<div class="flag {cls}">{f}</div>'
        else:
            flags_html = '<div class="flag flag-ok">All validation checks passed</div>'

        return f"""
        <div class="section">
          <h2>Validation Report</h2>
          <div class="grid">
            <div class="card">
              <div class="label">Raw Quality</div>
              <div class="value">{qs.get('raw', 0):.3f}</div>
            </div>
            <div class="card">
              <div class="label">Cleaned Quality</div>
              <div class="value">{qs.get('cleaned', 0):.3f}</div>
            </div>
            <div class="card">
              <div class="label">Δ Quality</div>
              <div class="value" style="color:{'var(--success)' if qs.get('delta', 0) >= 0 else 'var(--danger)'}">{qs.get('delta', 0):+.3f}</div>
            </div>
            <div class="card">
              <div class="label">Missing Reduced</div>
              <div class="value">{vr.get('missing_values', {}).get('pct_reduction', 0):.1f}%</div>
            </div>
          </div>
          {flags_html}
          <div class="summary-box" style="margin-top:1rem">{vr.get('validation_summary', '')}</div>
        </div>"""

    def _build_schema_html(self) -> str:
        profiles = self.state.column_profiles
        if not profiles:
            return ""
        rows = ""
        for col, p in list(profiles.items())[:30]:
            score_color = "var(--success)" if p.quality_score > 0.8 else ("var(--warn)" if p.quality_score > 0.5 else "var(--danger)")
            issues_txt = "; ".join(p.issues[:2])[:60] if p.issues else "—"
            rows += f"""
            <tr>
              <td><strong>{col}</strong></td>
              <td>{p.dtype_inferred}</td>
              <td>{p.missing_pct*100:.1f}%</td>
              <td>{p.unique_count:,}</td>
              <td>{p.cardinality}</td>
              <td style="color:{score_color};font-weight:600">{p.quality_score:.2f}</td>
              <td style="color:var(--muted);font-size:0.8rem">{issues_txt}</td>
            </tr>"""
        return f"""
        <div class="section">
          <h2>Column Schema ({len(profiles)} columns)</h2>
          <table>
            <thead><tr><th>Column</th><th>Type</th><th>Missing</th><th>Unique</th><th>Cardinality</th><th>Quality</th><th>Issues</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
        </div>"""

    def _build_lineage_html(self) -> str:
        log = self.state.transformation_log
        if not log:
            return ""
        rows = "".join(
            f"<tr><td>{i+1}</td><td>{t.agent}</td><td>{t.description}</td><td>{t.rows_before:,}</td><td>{t.rows_after:,}</td></tr>"
            for i, t in enumerate(log[:20])
        )
        return f"""
        <div class="section">
          <h2>Data Lineage ({len(log)} transformations)</h2>
          <table>
            <thead><tr><th>#</th><th>Agent</th><th>Description</th><th>Rows Before</th><th>Rows After</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
        </div>"""

    def _build_plots_html(self) -> str:
        if not self.state.plot_paths:
            return ""
        items = ""
        for path in self.state.plot_paths:
            import base64
            try:
                with open(path, "rb") as f:
                    img_b64 = base64.b64encode(f.read()).decode()
                label = Path(path).stem.replace("_", " ").title()
                items += f"""
                <div class="plot-item">
                  <img src="data:image/png;base64,{img_b64}" alt="{label}"/>
                  <div class="plot-label">{label}</div>
                </div>"""
            except Exception:
                pass
        return f"""
        <div class="section">
          <h2>Visualizations</h2>
          <div class="plots-grid">{items}</div>
        </div>"""