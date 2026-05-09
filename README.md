# 🧠 AutoEDA Pro — Autonomous Data Analysis System

> **Production-grade, enterprise-level agentic AI system for fully automated Exploratory Data Analysis**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-green.svg)](https://fastapi.tiangolo.com)
[![Groq](https://img.shields.io/badge/Groq-LLaMA3%2FMixtral-orange.svg)](https://groq.com)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

---

## ✨ What Is AutoEDA Pro?

AutoEDA Pro is a **multi-agent AI pipeline** that takes any raw dataset and autonomously:

1. **Profiles** schema, types, missing values, cardinality, quality score
2. **Cleans** with LLM-selected strategies — KNN/iterative imputation, IQR/Isolation Forest outlier treatment, smart encoding
3. **Validates** quality before vs after cleaning
4. **Analyzes** correlations, VIF, feature importance, class imbalance, baseline ML model
5. **Visualizes** 10+ chart types saved as high-resolution images
6. **Reports** HTML + JSON + text reports with AI-generated insights

All with **zero hardcoded rules** — every decision is made dynamically by the Orchestrator using ReAct-style reasoning.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   OrchestratorAgent                      │
│         (ReAct: Think → Act → Observe → Iterate)         │
└────────┬─────────────────────────────────────┬──────────┘
         │                                     │
         ▼                                     ▼
  ┌──────────────┐                    ┌──────────────────┐
  │   Profiling  │ ──────────────────▶│   Cleaning       │
  │   Agent      │                    │   Agent          │
  └──────────────┘                    └────────┬─────────┘
         │                                     │
         │                                     ▼
         │                            ┌──────────────────┐
         │                            │   Validation     │
         │                            │   Agent          │
         │                            └────────┬─────────┘
         │                                     │
         ▼                                     ▼
  ┌──────────────┐                    ┌──────────────────┐
  │   Analysis   │◀───────────────────│  Visualization   │
  │   Agent      │                    │   Agent          │
  └──────────────┘                    └──────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────┐
  │              PipelineState                  │
  │   (Shared Memory — All agents read/write)   │
  └─────────────────────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────────────────────┐
  │            ReportGenerator                  │
  │   HTML Report  │  JSON Insights  │  Text    │
  └─────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
autoeda_pro/
├── agents/
│   ├── base_agent.py           # Base class with retry logic + ReAct loop
│   ├── profiling_agent.py      # Schema inference, quality scoring
│   ├── cleaning_agent.py       # Dynamic imputation, outliers, encoding
│   ├── analysis_agent.py       # Correlations, VIF, feature importance, ML
│   ├── visualization_agent.py  # 10+ plot types, seaborn/matplotlib
│   ├── validation_agent.py     # Before/after quality comparison
│   └── orchestrator.py         # ReAct brain — controls pipeline flow
├── core/
│   ├── state.py                # Shared memory (PipelineState)
│   ├── llm_client.py           # Groq API client with retry + fallback
│   ├── config_loader.py        # YAML config + env overrides
│   ├── logger.py               # Structured JSON logging
│   └── pipeline_runner.py      # Main entry point
├── tools/
│   ├── data_loader.py          # CSV/Excel/JSON/TSV loader with chunking
│   └── report_generator.py     # HTML + TXT report generation
├── api/
│   └── main.py                 # FastAPI app (async, background jobs)
├── ui/
│   └── streamlit_app.py        # Streamlit frontend
├── config/
│   └── pipeline_config.yaml    # Full pipeline configuration
├── data/
│   └── generate_example.py     # Messy example dataset generator
├── tests/
│   └── test_pipeline.py        # Full test suite
├── artifacts/                  # Generated plots and visualizations
├── logs/                       # Structured JSON logs
├── reports/                    # Generated HTML, TXT, and JSON reports
├── run.py                      # CLI entry point
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .gitignore
└── .env.example
```

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/your-org/autoeda-pro.git
cd autoeda_pro

python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 2. Set Your Groq API Key

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
# Get your key at: https://console.groq.com
```

```bash
export GROQ_API_KEY="your_key_here"
```

### 3. Run Demo (Example Dataset)

```bash
python run.py --generate-example
```

This generates a messy 2000-row customer churn dataset and runs the full pipeline.

### 4. Run on Your Own Dataset

```bash
# CSV
python run.py --file data/my_data.csv --target price

# With natural language query
python run.py --file data/sales.csv --target revenue \
  --query "Which features drive revenue the most?"

# Excel
python run.py --file data/customers.xlsx
```

---

## 🌐 FastAPI Server

```bash
python run.py --api
# OR
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/analyze` | Upload dataset → async pipeline (returns run_id) |
| `POST` | `/analyze/sync` | Upload dataset → sync pipeline (waits for result) |
| `GET`  | `/status/{run_id}` | Poll job status |
| `GET`  | `/results/{run_id}` | Get full results |
| `GET`  | `/download/report/{run_id}` | Download HTML report |
| `GET`  | `/download/data/{run_id}` | Download cleaned CSV |
| `POST` | `/query` | Natural language Q&A on completed analysis |
| `GET`  | `/jobs` | List all pipeline jobs |
| `GET`  | `/health` | Health check |

### Example API Usage

```bash
# Upload and analyze
curl -X POST http://localhost:8000/analyze \
  -F "file=@data/example_dataset.csv" \
  -F "target_column=churn"

# Response: {"run_id": "abc12345", "status": "queued", ...}

# Poll status
curl http://localhost:8000/status/abc12345

# Get results
curl http://localhost:8000/results/abc12345

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"run_id": "abc12345", "query": "What are the top churn risk factors?"}'
```

---

## 🖥️ Streamlit UI

```bash
python run.py --ui
# OR
streamlit run ui/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

**UI Features:**
- Drag-and-drop dataset upload
- Configure target column + Groq API key in sidebar
- Natural language query input
- Live progress tracking
- Tabbed results: Insights | Schema | Validation | Plots | Lineage | Raw JSON
- One-click download of HTML report + cleaned CSV

---

## 🐳 Docker

```bash
# Build and run both API + UI
docker-compose up --build

# API: http://localhost:8000
# UI:  http://localhost:8501
# Docs: http://localhost:8000/docs
```

---

## ⚙️ Configuration

Edit `config/pipeline_config.yaml` to tune behavior:

```yaml
pipeline:
  chunk_size: 50000       # Rows per chunk for large files
  sample_size: 10000      # Sample size for heavy computations
  max_retries: 3          # Agent retry attempts

llm:
  model: "openai/gpt-oss-120b"
  fallback_model: "llama-3.3-70b-versatile"
  temperature: 0.1

agents:
  cleaning:
    outlier_method: "auto"      # auto, iqr, isolation_forest
    imputation_method: "auto"   # auto, mean, median, knn, iterative
    high_cardinality_threshold: 20
  analysis:
    auto_ml: true               # Train baseline model if target detected
    vif_threshold: 10.0
  visualization:
    sample_for_plots: 5000      # Sample large datasets for plot speed
```

---

## 🤖 Agent Details

### 1. DataProfilingAgent
- Infers data types using heuristics (numeric strings, datetime patterns)
- Detects missing value patterns, outlier estimates, cardinality
- Computes per-column quality scores (0–1)
- LLM pass for semantic type detection + target column identification
- Output: structured `ColumnProfile` objects + quality score

### 2. DataCleaningAgent
- **LLM decides cleaning strategy** per column (no hardcoded rules)
- Imputation: mean, median, KNN, IterativeImputer, mode, constant
- Outliers: IQR capping or Isolation Forest (batch)
- Encoding: one-hot (low cardinality), label encoding (high cardinality)
- Text normalization: strip, lowercase, whitespace cleanup
- Versioned datasets: `raw_v1` → `cleaned_v1`
- Full data lineage tracking

### 3. ValidationAgent
- Before/after comparison: missing values, duplicates, numeric stats
- Quality score delta (flags degradation > 5%)
- Outlier reduction verification
- LLM-generated validation summary

### 4. AdvancedAnalysisAgent
- Pearson, Spearman, Kendall correlations with top-pair extraction
- VIF (variance inflation factor) for multicollinearity detection
- Skewness analysis with threshold flagging
- Class imbalance detection + SMOTE recommendation
- Random Forest feature importance
- GradientBoosting baseline model (classification or regression, auto-detected)
- LLM-generated human-readable insight summary

### 5. VisualizationAgent
- Missing value bar charts
- Numeric distribution histograms (mean/median overlay)
- Pearson correlation heatmap
- Categorical value count bar charts
- Pairplot (sampled, with target hue)
- Target distribution analysis (classification pie + regression histogram)
- Outlier boxplots (z-normalized)
- Time-series line charts (if datetime columns exist)
- Feature importance bar chart
- Before/After cleaning comparison

### 6. OrchestratorAgent (ReAct)
- **Think**: LLM decides whether to run/skip/retry each agent
- **Act**: Instantiates and runs the agent
- **Observe**: Checks results, quality flags, and errors
- **Iterate**: Retries failed agents up to `max_retries`
- Deterministic fallback logic when LLM is unavailable

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=. --cov-report=html

# Run specific test class
pytest tests/test_pipeline.py::TestFullPipeline -v

# Quick smoke test (no LLM required)
GROQ_API_KEY="" pytest tests/test_pipeline.py::TestGroqClient -v
```

---

## 📦 Outputs

After a successful run:

```
data/
  cleaned_v1.csv              ← cleaned dataset

reports/
  summary.html                ← interactive HTML report (embedded plots)
  summary.txt                 ← plain text report
  insights.json               ← full structured insights

artifacts/plots/
  01_missing_values.png
  02_distributions.png
  03_correlation_heatmap.png
  04_categoricals.png
  05_pairplot.png
  06_target_analysis.png
  07_boxplots.png
  08_timeseries.png           ← if datetime columns exist
  09_feature_importance.png   ← if target column exists
  10_before_after_cleaning.png

logs/
  pipeline.log                ← structured JSON logs
```

---

## 🔧 Extending AutoEDA Pro

### Add a Custom Agent

```python
# agents/my_agent.py
from agents.base_agent import BaseAgent

class MyCustomAgent(BaseAgent):
    name = "MyCustomAgent"

    def _execute(self):
        df = self.state.get_cleaned()
        # ... your logic ...
        return {"my_output": result}
```

Register it in the Orchestrator:

```python
# agents/orchestrator.py
AGENT_ORDER = [..., "MyCustomAgent"]
_agent_map = {..., "MyCustomAgent": MyCustomAgent}
```

### Use Your Own LLM

Replace `GroqClient` with any OpenAI-compatible client — just match the `.complete()` interface in `core/llm_client.py`.

---

## 🔥 Performance

| Dataset Size | Approx. Time | Memory |
|-------------|--------------|--------|
| 10K rows    | ~30s         | ~200MB |
| 100K rows   | ~90s         | ~500MB |
| 1M rows     | ~5-8 min     | ~2GB   |

Tips for large datasets:
- Set `chunk_size: 100000` in config
- Enable `sample_size: 20000` for analysis/plots
- Use Polars for pre-processing (planned feature)

---

## 🛡️ Security Notes

- Never commit `.env` files — use `.env.example` as template
- Groq API key is passed at runtime, never stored in code
- For production, use environment variable injection (Docker secrets, K8s secrets)

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Built With

- [Groq](https://groq.com) — Ultra-fast LLM inference (LLaMA3, Mixtral)
- [FastAPI](https://fastapi.tiangolo.com) — Async API framework
- [Streamlit](https://streamlit.io) — Frontend UI
- [Scikit-learn](https://scikit-learn.org) — ML and imputation
- [Pandas](https://pandas.pydata.org) / [Polars](https://pola.rs) — Data processing
- [Seaborn](https://seaborn.pydata.org) / [Matplotlib](https://matplotlib.org) — Visualization
- [Rich](https://rich.readthedocs.io) — Beautiful CLI output
