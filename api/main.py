"""
AutoEDA Pro — FastAPI Application
Endpoints: upload dataset, run pipeline, get results, download reports.
"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from core.pipeline_runner import AutoEDAPipeline

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="AutoEDA Pro API",
    description="Autonomous Data Analysis System — multi-agent EDA pipeline",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job store (replace with Redis for production)
_jobs: Dict[str, Dict[str, Any]] = {}

pipeline = AutoEDAPipeline()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class JobStatus(BaseModel):
    run_id: str
    status: str
    created_at: float
    duration_seconds: Optional[float] = None
    summary: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class PipelineResponse(BaseModel):
    run_id: str
    status: str
    message: str


# ---------------------------------------------------------------------------
# Background task
# ---------------------------------------------------------------------------

def _run_pipeline_task(
    run_id: str,
    file_bytes: bytes,
    file_name: str,
    target_column: Optional[str],
    query: Optional[str],
) -> None:
    try:
        _jobs[run_id]["status"] = "running"
        result = pipeline.run(
            file_bytes=file_bytes,
            file_name=file_name,
            target_column=target_column,
            natural_language_query=query,
        )
        _jobs[run_id].update({
            "status": result.get("status", "completed"),
            "result": result,
            "duration_seconds": result.get("duration_seconds"),
            "completed_at": time.time(),
        })
    except Exception as e:
        _jobs[run_id].update({
            "status": "failed",
            "error": str(e),
            "completed_at": time.time(),
        })


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def root():
    return """
    <!DOCTYPE html>
    <html><head><title>AutoEDA Pro</title>
    <style>body{font-family:monospace;background:#0d0f14;color:#e2e8f0;display:flex;align-items:center;justify-content:center;height:100vh;margin:0}
    .box{text-align:center}.title{font-size:2rem;color:#00d4aa;font-weight:bold}
    a{color:#7c6ff7;text-decoration:none;margin:0 1rem}a:hover{text-decoration:underline}
    .sub{color:#64748b;margin-top:0.5rem}</style>
    </head><body><div class="box">
    <div class="title">🧠 AutoEDA Pro</div>
    <div class="sub">Autonomous Data Analysis System</div>
    <div style="margin-top:1.5rem">
      <a href="/docs">📖 API Docs</a>
      <a href="/redoc">📋 ReDoc</a>
      <a href="/health">❤️ Health</a>
    </div>
    </div></body></html>
    """


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "AutoEDA Pro",
        "groq_configured": bool(os.getenv("GROQ_API_KEY")),
        "active_jobs": len([j for j in _jobs.values() if j["status"] == "running"]),
    }


@app.post("/analyze", response_model=PipelineResponse)
async def analyze(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    target_column: Optional[str] = Form(None),
    query: Optional[str] = Form(None),
):
    """
    Upload a dataset and start the AutoEDA pipeline.
    Supported formats: CSV, Excel (.xlsx), JSON, TSV.
    Returns a run_id to poll for results.
    """
    allowed_extensions = {".csv", ".xlsx", ".xls", ".json", ".tsv", ".jsonl"}
    ext = Path(file.filename or "").suffix.lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format: {ext}. Allowed: {allowed_extensions}",
        )

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    # Create job
    from core.state import PipelineState
    tmp_state = PipelineState()
    run_id = tmp_state.run_id

    _jobs[run_id] = {
        "run_id": run_id,
        "status": "queued",
        "file_name": file.filename,
        "created_at": time.time(),
    }

    background_tasks.add_task(
        _run_pipeline_task,
        run_id=run_id,
        file_bytes=file_bytes,
        file_name=file.filename or "dataset.csv",
        target_column=target_column,
        query=query,
    )

    return PipelineResponse(
        run_id=run_id,
        status="queued",
        message=f"Pipeline started. Poll /status/{run_id} for results.",
    )


@app.post("/analyze/sync")
async def analyze_sync(
    file: UploadFile = File(...),
    target_column: Optional[str] = Form(None),
    query: Optional[str] = Form(None),
):
    """
    Synchronous analysis — waits for completion and returns full results.
    Use for small datasets; prefer /analyze for large files.
    """
    file_bytes = await file.read()
    result = pipeline.run(
        file_bytes=file_bytes,
        file_name=file.filename or "dataset.csv",
        target_column=target_column,
        natural_language_query=query,
    )
    return JSONResponse(content=result)


@app.get("/status/{run_id}", response_model=JobStatus)
async def get_status(run_id: str):
    """Poll pipeline status for a given run_id."""
    job = _jobs.get(run_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {run_id} not found")
    return JobStatus(
        run_id=run_id,
        status=job["status"],
        created_at=job["created_at"],
        duration_seconds=job.get("duration_seconds"),
        summary=job.get("result", {}).get("summary"),
        error=job.get("error"),
    )


@app.get("/results/{run_id}")
async def get_results(run_id: str):
    """Get full pipeline results for a completed job."""
    job = _jobs.get(run_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {run_id} not found")
    if job["status"] not in ("completed", "partial"):
        raise HTTPException(
            status_code=status.HTTP_202_ACCEPTED,
            detail=f"Job still {job['status']}",
        )
    return JSONResponse(content=job.get("result", {}))


@app.get("/download/report/{run_id}")
async def download_html_report(run_id: str):
    """Download HTML report for a completed job."""
    report_path = Path("reports") / "summary.html"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(
        str(report_path),
        media_type="text/html",
        filename=f"autoeda_report_{run_id}.html",
    )


@app.get("/download/data/{run_id}")
async def download_cleaned_data(run_id: str):
    """Download cleaned CSV dataset."""
    data_path = Path("data") / "cleaned_v1.csv"
    if not data_path.exists():
        raise HTTPException(status_code=404, detail="Cleaned data not found")
    return FileResponse(
        str(data_path),
        media_type="text/csv",
        filename=f"cleaned_data_{run_id}.csv",
    )


@app.get("/jobs")
async def list_jobs():
    """List all pipeline jobs."""
    return [
        {
            "run_id": j["run_id"],
            "status": j["status"],
            "file_name": j.get("file_name"),
            "created_at": j["created_at"],
        }
        for j in _jobs.values()
    ]


@app.delete("/jobs/{run_id}")
async def delete_job(run_id: str):
    """Remove a job from history."""
    if run_id not in _jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    del _jobs[run_id]
    return {"deleted": run_id}


# ---------------------------------------------------------------------------
# Natural Language Query endpoint
# ---------------------------------------------------------------------------

class NLQueryRequest(BaseModel):
    run_id: str
    query: str


@app.post("/query")
async def natural_language_query(req: NLQueryRequest):
    """
    Ask a natural language question about a completed analysis.
    Example: "What are the most important features?"
    """
    job = _jobs.get(req.run_id)
    if not job or job["status"] not in ("completed", "partial"):
        raise HTTPException(status_code=404, detail="Completed job not found")

    result = job.get("result", {})
    insights = result.get("insights", {})
    schema = result.get("schema", {})
    summary = result.get("summary", {})

    context = json.dumps({
        "dataset_summary": summary,
        "top_features": list(insights.get("feature_importance", {}).keys())[:10],
        "human_summary": insights.get("human_summary", ""),
        "baseline_model": insights.get("baseline_model", {}),
        "schema_snippet": {k: v for k, v in list(schema.get("columns", {}).items())[:10]},
    }, indent=2)

    from core.llm_client import GroqClient
    llm = pipeline.llm
    response = llm.complete(
        messages=[{
            "role": "user",
            "content": f"Dataset Analysis Context:\n{context}\n\nUser Question: {req.query}\n\nAnswer concisely and accurately:"
        }],
        system_prompt="You are a data science expert. Answer questions about the dataset analysis accurately and helpfully.",
    )
    return {"run_id": req.run_id, "query": req.query, "answer": response}


# ---------------------------------------------------------------------------
# Dev runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
