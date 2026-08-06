import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from adcausal.config import DEFAULT_RESULTS_PATH

STATE: dict = {"results": None}


def _results_path() -> Path:
    override = os.environ.get("ADCAUSAL_RESULTS_PATH")
    return Path(override) if override else DEFAULT_RESULTS_PATH


def _load_results() -> None:
    path = _results_path()
    if path.exists():
        with open(path) as f:
            STATE["results"] = json.load(f)
    else:
        STATE["results"] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_results()
    yield


app = FastAPI(
    title="Ad Campaign Causal Impact API",
    version="0.1.0",
    description="Serves the causal-impact and targeting-analysis results computed by scripts/run_pipeline.py",
    lifespan=lifespan,
)


def _require_results() -> dict:
    if STATE["results"] is None:
        raise HTTPException(
            status_code=404,
            detail="No results loaded. Run scripts/run_pipeline.py first.",
        )
    return STATE["results"]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "results_loaded": STATE["results"] is not None}


@app.get("/results/primary")
def primary() -> dict:
    return _require_results()["primary_test"]


@app.get("/results/power")
def power() -> dict:
    return _require_results()["power_analysis"]


@app.get("/results/business")
def business() -> list:
    return _require_results()["business_impact"]


@app.get("/results/segments")
def segments() -> dict:
    results = _require_results()
    return {
        "segments": results["segments"],
        "correction_summary": results["correction_summary"],
    }


@app.get("/results/recommendation")
def recommendation() -> dict:
    return _require_results()["targeting_recommendation"]
