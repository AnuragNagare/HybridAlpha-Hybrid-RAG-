"""
main.py
FastAPI backend for Financial RAG Analyzer.
Handles ingestion requests, RAG queries, and serves the custom frontend.
"""

import os
from fastapi import FastAPI, Request, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import List, Optional

# Core imports
from ingestion.edgar_fetcher import fetch_company_filings
from ingestion.pdf_parser import parse_all_filings
from processing.chunker import chunk_all_sections
from processing.extractor import extract_and_store
from storage.vector_store import ingest_chunks, get_store_stats
from storage.structured_store import get_available_tickers, get_available_metrics, get_multi_metric_snapshot
from rag.router import route_query
from rag.chain import generate_answer
from analytics.chart_generator import generate_dashboard

app = FastAPI(title="Financial RAG Analyzer API")

# Setup templates and static files
templates = Jinja2Templates(directory=".")

@app.get('/favicon.ico', include_in_schema=False)
async def favicon():
    """Handle favicon requests to prevent 404 logs."""
    return FileResponse(os.path.join(".", "static", "favicon.ico")) if os.path.exists("./static/favicon.ico") else JSONResponse(content={})

# ─── Models ───────────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    ticker: str
    num_filings: int = 4

class QueryRequest(BaseModel):
    question: str
    ticker: str

# ─── State ────────────────────────────────────────────────────────────────────

# In-memory status tracking for background tasks
ingestion_status = {}

# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
async def get_index(request: Request):
    """Serve the main UI."""
    tickers = get_available_tickers()
    return templates.TemplateResponse("index.html", {"request": request, "tickers": tickers})

@app.get("/api/tickers")
async def list_tickers():
    """Return a list of already ingested tickers."""
    return {"tickers": get_available_tickers()}

@app.post("/api/ingest")
async def start_ingestion(request: IngestRequest, background_tasks: BackgroundTasks):
    """Trigger the ingestion pipeline as a background task."""
    ticker = request.ticker.strip().upper()
    if not ticker:
        raise HTTPException(status_code=400, detail="Ticker is required")
    
    ingestion_status[ticker] = {"status": "starting", "progress": 0, "message": "Starting ingestion..."}
    
    background_tasks.add_task(run_ingestion_pipeline, ticker, request.num_filings)
    
    return {"message": f"Ingestion started for {ticker}", "ticker": ticker}

@app.get("/api/ingest/status/{ticker}")
async def get_ingestion_status(ticker: str):
    """Check the status of a background ingestion task."""
    status = ingestion_status.get(ticker.upper(), {"status": "not_found", "message": "No active task found"})
    return status

@app.post("/api/ask")
async def ask_question(request: QueryRequest):
    """Run the full RAG pipeline."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question is required")
    
    try:
        decision = route_query(request.question, default_ticker=request.ticker)
        result = generate_answer(decision)
        
        # Add tickers list for common UI updates
        result["available_tickers"] = get_available_tickers()
        
        return result
    except Exception as e:
        print(f"Error in /api/ask: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/dashboard/{ticker}")
async def get_dashboard(ticker: str):
    """Get all metrics and chart data for the dashboard."""
    ticker = ticker.upper()
    try:
        metrics = get_available_metrics(ticker)
        snapshot = get_multi_metric_snapshot(ticker)
        
        # Format snapshot for easy JS consumption
        snapshot_dict = snapshot.to_dict("records") if not snapshot.empty else []
        
        return {
            "ticker": ticker,
            "metrics": metrics,
            "snapshot": snapshot_dict
        }
    except Exception as e:
         raise HTTPException(status_code=500, detail=str(e))

# ─── Background Pipeline ──────────────────────────────────────────────────────

async def run_ingestion_pipeline(ticker: str, num_filings: int):
    """The synchronous ingestion pipeline wrapper."""
    try:
        ingestion_status[ticker] = {"status": "running", "progress": 10, "message": "Fetching filings..."}
        filings = fetch_company_filings(ticker, ["10-K", "10-Q"], count_per_type=num_filings)
        
        if not filings:
            ingestion_status[ticker] = {"status": "failed", "progress": 100, "message": "No filings found."}
            return

        ingestion_status[ticker] = {"status": "running", "progress": 30, "message": "Parsing sections..."}
        sections = parse_all_filings(filings)

        ingestion_status[ticker] = {"status": "running", "progress": 50, "message": "Chunking and extracting..."}
        chunks = chunk_all_sections(sections)
        extract_and_store(sections)

        ingestion_status[ticker] = {"status": "running", "progress": 80, "message": "Ingesting to vector store..."}
        ingest_chunks(chunks)

        ingestion_status[ticker] = {
            "status": "completed", 
            "progress": 100, 
            "message": f"Successfully ingested {ticker}",
            "summary": {
                "filings": len(filings),
                "sections": len(sections),
                "chunks": len(chunks)
            }
        }
    except Exception as e:
        print(f"Ingestion failed for {ticker}: {e}")
        ingestion_status[ticker] = {"status": "failed", "progress": 100, "message": str(e)}

# ─── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
