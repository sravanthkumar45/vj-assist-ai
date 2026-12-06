"""
VJ Assist AI - Day 2 Preprocessing Preview API
==============================================
1. Run preprocessing first to generate data/processed_tickets.csv:
       python preprocess.py

2. Start the FastAPI server:
       uvicorn app:app --reload

3. Preview the first 10 cleaned tickets:
       http://127.0.0.1:8000/tickets/preview
"""

from pathlib import Path
from fastapi import FastAPI, HTTPException
import pandas as pd

PROCESSED_CSV_PATH = Path("data/processed_tickets.csv")

app = FastAPI(title="VJ Assist AI - Ticket Preprocessing API")


@app.get("/tickets/preview")
def preview_tickets(limit: int = 10) -> dict:
    if not PROCESSED_CSV_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Processed tickets file not found. Run 'python preprocess.py' first.",
        )

    df = pd.read_csv(PROCESSED_CSV_PATH)
    preview_df = df.head(min(max(limit, 1), 10))
    records = preview_df.to_dict(orient="records")

    return {
        "count": len(records),
        "total_processed_tickets": len(df),
        "tickets": records,
    }