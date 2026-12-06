from pathlib import Path
from typing import List

import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import HealthResponse, TicketResponse

app = FastAPI(title="VJ Assist AI API")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "tickets.csv"

tickets_df = pd.DataFrame()


@app.on_event("startup")
def load_ticket_data() -> None:
    global tickets_df
    df = pd.read_csv(DATA_PATH)
    tickets_df = df.fillna("")


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="running",
        service="VJ Assist AI API",
        total_tickets_loaded=len(tickets_df),
    )


@app.get("/tickets", response_model=List[TicketResponse])
def get_all_tickets() -> List[dict]:
    if tickets_df.empty:
        return []
    return tickets_df.to_dict(orient="records")


@app.get("/tickets/{ticket_id}", response_model=TicketResponse)
def get_ticket_by_id(ticket_id: str) -> dict:
    matched = tickets_df[
        tickets_df["ticket_id"].str.upper() == ticket_id.strip().upper()
    ]
    if matched.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Ticket with ID '{ticket_id}' was not found.",
        )
    return matched.iloc[0].to_dict()