"""
VJ Assist AI - Day 3 Ticket Classification API
==============================================
1. Train the baseline model and save artifacts:
       python train_model.py

2. Start the FastAPI server:
       uvicorn predict_app:app --reload

3. Test POST /predict using the test script:
       python test_predict.py
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from model.predict import (
    EmptyTicketTextError,
    ModelArtifactError,
    predict_ticket_category,
)

app = FastAPI(title="VJ Assist AI - Smart Support Ticket Classifier")


class TicketPredictRequest(BaseModel):
    text: str = Field(..., description="Support ticket subject and/or description")


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": "Invalid request payload",
            "details": "Request body must be valid JSON containing a 'text' string field.",
        },
    )


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "service": "vj-assist-ai-classifier"}


@app.post("/predict")
def predict_endpoint(payload: TicketPredictRequest) -> dict:
    try:
        result = predict_ticket_category(payload.text)
        return {
            "predicted_category": result["predicted_category"],
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
        }
    except EmptyTicketTextError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelArtifactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc