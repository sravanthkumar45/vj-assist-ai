"""
VJ Assist AI - Smart Support Ticket Classifier API (Day 3 & Day 4)
==================================================================
1. Train & evaluate baseline runs:
       python train_model.py --model logreg --notes "Baseline LogisticRegression"
       python train_model.py --model nb --notes "Comparison MultinomialNB"

2. Compare logged runs by Macro F1:
       python compare_runs.py

3. Start FastAPI server:
       uvicorn predict_app:app --reload

4. Test POST /predict (clear & vague tickets):
       python test_predict.py
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from model.predict import (
    DEFAULT_REVIEW_THRESHOLD,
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
            "details": "Request body must be valid JSON containing a non-empty 'text' string field.",
        },
    )


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "service": "vj-assist-ai-classifier",
        "manual_review_threshold": DEFAULT_REVIEW_THRESHOLD,
    }


@app.post("/predict")
def predict_endpoint(payload: TicketPredictRequest) -> dict:
    try:
        result = predict_ticket_category(payload.text, threshold=DEFAULT_REVIEW_THRESHOLD)
        return {
            "predicted_label": result["predicted_label"],
            "predicted_category": result["predicted_category"],
            "confidence": result["confidence"],
            "manual_review": result["manual_review"],
            "probabilities": result["probabilities"],
        }
    except EmptyTicketTextError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelArtifactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc