"""
VJ Assist AI - Smart Support Ticket Classifier API (Day 3, Day 4 & Day 5)
========================================================================
Endpoints:
- POST /predict          : Predict category, confidence, review_required, and top_features
- POST /feedback        : Log reviewer feedback / corrections to data/feedback_log.csv
- GET  /analysis/summary : Validation accuracy, class-wise metrics, and misclassifications
- GET  /dashboard       : Plain HTML error analysis & feedback review dashboard
"""

import html
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from explainability import (
    append_feedback_record,
    get_prediction_explanation,
    load_recent_feedback,
    run_validation_analysis,
)
from model.predict import (
    DEFAULT_REVIEW_THRESHOLD,
    EmptyTicketTextError,
    ModelArtifactError,
    clean_input_text,
)

REVIEW_THRESHOLD = DEFAULT_REVIEW_THRESHOLD

app = FastAPI(title="VJ Assist AI - Smart Support Ticket Classifier")


class TicketPredictRequest(BaseModel):
    text: str = Field(..., description="Support ticket subject and/or description")


class FeedbackRequest(BaseModel):
    ticket_text: str = Field(..., description="Original support ticket text")
    predicted_label: str = Field(..., description="Model predicted category")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence score")
    corrected_label: Optional[str] = Field(default=None, description="Optional human-corrected label")
    reviewer_notes: Optional[str] = Field(default=None, description="Optional reviewer notes")


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": "Invalid request payload",
            "details": "Request body must be valid JSON with required fields.",
        },
    )


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "service": "vj-assist-ai-classifier",
        "review_threshold": REVIEW_THRESHOLD,
    }


@app.post("/predict")
def predict_endpoint(payload: TicketPredictRequest) -> dict:
    if not clean_input_text(payload.text):
        raise HTTPException(
            status_code=400,
            detail="Ticket text cannot be empty or whitespace-only.",
        )
    try:
        explanation = get_prediction_explanation(
            payload.text,
            threshold=REVIEW_THRESHOLD,
            top_k=4,
        )
        return {
            "predicted_label": explanation["predicted_label"],
            "predicted_category": explanation["predicted_label"],
            "confidence": explanation["confidence"],
            "review_required": explanation["review_required"],
            "manual_review": explanation["review_required"],
            "top_features": explanation["top_features"],
            "probabilities": explanation["probabilities"],
        }
    except ModelArtifactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/feedback")
def feedback_endpoint(payload: FeedbackRequest) -> dict:
    if not payload.ticket_text.strip():
        raise HTTPException(status_code=400, detail="ticket_text cannot be blank.")
    if not payload.predicted_label.strip():
        raise HTTPException(status_code=400, detail="predicted_label cannot be blank.")

    record = append_feedback_record(
        ticket_text=payload.ticket_text,
        predicted_label=payload.predicted_label,
        confidence=payload.confidence,
        corrected_label=payload.corrected_label,
        reviewer_notes=payload.reviewer_notes,
        threshold=REVIEW_THRESHOLD,
    )
    return {"status": "logged", "record": record}


@app.get("/analysis/summary")
def analysis_summary_endpoint() -> dict:
    try:
        return run_validation_analysis(threshold=REVIEW_THRESHOLD)
    except ModelArtifactError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_endpoint() -> HTMLResponse:
    try:
        summary = run_validation_analysis(threshold=REVIEW_THRESHOLD)
        recent_feedback = load_recent_feedback(limit=10)
    except ModelArtifactError as exc:
        err_html = (
            f"<html><body><h2>Model Artifacts Missing</h2><p>{html.escape(str(exc))}</p></body></html>"
        )
        return HTMLResponse(content=err_html, status_code=503)

    class_rows = "".join(
        f"<tr>"
        f"<td>{html.escape(str(row['category']))}</td>"
        f"<td>{row['total']}</td>"
        f"<td>{row['correct']}</td>"
        f"<td>{row['accuracy']:.2%}</td>"
        f"</tr>"
        for row in summary.get("class_wise", [])
    ) or "<tr><td colspan='4'>No class metrics available</td></tr>"

    misclass_rows = "".join(
        f"<tr>"
        f"<td>{html.escape(str(item['ticket_text']))}</td>"
        f"<td>{html.escape(str(item['actual_label']))}</td>"
        f"<td>{html.escape(str(item['predicted_label']))}</td>"
        f"<td>{item['confidence']:.4f}</td>"
        f"<td>{'Yes' if item['review_required'] else 'No'}</td>"
        f"</tr>"
        for item in summary.get("sample_misclassifications", [])
    ) or "<tr><td colspan='5'>No misclassifications in validation set</td></tr>"

    feedback_rows = "".join(
        f"<tr>"
        f"<td>{html.escape(str(fb.get('timestamp', ''))[:19])}</td>"
        f"<td>{html.escape(str(fb.get('ticket_text', ''))[:80])}</td>"
        f"<td>{html.escape(str(fb.get('predicted_label', '')))}</td>"
        f"<td>{html.escape(str(fb.get('confidence', '')))}</td>"
        f"<td>{html.escape(str(fb.get('corrected_label', '')) or '-')}</td>"
        f"<td>{html.escape(str(fb.get('reviewer_notes', '')) or '-')}</td>"
        f"</tr>"
        for fb in recent_feedback
    ) or "<tr><td colspan='6'>No feedback logged yet</td></tr>"

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>VJ Assist AI - Error Analysis Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f7f8fa; color: #1f2937; }}
    h1, h2 {{ margin-bottom: 8px; }}
    .cards {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 24px; }}
    .card {{ background: #fff; border: 1px solid #d1d5db; border-radius: 8px; padding: 14px 18px; min-width: 170px; }}
    .metric {{ font-size: 22px; font-weight: bold; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; margin-bottom: 24px; }}
    th, td {{ border: 1px solid #d1d5db; padding: 8px 10px; text-align: left; font-size: 14px; }}
    th {{ background: #e5e7eb; }}
  </style>
</head>
<body>
  <h1>VJ Assist AI - Error Analysis &amp; Review Dashboard</h1>
  <p>Manual review threshold: <strong>{summary.get("review_threshold", REVIEW_THRESHOLD):.2f}</strong></p>

  <div class="cards">
    <div class="card"><div>Validation Samples</div><div class="metric">{summary.get("total_samples", 0)}</div></div>
    <div class="card"><div>Overall Accuracy</div><div class="metric">{float(summary.get("overall_accuracy", 0.0)):.2%}</div></div>
    <div class="card"><div>Low-Confidence Cases</div><div class="metric">{summary.get("low_confidence_count", 0)}</div></div>
  </div>

  <h2>Class-Wise Performance</h2>
  <table>
    <thead><tr><th>Category</th><th>Samples</th><th>Correct</th><th>Accuracy</th></tr></thead>
    <tbody>{class_rows}</tbody>
  </table>

  <h2>Sample Misclassifications &amp; Low-Confidence Cases</h2>
  <table>
    <thead><tr><th>Ticket Text</th><th>Actual</th><th>Predicted</th><th>Confidence</th><th>Review Required</th></tr></thead>
    <tbody>{misclass_rows}</tbody>
  </table>

  <h2>Recent Logged Feedback</h2>
  <table>
    <thead><tr><th>Timestamp (UTC)</th><th>Ticket Text</th><th>Predicted</th><th>Confidence</th><th>Corrected Label</th><th>Notes</th></tr></thead>
    <tbody>{feedback_rows}</tbody>
  </table>
</body>
</html>"""
    return HTMLResponse(content=page, status_code=200)