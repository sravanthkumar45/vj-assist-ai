from pathlib import Path
import pickle
import re
from typing import Any

MODEL_PATH = Path("artifacts/trained_model.pkl")
VECTORIZER_PATH = Path("artifacts/vectorizer.pkl")
DEFAULT_REVIEW_THRESHOLD = 0.60

_CACHED_MODEL: Any = None
_CACHED_VECTORIZER: Any = None


class ModelArtifactError(RuntimeError):
    """Raised when required model or vectorizer artifact files are missing or unreadable."""


class EmptyTicketTextError(ValueError):
    """Raised when ticket text is blank or contains no usable characters."""


def clean_input_text(text: str) -> str:
    cleaned = str(text or "").lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return " ".join(cleaned.split())


def load_artifacts(
    model_path: Path = MODEL_PATH,
    vectorizer_path: Path = VECTORIZER_PATH,
    force_reload: bool = False,
) -> tuple[Any, Any]:
    global _CACHED_MODEL, _CACHED_VECTORIZER

    if not force_reload and _CACHED_MODEL is not None and _CACHED_VECTORIZER is not None:
        return _CACHED_MODEL, _CACHED_VECTORIZER

    if not model_path.exists() or not vectorizer_path.exists():
        raise ModelArtifactError(
            "Model artifacts not found in 'artifacts/'. Run 'python train_model.py' first."
        )

    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        with open(vectorizer_path, "rb") as f:
            vectorizer = pickle.load(f)
    except Exception as exc:
        raise ModelArtifactError(f"Failed to load model artifacts: {exc}") from exc

    _CACHED_MODEL = model
    _CACHED_VECTORIZER = vectorizer
    return _CACHED_MODEL, _CACHED_VECTORIZER


def predict_ticket_category(
    text: str,
    threshold: float = DEFAULT_REVIEW_THRESHOLD,
) -> dict[str, Any]:
    normalized = clean_input_text(text)
    if not normalized:
        raise EmptyTicketTextError("Ticket text cannot be empty or whitespace-only.")

    model, vectorizer = load_artifacts()
    features = vectorizer.transform([normalized])
    predicted_label = str(model.predict(features)[0])

    probabilities: dict[str, float] = {}
    confidence = 1.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        classes = [str(c) for c in model.classes_]
        probabilities = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        confidence = round(float(max(probs)), 4)

    manual_review = bool(confidence < threshold)

    return {
        "predicted_label": predicted_label,
        "predicted_category": predicted_label,
        "confidence": confidence,
        "manual_review": manual_review,
        "review_threshold": threshold,
        "probabilities": probabilities,
        "cleaned_text": normalized,
    }