from datetime import datetime, timezone
import csv
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from model.predict import (
    DEFAULT_REVIEW_THRESHOLD,
    clean_input_text,
    load_artifacts,
)

PROCESSED_CSV = Path("data/processed_tickets.csv")
FEEDBACK_CSV = Path("data/feedback_log.csv")
FEEDBACK_COLUMNS = [
    "timestamp",
    "ticket_text",
    "predicted_label",
    "confidence",
    "corrected_label",
    "reviewer_notes",
    "review_required",
]


def get_prediction_explanation(
    text: str,
    threshold: float = DEFAULT_REVIEW_THRESHOLD,
    top_k: int = 4,
) -> dict[str, Any]:
    normalized = clean_input_text(text)
    model, vectorizer = load_artifacts()

    vec = vectorizer.transform([normalized])
    predicted_label = str(model.predict(vec)[0])

    probabilities: dict[str, float] = {}
    confidence = 1.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vec)[0]
        classes = [str(c) for c in model.classes_]
        probabilities = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        confidence = round(float(max(probs)), 4)

    review_required = bool(confidence < threshold)

    feature_names = vectorizer.get_feature_names_out()
    row_csr = vec.tocsr()
    indices = row_csr.indices
    values = row_csr.data

    class_idx = 0
    if hasattr(model, "classes_"):
        class_list = list(model.classes_)
        if predicted_label in class_list:
            class_idx = class_list.index(predicted_label)
        else:
            for idx_c, c in enumerate(class_list):
                if str(c) == predicted_label:
                    class_idx = idx_c
                    break

    weights = None
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        if coef.ndim == 1:
            weights = coef if class_idx == 1 else -coef
        elif coef.shape[0] == 1:
            weights = coef[0] if class_idx == 1 else -coef[0]
        else:
            weights = coef[class_idx]
    elif hasattr(model, "feature_log_prob_"):
        weights = np.asarray(model.feature_log_prob_[class_idx], dtype=float)

    scored_tokens: list[dict[str, Any]] = []
    for feat_idx, tfidf_val in zip(indices, values):
        token = str(feature_names[feat_idx])
        if weights is not None and feat_idx < len(weights):
            importance = round(float(tfidf_val * weights[feat_idx]), 4)
        else:
            importance = round(float(tfidf_val), 4)
        scored_tokens.append(
            {
                "token": token,
                "importance": importance,
                "tfidf_weight": round(float(tfidf_val), 4),
            }
        )

    scored_tokens.sort(key=lambda item: item["importance"], reverse=True)
    top_features = scored_tokens[: max(1, top_k)]

    return {
        "predicted_label": predicted_label,
        "confidence": confidence,
        "review_required": review_required,
        "review_threshold": threshold,
        "top_features": top_features,
        "probabilities": probabilities,
        "cleaned_text": normalized,
    }


def append_feedback_record(
    ticket_text: str,
    predicted_label: str,
    confidence: float,
    corrected_label: str | None = None,
    reviewer_notes: str | None = None,
    threshold: float = DEFAULT_REVIEW_THRESHOLD,
    feedback_path: Path = FEEDBACK_CSV,
) -> dict[str, Any]:
    feedback_path.parent.mkdir(parents=True, exist_ok=True)
    clean_corrected = (corrected_label or "").strip()
    clean_notes = (reviewer_notes or "").strip()
    conf_val = round(float(confidence), 4)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticket_text": str(ticket_text).strip(),
        "predicted_label": str(predicted_label).strip(),
        "confidence": conf_val,
        "corrected_label": clean_corrected,
        "reviewer_notes": clean_notes,
        "review_required": bool(conf_val < threshold),
    }

    file_exists = feedback_path.exists() and feedback_path.stat().st_size > 0
    with open(feedback_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FEEDBACK_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)

    return record


def load_recent_feedback(limit: int = 10, feedback_path: Path = FEEDBACK_CSV) -> list[dict[str, Any]]:
    if not feedback_path.exists() or feedback_path.stat().st_size == 0:
        return []
    df = pd.read_csv(feedback_path).fillna("")
    if df.empty:
        return []
    recent = df.tail(limit).iloc[::-1]
    return recent.to_dict(orient="records")


def run_validation_analysis(
    csv_path: Path = PROCESSED_CSV,
    threshold: float = DEFAULT_REVIEW_THRESHOLD,
) -> dict[str, Any]:
    if not csv_path.exists():
        return {
            "total_samples": 0,
            "overall_accuracy": 0.0,
            "low_confidence_count": 0,
            "review_threshold": threshold,
            "class_wise": [],
            "top_misclassifications": [],
            "sample_misclassifications": [],
        }

    df = pd.read_csv(csv_path)
    if "model_text" not in df.columns or "category" not in df.columns or df.empty:
        return {
            "total_samples": 0,
            "overall_accuracy": 0.0,
            "low_confidence_count": 0,
            "review_threshold": threshold,
            "class_wise": [],
            "top_misclassifications": [],
            "sample_misclassifications": [],
        }

    work = df.copy()
    work["model_text"] = work["model_text"].fillna("").astype(str)
    work["category"] = work["category"].fillna("general").astype(str).str.strip()
    work = work[work["model_text"].str.strip() != ""].reset_index(drop=True)

    if work.empty:
        return {
            "total_samples": 0,
            "overall_accuracy": 0.0,
            "low_confidence_count": 0,
            "review_threshold": threshold,
            "class_wise": [],
            "top_misclassifications": [],
            "sample_misclassifications": [],
        }

    correct_count = 0
    low_conf_count = 0
    per_class_stats: dict[str, dict[str, int]] = {}
    confusion_counts: dict[tuple[str, str], int] = {}
    misclassified_rows: list[dict[str, Any]] = []

    for _, row in work.iterrows():
        actual = str(row["category"]).strip()
        raw_text = str(row["model_text"])
        pred_info = get_prediction_explanation(raw_text, threshold=threshold, top_k=3)
        pred = str(pred_info["predicted_label"]).strip()
        conf = float(pred_info["confidence"])

        stats = per_class_stats.setdefault(actual, {"total": 0, "correct": 0})
        stats["total"] += 1

        if conf < threshold:
            low_conf_count += 1

        if pred == actual:
            correct_count += 1
            stats["correct"] += 1
        else:
            pair = (actual, pred)
            confusion_counts[pair] = confusion_counts.get(pair, 0) + 1
            misclassified_rows.append(
                {
                    "ticket_id": str(row.get("ticket_id", "")),
                    "ticket_text": raw_text[:120],
                    "actual_label": actual,
                    "predicted_label": pred,
                    "confidence": round(conf, 4),
                    "review_required": bool(conf < threshold),
                }
            )

    total_samples = len(work)
    overall_accuracy = round(correct_count / total_samples, 4) if total_samples else 0.0

    class_wise: list[dict[str, Any]] = []
    for label, counts in sorted(per_class_stats.items()):
        acc = round(counts["correct"] / counts["total"], 4) if counts["total"] else 0.0
        class_wise.append(
            {
                "category": label,
                "total": counts["total"],
                "correct": counts["correct"],
                "accuracy": acc,
            }
        )

    sorted_pairs = sorted(confusion_counts.items(), key=lambda item: item[1], reverse=True)
    top_misclassifications = [
        {"actual": pair[0], "predicted": pair[1], "count": count}
        for pair, count in sorted_pairs[:5]
    ]

    return {
        "total_samples": total_samples,
        "overall_accuracy": overall_accuracy,
        "low_confidence_count": low_conf_count,
        "review_threshold": threshold,
        "class_wise": class_wise,
        "top_misclassifications": top_misclassifications,
        "sample_misclassifications": misclassified_rows[:10],
    }