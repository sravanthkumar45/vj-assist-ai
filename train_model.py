from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import pickle
import uuid
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from evaluation import evaluate_predictions, save_evaluation_artifacts

PROCESSED_CSV = Path("data/processed_tickets.csv")
ARTIFACTS_DIR = Path("artifacts")
REPORTS_DIR = Path("reports")
EXPERIMENTS_FILE = REPORTS_DIR / "experiments.json"
CONFIDENCE_THRESHOLD = 0.60


def load_training_data(csv_path: Path = PROCESSED_CSV) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at '{csv_path}'. Run 'python preprocess.py' first."
        )

    df = pd.read_csv(csv_path)
    required = ["model_text", "category"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in processed data: {', '.join(missing)}")

    cleaned = df.copy()
    cleaned["model_text"] = cleaned["model_text"].fillna("").astype(str).str.strip()
    cleaned["category"] = cleaned["category"].fillna("general").astype(str).str.strip()
    cleaned = cleaned[cleaned["model_text"] != ""].reset_index(drop=True)

    if len(cleaned) < 5:
        raise ValueError("Not enough non-empty ticket rows to train a model.")

    return cleaned


def build_classifier(model_type: str):
    key = model_type.strip().lower()
    if key in ("nb", "naive_bayes", "multinomial_nb"):
        return "MultinomialNB", MultinomialNB(alpha=0.5)
    return "LogisticRegression", LogisticRegression(max_iter=1000, random_state=42)


def append_experiment_record(record: dict, experiments_path: Path = EXPERIMENTS_FILE) -> Path:
    experiments_path.parent.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []

    if experiments_path.exists():
        try:
            with open(experiments_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    history = loaded
        except json.JSONDecodeError:
            history = []

    history.append(record)
    with open(experiments_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return experiments_path


def train_and_evaluate(
    model_type: str = "logreg",
    notes: str = "",
    csv_path: Path = PROCESSED_CSV,
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    df = load_training_data(csv_path)

    X_raw = df["model_text"]
    y = df["category"]

    class_counts = y.value_counts()
    can_stratify = (
        len(df) >= 10
        and class_counts.min() >= 2
        and (len(df) * 0.2) >= len(class_counts)
    )
    stratify_arg = y if can_stratify else None

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_arg,
    )

    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1)
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    algorithm_name, classifier = build_classifier(model_type)
    classifier.fit(X_train, y_train)

    y_pred = classifier.predict(X_test)
    probs = classifier.predict_proba(X_test) if hasattr(classifier, "predict_proba") else None
    label_names = sorted(set(y.astype(str)) | set(str(c) for c in classifier.classes_))

    metadata = {
        "algorithm": algorithm_name,
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train_text)),
        "test_rows": int(len(X_test_text)),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "notes": notes or f"Baseline {algorithm_name} with TF-IDF (1,2)-grams",
    }

    eval_result = evaluate_predictions(
        y_true=y_test,
        y_pred=y_pred,
        labels=label_names,
        probabilities=probs,
        metadata=metadata,
    )
    metrics_path, cm_path = save_evaluation_artifacts(eval_result, reports_dir=reports_dir)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_file = artifacts_dir / "trained_model.pkl"
    vec_file = artifacts_dir / "vectorizer.pkl"

    with open(model_file, "wb") as f:
        pickle.dump(classifier, f)
    with open(vec_file, "wb") as f:
        pickle.dump(vectorizer, f)

    run_record = {
        "run_id": f"run_{uuid.uuid4().hex[:8]}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "algorithm": algorithm_name,
        "dataset_size": int(len(df)),
        "train_test_split": {"train_rows": int(len(X_train_text)), "test_rows": int(len(X_test_text))},
        "preprocessing_summary": "Lowercase, punctuation removal, whitespace normalization, TF-IDF unigrams+bigrams",
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "metrics": eval_result["overall"],
        "notes": metadata["notes"],
    }
    exp_path = append_experiment_record(run_record, experiments_path=reports_dir / "experiments.json")

    overall = eval_result["overall"]
    print(f"Run ID: {run_record['run_id']} | Algorithm: {algorithm_name}")
    print(f"Dataset rows: {len(df)} (Train: {len(X_train_text)}, Test: {len(X_test_text)})")
    print(
        f"Accuracy: {overall['accuracy']:.4f} | "
        f"Macro Precision: {overall['macro_precision']:.4f} | "
        f"Macro Recall: {overall['macro_recall']:.4f} | "
        f"Macro F1: {overall['macro_f1']:.4f}"
    )
    print(f"Saved: {model_file}, {vec_file}, {metrics_path}, {cm_path}, {exp_path}")

    return run_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate VJ Assist AI baseline model")
    parser.add_argument(
        "--model",
        default="logreg",
        choices=["logreg", "nb"],
        help="Classifier algorithm: 'logreg' (LogisticRegression) or 'nb' (MultinomialNB)",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Optional description of this training run",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(model_type=args.model, notes=args.notes)