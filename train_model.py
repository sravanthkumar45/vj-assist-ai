from pathlib import Path
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

PROCESSED_CSV = Path("data/processed_tickets.csv")
ARTIFACTS_DIR = Path("artifacts")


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


def train_and_save_model(
    csv_path: Path = PROCESSED_CSV,
    artifacts_dir: Path = ARTIFACTS_DIR,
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

    classifier = LogisticRegression(max_iter=1000, random_state=42)
    classifier.fit(X_train, y_train)

    y_pred = classifier.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    print(f"Training rows: {len(X_train_text)} | Testing rows: {len(X_test_text)}")
    print(f"Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(report)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_file = artifacts_dir / "trained_model.pkl"
    vec_file = artifacts_dir / "vectorizer.pkl"

    with open(model_file, "wb") as f:
        pickle.dump(classifier, f)
    with open(vec_file, "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"Saved model to: {model_file}")
    print(f"Saved vectorizer to: {vec_file}")

    return {
        "accuracy": float(acc),
        "model_path": str(model_file),
        "vectorizer_path": str(vec_file),
    }


if __name__ == "__main__":
    train_and_save_model()