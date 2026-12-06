from pathlib import Path
import re
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "ticket_id",
    "subject",
    "description",
    "priority",
    "channel",
    "category",
]

URGENT_KEYWORDS = ("urgent", "asap", "down", "error", "failed", "issue")


def load_and_validate_tickets(csv_path: str | Path) -> pd.DataFrame:
    """Load raw ticket CSV and raise ValueError if required columns are missing."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found at: {path}")

    df = pd.read_csv(path)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing_cols)}")

    return df


def clean_text_field(value: object) -> str:
    """Lowercase, strip whitespace, and remove non-alphanumeric symbols."""
    if pd.isna(value):
        return ""
    text = str(value).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill defaults for metadata and drop rows with empty subject and description."""
    cleaned = df.copy()

    cleaned["subject_clean"] = cleaned["subject"].apply(clean_text_field)
    cleaned["description_clean"] = cleaned["description"].apply(clean_text_field)

    has_content = (cleaned["subject_clean"] != "") | (cleaned["description_clean"] != "")
    cleaned = cleaned[has_content].copy()

    cleaned["priority"] = (
        cleaned["priority"]
        .fillna("medium")
        .astype(str)
        .str.strip()
        .str.lower()
        .replace("", "medium")
    )
    cleaned["channel"] = (
        cleaned["channel"]
        .fillna("portal")
        .astype(str)
        .str.strip()
        .str.lower()
        .replace("", "portal")
    )
    cleaned["category"] = (
        cleaned["category"]
        .fillna("general")
        .astype(str)
        .str.strip()
        .str.lower()
        .replace("", "general")
    )

    return cleaned


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build model_text and numeric/flag features for downstream classification."""
    featured = df.copy()

    combined = (
        featured["subject_clean"] + " " + featured["description_clean"]
    ).str.strip()
    featured["model_text"] = combined.apply(lambda s: " ".join(s.split()))

    featured["text_length"] = featured["model_text"].str.len().astype(int)
    featured["word_count"] = featured["model_text"].apply(
        lambda s: len(s.split()) if s else 0
    ).astype(int)

    pattern = r"\b(?:" + "|".join(URGENT_KEYWORDS) + r")\b"
    featured["has_urgent_words"] = np.where(
        featured["model_text"].str.contains(pattern, regex=True), 1, 0
    ).astype(int)

    return featured.drop(columns=["subject_clean", "description_clean"])


def run_preprocessing(
    input_path: str | Path = "data/raw_tickets.csv",
    output_path: str | Path = "data/processed_tickets.csv",
) -> pd.DataFrame:
    """Execute full preprocessing pipeline and persist processed CSV."""
    raw_df = load_and_validate_tickets(input_path)
    raw_count = len(raw_df)

    cleaned_df = handle_missing_values(raw_df)
    processed_df = add_derived_features(cleaned_df).reset_index(drop=True)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(out_file, index=False)

    print(f"Rows before cleaning: {raw_count}")
    print(f"Rows after cleaning:  {len(processed_df)}")
    print(f"Saved processed data to: {out_file}")

    return processed_df


if __name__ == "__main__":
    run_preprocessing()