import json
from pathlib import Path
from typing import Any

EXPERIMENTS_PATH = Path("reports/experiments.json")
BEST_RUN_PATH = Path("reports/best_run_summary.json")


def load_experiments(path: Path = EXPERIMENTS_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"No experiment log found at '{path}'. Run 'python train_model.py' first."
        )
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"Experiment log '{path}' is empty.")
    return data


def compare_and_rank_runs(
    path: Path = EXPERIMENTS_PATH,
    save_summary: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    runs = load_experiments(path)

    ranked = sorted(
        runs,
        key=lambda r: (
            float(r.get("metrics", {}).get("macro_f1", 0.0)),
            float(r.get("metrics", {}).get("accuracy", 0.0)),
        ),
        reverse=True,
    )

    best_run = ranked[0]
    print(f"Compared {len(ranked)} training run(s) sorted by Macro F1-score:\n")
    for rank, run in enumerate(ranked, start=1):
        m = run.get("metrics", {})
        print(
            f"{rank}. Run ID: {run.get('run_id')} | "
            f"Algorithm: {run.get('algorithm')} | "
            f"Macro F1: {float(m.get('macro_f1', 0.0)):.4f} | "
            f"Accuracy: {float(m.get('accuracy', 0.0)):.4f} | "
            f"Threshold: {run.get('confidence_threshold')}"
        )

    best_f1 = float(best_run.get("metrics", {}).get("macro_f1", 0.0))
    best_acc = float(best_run.get("metrics", {}).get("accuracy", 0.0))
    print("\nBest Run Summary:")
    print(
        f"  Best Run ID : {best_run.get('run_id')}\n"
        f"  Algorithm   : {best_run.get('algorithm')}\n"
        f"  Macro F1    : {best_f1:.4f}\n"
        f"  Accuracy    : {best_acc:.4f}\n"
        f"  Notes       : {best_run.get('notes', '')}"
    )

    if save_summary:
        BEST_RUN_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(BEST_RUN_PATH, "w", encoding="utf-8") as f:
            json.dump({"best_run": best_run, "ranked_runs": ranked}, f, indent=2)

    return ranked, best_run


if __name__ == "__main__":
    compare_and_rank_runs()