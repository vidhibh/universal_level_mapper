import csv
from datetime import datetime, timezone
from pathlib import Path


LOG_PATH = Path("logs") / "prediction_log.csv"
LOG_FIELDS = [
    "timestamp_utc",
    "title",
    "predicted_level",
    "predicted_family",
    "confidence",
    "raw_similarity",
    "alias_match",
    "exact_known_title",
    "is_low_conf",
    "is_new_title",
    "review_reason",
]


def append_prediction(result: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = LOG_PATH.exists()

    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": result.get("title", ""),
        "predicted_level": result.get("predicted_level", ""),
        "predicted_family": result.get("predicted_family", ""),
        "confidence": f"{float(result.get('confidence', 0.0)):.4f}",
        "raw_similarity": f"{float(result.get('raw_similarity', 0.0)):.4f}",
        "alias_match": result.get("alias_match", ""),
        "exact_known_title": str(bool(result.get("exact_known_title", False))),
        "is_low_conf": str(bool(result.get("is_low_conf", False))),
        "is_new_title": str(bool(result.get("is_new_title", False))),
        "review_reason": result.get("review_reason", "none"),
    }

    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
