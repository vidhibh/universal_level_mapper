import argparse
import csv
from pathlib import Path


def load_existing_titles(paths):
    known = set()
    for path in paths:
        p = Path(path)
        if not p.exists():
            continue
        with p.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                title = row.get("title", "").strip().lower()
                if title:
                    known.add(title)
    return known


def parse_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def main():
    parser = argparse.ArgumentParser(
        description="Build a holdout review file from production prediction logs."
    )
    parser.add_argument("--log", default="logs/prediction_log.csv")
    parser.add_argument("--out", default="test_titles_holdout_review.csv")
    parser.add_argument("--holdout", default="test_titles_holdout.csv")
    parser.add_argument("--main-test", default="test_titles.csv")
    parser.add_argument("--low-conf-threshold", type=float, default=0.60)
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        raise FileNotFoundError(f"Log not found: {log_path}")

    known_titles = load_existing_titles([args.holdout, args.main_test, args.out])
    candidates = {}

    with log_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            title = row.get("title", "").strip()
            if not title:
                continue
            key = title.lower()
            confidence = float(row.get("confidence", "0") or 0.0)
            is_low_conf = parse_bool(row.get("is_low_conf", "false"))
            is_new_title = parse_bool(row.get("is_new_title", "false"))
            flagged = is_low_conf or is_new_title or confidence < args.low_conf_threshold
            if not flagged:
                continue
            if key in known_titles:
                continue

            candidates[key] = {
                "title": title,
                "expected_level": "",
                "suggested_level": row.get("predicted_level", ""),
                "confidence": row.get("confidence", ""),
                "review_reason": row.get("review_reason", ""),
                "source": "prediction_log",
            }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "title",
        "expected_level",
        "suggested_level",
        "confidence",
        "review_reason",
        "source",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for _, row in sorted(candidates.items(), key=lambda kv: kv[0]):
            writer.writerow(row)

    print(f"Review rows written: {len(candidates)} -> {out_path}")


if __name__ == "__main__":
    main()
