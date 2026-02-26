import argparse
import csv
from pathlib import Path


def load_rows(path: Path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def normalize_level(level: str) -> str:
    level = level.strip().upper()
    if not level:
        return ""
    if not level.startswith("L"):
        return ""
    try:
        idx = int(level[1:])
    except ValueError:
        return ""
    return f"L{idx}" if 0 <= idx <= 9 else ""


def main():
    parser = argparse.ArgumentParser(
        description="Merge labeled review titles into holdout dataset."
    )
    parser.add_argument("--review", default="test_titles_holdout_review.csv")
    parser.add_argument("--holdout", default="test_titles_holdout.csv")
    args = parser.parse_args()

    review_path = Path(args.review)
    holdout_path = Path(args.holdout)

    review_rows = load_rows(review_path)
    holdout_rows = load_rows(holdout_path)
    if not review_rows:
        print("No review rows found.")
        return

    existing = {r.get("title", "").strip().lower() for r in holdout_rows if r.get("title")}
    additions = []
    for row in review_rows:
        title = row.get("title", "").strip()
        expected = normalize_level(row.get("expected_level", ""))
        if not title or not expected:
            continue
        key = title.lower()
        if key in existing:
            continue
        existing.add(key)
        additions.append({"title": title, "expected_level": expected})

    merged = holdout_rows + additions
    with holdout_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["title", "expected_level"])
        writer.writeheader()
        writer.writerows(merged)

    print(f"Merged rows: {len(additions)} into {holdout_path}")


if __name__ == "__main__":
    main()
