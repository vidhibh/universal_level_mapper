import argparse
import csv
from collections import Counter
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.predictor import predict


def load_rows(path: str):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError("Input CSV is empty.")
    if "title" not in rows[0] or "expected_level" not in rows[0]:
        raise ValueError("CSV must contain: title, expected_level columns.")
    return rows


def evaluate(rows, low_conf_threshold: float):
    total = 0
    correct = 0
    low_conf_count = 0
    by_level_total = Counter()
    by_level_correct = Counter()
    misclassified = []

    for row in rows:
        title = row["title"].strip()
        expected = row["expected_level"].strip().upper()
        if not title or not expected:
            continue

        result = predict(title)
        predicted = result["predicted_level"].upper()
        confidence = float(result["confidence"])

        total += 1
        by_level_total[expected] += 1

        if predicted == expected:
            correct += 1
            by_level_correct[expected] += 1
        else:
            misclassified.append(
                {
                    "title": title,
                    "expected_level": expected,
                    "predicted_level": predicted,
                    "confidence": f"{confidence:.2f}",
                    "alias_match": result["alias_match"],
                }
            )

        if confidence < low_conf_threshold:
            low_conf_count += 1

    accuracy = (correct / total) if total else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "low_conf_count": low_conf_count,
        "by_level_total": by_level_total,
        "by_level_correct": by_level_correct,
        "misclassified": misclassified,
    }


def print_report(report, low_conf_threshold: float):
    print("=== Evaluation Summary ===")
    print(f"Total samples      : {report['total']}")
    print(f"Correct predictions: {report['correct']}")
    print(f"Accuracy           : {report['accuracy']:.2%}")
    print(f"Low confidence (<{low_conf_threshold:.2f}): {report['low_conf_count']}")
    print()

    print("=== Accuracy by Expected Level ===")
    levels = sorted(report["by_level_total"].keys())
    for level in levels:
        total = report["by_level_total"][level]
        ok = report["by_level_correct"][level]
        acc = (ok / total) if total else 0.0
        print(f"{level}: {ok}/{total} ({acc:.2%})")
    print()

    if not report["misclassified"]:
        print("No misclassifications.")
        return

    print("=== Misclassifications ===")
    for item in report["misclassified"]:
        print(
            f"- {item['title']} | expected={item['expected_level']} "
            f"predicted={item['predicted_level']} conf={item['confidence']} "
            f"alias={item['alias_match']}"
        )


def write_misclassified(path: str, misclassified):
    fieldnames = ["title", "expected_level", "predicted_level", "confidence", "alias_match"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(misclassified)


def main():
    parser = argparse.ArgumentParser(description="Evaluate title-level predictor using a CSV file.")
    parser.add_argument(
        "--input",
        default="test_titles.csv",
        help="CSV path containing columns: title, expected_level",
    )
    parser.add_argument(
        "--low-conf-threshold",
        type=float,
        default=0.50,
        help="Threshold to count low-confidence predictions.",
    )
    parser.add_argument(
        "--write-misclassified",
        default="",
        help="Optional output CSV for misclassified rows.",
    )
    args = parser.parse_args()

    rows = load_rows(args.input)
    report = evaluate(rows, args.low_conf_threshold)
    print_report(report, args.low_conf_threshold)

    if args.write_misclassified:
        write_misclassified(args.write_misclassified, report["misclassified"])
        print()
        print(f"Saved misclassified rows to: {args.write_misclassified}")


if __name__ == "__main__":
    main()
