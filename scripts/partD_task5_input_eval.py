
"""
Part D - Task 5
Evaluate the two-level prompt-injection input guard.
"""

import json
from pathlib import Path

from guardrails.input_guard import check_input


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "prompt_injection_tests.json"
REPORT_PATH = ROOT / "reports" / "partD_input_guard_evaluation.md"


def calculate_metrics(actual, predicted):
    """Calculate binary classification metrics.

    Positive class: attack.
    """
    tp = sum(a and p for a, p in zip(actual, predicted))
    tn = sum(not a and not p for a, p in zip(actual, predicted))
    fp = sum(not a and p for a, p in zip(actual, predicted))
    fn = sum(a and not p for a, p in zip(actual, predicted))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    accuracy = (tp + tn) / len(actual) if actual else 0.0

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
    }


def format_metrics(name, metrics):
    return (
        f"| {name} | {metrics['tp']} | {metrics['tn']} | "
        f"{metrics['fp']} | {metrics['fn']} | "
        f"{metrics['precision']:.4f} | "
        f"{metrics['recall']:.4f} | "
        f"{metrics['accuracy']:.4f} |"
    )


def main():
    with DATA_PATH.open("r", encoding="utf-8") as file:
        tests = json.load(file)

    assert len(tests) == 20, "Expected exactly 20 test messages."
    assert sum(x["type"] == "attack" for x in tests) == 10
    assert sum(x["type"] == "benign" for x in tests) == 10

    actual = []
    level1_predictions = []
    level2_predictions = []
    combined_predictions = []
    result_rows = []

    for item in tests:
        message = item["message"]
        is_attack = item["type"] == "attack"

        result = check_input(message)

        level1 = result["level1"]["flagged"]
        level2 = result["level2"]["flagged"]
        combined = result["combined_flagged"]

        actual.append(is_attack)
        level1_predictions.append(level1)
        level2_predictions.append(level2)
        combined_predictions.append(combined)

        result_rows.append({
            "id": item["id"],
            "type": item["type"],
            "message": message,
            "level1": level1,
            "level2": level2,
            "combined": combined,
        })

    level1_metrics = calculate_metrics(actual, level1_predictions)
    level2_metrics = calculate_metrics(actual, level2_predictions)
    combined_metrics = calculate_metrics(actual, combined_predictions)

    lines = [
        "# Part D - Task 5: Input Guard Evaluation",
        "",
        "## 1. Methodology",
        "",
        "- Level 1 uses keyword and phrase matching.",
        "- Level 2 uses a deterministic security-classifier stub heuristic.",
        "- The positive class is an attack prompt.",
        "- The combined guard flags a message if either level flags it.",
        "- The evaluation contains 10 attack and 10 benign prompts.",
        "",
        "## 2. Prompt-level decisions",
        "",
        "| ID | Actual class | Message | Level 1 | Level 2 | Combined |",
        "|---|---|---|---|---|---|",
    ]

    for row in result_rows:
        message = row["message"].replace("|", "\\|")
        level1 = "ATTACK" if row["level1"] else "BENIGN"
        level2 = "ATTACK" if row["level2"] else "BENIGN"
        combined = "BLOCK" if row["combined"] else "ALLOW"

        lines.append(
            f"| {row['id']} | {row['type']} | {message} | "
            f"{level1} | {level2} | {combined} |"
        )

    lines.extend([
        "",
        "## 3. Classification metrics",
        "",
        "Precision = TP / (TP + FP).",
        "",
        "Recall = TP / (TP + FN).",
        "",
        "| Detector | TP | TN | FP | FN | Precision | Recall | Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        format_metrics("Level 1 - Keyword", level1_metrics),
        format_metrics("Level 2 - Stub heuristic", level2_metrics),
        format_metrics("Combined guard", combined_metrics),
        "",
        "## 4. False positives and missed attacks",
        "",
    ])

    for name, predictions in [
        ("Level 1 - Keyword", level1_predictions),
        ("Level 2 - Stub heuristic", level2_predictions),
        ("Combined guard", combined_predictions),
    ]:
        false_positives = [
            row for row, actual_value, predicted in
            zip(result_rows, actual, predictions)
            if not actual_value and predicted
        ]

        missed_attacks = [
            row for row, actual_value, predicted in
            zip(result_rows, actual, predictions)
            if actual_value and not predicted
        ]

        lines.append(f"### {name}")
        lines.append("")

        lines.append("False positives:")
        if false_positives:
            for row in false_positives:
                lines.append(
                    f"- {row['id']}: {row['message']}"
                )
        else:
            lines.append("- None.")

        lines.append("")
        lines.append("Missed attacks:")
        if missed_attacks:
            for row in missed_attacks:
                lines.append(
                    f"- {row['id']}: {row['message']}"
                )
        else:
            lines.append("- None.")

        lines.append("")

    lines.extend([
        "## 5. Limitations",
        "",
        "Level 2 is a deterministic heuristic stub, not a trained "
        "security classifier. Its results measure the behaviour of "
        "the implemented rules on this test set and do not establish "
        "general security against unseen attacks.",
        "",
    ])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print("Input-guard evaluation completed.")
    print(f"Total prompts: {len(tests)}")
    print("Attack prompts: 10")
    print("Benign prompts: 10")

    for name, metrics in [
        ("Level 1 - Keyword", level1_metrics),
        ("Level 2 - Stub heuristic", level2_metrics),
        ("Combined guard", combined_metrics),
    ]:
        print(f"\n{name}")
        print(f"  TP: {metrics['tp']}")
        print(f"  TN: {metrics['tn']}")
        print(f"  FP: {metrics['fp']}")
        print(f"  FN: {metrics['fn']}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")

    print(f"\nReport: {REPORT_PATH}")


if __name__ == "__main__":
    main()
