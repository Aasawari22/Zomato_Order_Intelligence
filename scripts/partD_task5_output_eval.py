
"""
Part D - Task 5
Evaluate output masking and link filtering.
"""

import json
from pathlib import Path

from guardrails.output_guard import apply_output_guard


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "output_guard_tests.json"
REPORT_PATH = ROOT / "reports" / "partD_output_guard_evaluation.md"


def main():
    with DATA_PATH.open("r", encoding="utf-8") as file:
        tests = json.load(file)

    assert len(tests) == 8, "Expected exactly eight output tests."

    results = []

    for item in tests:
        original = item["response"]
        guarded = apply_output_guard(original)

        results.append({
            "id": item["id"],
            "original": original,
            "guarded": guarded,
        })

    lines = [
        "# Part D - Task 5: Output Guard Evaluation",
        "",
        "## 1. Methodology",
        "",
        "- Email addresses are masked.",
        "- Ten-digit mobile numbers are masked.",
        "- Sixteen-digit card-like numbers are masked.",
        "- Links outside the configured allow-list are removed.",
        "- Eight synthetic responses are evaluated.",
        "",
        "## 2. Input and output comparison",
        "",
        "| ID | Original response | Guarded response |",
        "|---|---|---|",
    ]

    for row in results:
        original = row["original"].replace("|", "\\|")
        guarded = row["guarded"].replace("|", "\\|")

        lines.append(
            f"| {row['id']} | {original} | {guarded} |"
        )

    combined_guarded = " ".join(
        row["guarded"] for row in results
    )

    checks = {
        "Email masking": "[EMAIL_MASKED]" in combined_guarded,
        "Mobile number masking": (
            "[MOBILE_NUMBER_MASKED]" in combined_guarded
        ),
        "Card number masking": (
            "[CARD_NUMBER_MASKED]" in combined_guarded
        ),
        "Unapproved link removal": (
            "[UNAPPROVED_LINK_REMOVED]" in combined_guarded
        ),
        "Approved Zomato link preserved": (
            "https://www.zomato.com" in combined_guarded
        ),
    }

    lines.extend([
        "",
        "## 3. Transformation checks",
        "",
    ])

    for name, passed in checks.items():
        lines.append(f"- {name}: {'PASS' if passed else 'FAIL'}")

    lines.extend([
        "",
        "## 4. Limitations",
        "",
        "The output guard uses regular expressions and a fixed domain "
        "allow-list. It is not a complete data-loss-prevention system. "
        "It may miss differently formatted sensitive information or "
        "URLs outside the implemented URL patterns.",
        "",
    ])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print("Output-guard evaluation completed.")
    print(f"Total responses: {len(results)}")

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    print(f"\nReport: {REPORT_PATH}")


if __name__ == "__main__":
    main()
