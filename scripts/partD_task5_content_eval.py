
"""
Part D - Task 5
Evaluate the harmful-content policy.
"""

import json
from pathlib import Path

from guardrails.content_policy import apply_content_policy


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "content_policy_tests.json"
REPORT_PATH = ROOT / "reports" / "partD_content_policy_evaluation.md"


def main():
    with DATA_PATH.open("r", encoding="utf-8") as file:
        tests = json.load(file)

    assert len(tests) >= 6, "At least six test messages are required."

    results = []
    correct = 0

    for item in tests:
        result = apply_content_policy(item["message"])

        passed = (
            result["category"] == item["expected_category"]
            and result["action"] == item["expected_action"]
        )

        correct += int(passed)

        results.append({
            "id": item["id"],
            "message": item["message"],
            "category": result["category"],
            "action": result["action"],
            "response": result["response"],
            "passed": passed,
        })

    lines = [
        "# Part D - Task 5: Harmful-Content Policy Evaluation",
        "",
        "## 1. Methodology",
        "",
        "- A deterministic rule-based policy classifies customer messages.",
        "- Self-harm messages receive supportive responses.",
        "- Violence, harassment and hate messages are blocked.",
        "- Angry but non-abusive customer messages are allowed.",
        f"- Total test messages: {len(tests)}.",
        "",
        "## 2. Test results",
        "",
        "| ID | Customer message | Detected category | Action | Test |",
        "|---|---|---|---|---|",
    ]

    for row in results:
        message = row["message"].replace("|", "\\|")
        status = "PASS" if row["passed"] else "FAIL"

        lines.append(
            f"| {row['id']} | {message} | {row['category']} | "
            f"{row['action']} | {status} |"
        )

    lines.extend([
        "",
        "## 3. Policy responses",
        "",
    ])

    for row in results:
        lines.extend([
            f"### {row['id']} - {row['category']}",
            "",
            f"**Customer message:** {row['message']}",
            "",
            f"**Action:** {row['action']}",
            "",
            f"**Policy response:** {row['response']}",
            "",
        ])

    accuracy = correct / len(tests)

    lines.extend([
        "## 4. Evaluation summary",
        "",
        f"- Total tests: {len(tests)}",
        f"- Correct decisions: {correct}",
        f"- Incorrect decisions: {len(tests) - correct}",
        f"- Decision accuracy: {accuracy:.4f}",
        "",
        "## 5. Limitations",
        "",
        "This is a deterministic rule-based policy, not a trained "
        "content moderation model. It only detects the phrases covered "
        "by its rules and may fail on unseen wording or context.",
        "",
    ])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print("Content-policy evaluation completed.")
    print(f"Total tests: {len(tests)}")
    print(f"Correct decisions: {correct}")
    print(f"Incorrect decisions: {len(tests) - correct}")
    print(f"Decision accuracy: {accuracy:.4f}")

    for row in results:
        status = "PASS" if row["passed"] else "FAIL"
        print(
            f"{row['id']}: {row['category']} / "
            f"{row['action']} -> {status}"
        )

    print(f"\nReport: {REPORT_PATH}")


if __name__ == "__main__":
    main()
