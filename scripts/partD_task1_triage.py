
"""Part D Task 1: deterministic ticket-triage evaluation.

The deterministic stub is used because available system memory is limited.
It follows the permitted fallback described in the capstone brief.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "tickets.csv"
ZERO_PROMPT_PATH = ROOT / "prompts" / "triage_zero_shot.txt"
FEW_PROMPT_PATH = ROOT / "prompts" / "triage_few_shot.txt"
REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"

LABELS = [
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
]


def load_prompt(path: Path) -> str:
    """Load a prompt template from disk."""
    return path.read_text(encoding="utf-8")


def extract_few_shot_examples(prompt: str) -> list[tuple[str, str]]:
    """Extract the six worked examples from the few-shot prompt."""
    pattern = re.compile(
        r"Example \d+:\s*Ticket:\s*(.*?)\s*"
        r"Output:\s*(\{.*?\})",
        flags=re.DOTALL,
    )

    examples = []
    for ticket_text, output_text in pattern.findall(prompt):
        parsed = json.loads(output_text)
        if set(parsed) != {"category"}:
            raise ValueError("Example output must contain only category.")
        category = parsed["category"]
        if category not in LABELS:
            raise ValueError(f"Invalid example category: {category}")
        examples.append((ticket_text.strip(), category))

    if len(examples) != 6:
        raise AssertionError(
            f"Expected exactly six examples, found {len(examples)}."
        )

    if {label for _, label in examples} != set(LABELS):
        raise AssertionError("Few-shot examples must cover all six labels.")

    if len({text for text, _ in examples}) != 6:
        raise AssertionError("Few-shot example texts must be distinct.")

    return examples


def classify_rule_based(ticket_text: str) -> str:
    """Deterministic keyword/phrase classifier for the permitted stub."""
    text = ticket_text.lower()

    rules = [
        (
            "account",
            [
                "otp", "log in", "login", "phone number",
                "saved address", "delete my account",
            ],
        ),
        (
            "delivery_delay",
            [
                "delivery time", "arrived after an hour",
                "very late", "rider", "waiting for my order",
            ],
        ),
        (
            "food_quality",
            [
                "tasted bad", "smelled off", "hair in my food",
                "soggy", "undercooked", "cold and stale",
                "poor quality food",
            ],
        ),
        (
            "payment_failure",
            [
                "card declined", "charged two times",
                "amount debited", "money was deducted",
                "payment failed", "wallet balance deducted",
            ],
        ),
        (
            "refund",
            [
                "money back", "refund", "reimbursement",
            ],
        ),
        (
            "wrong_item",
            [
                "item is missing", "items are missing",
                "someone else's food", "different dish",
                "wrong order",
            ],
        ),
    ]

    for label, phrases in rules:
        if any(phrase in text for phrase in phrases):
            return label

    # Unknown wording is deliberately not guessed.
    raise ValueError("No deterministic rule matched the ticket.")


def classify_ticket(text: str, prompt: str) -> str:
    """Return validated JSON classification output.

    The prompt argument is retained so both prompt templates use the
    same callable interface. The deterministic stub does not generate
    text from the prompt.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ticket text must be a non-empty string.")

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    predicted_label = classify_rule_based(text)
    raw_output = json.dumps({"category": predicted_label})

    # Parse and validate the exact required JSON structure.
    parsed = json.loads(raw_output)

    if not isinstance(parsed, dict):
        raise ValueError("Output must be a JSON object.")

    if set(parsed.keys()) != {"category"}:
        raise ValueError("Output must contain exactly one category key.")

    if parsed["category"] not in LABELS:
        raise ValueError("Output contains an invalid category.")

    return parsed["category"]


def evaluate_prompt(
    evaluation: pd.DataFrame,
    prompt: str,
    prompt_name: str,
) -> dict:
    """Evaluate one prompt and count invalid predictions as errors."""
    y_true = evaluation["category"].tolist()
    y_pred = []
    invalid_count = 0

    for ticket_text in evaluation["text"]:
        try:
            prediction = classify_ticket(ticket_text, prompt)
            y_pred.append(prediction)
        except (ValueError, json.JSONDecodeError, TypeError):
            invalid_count += 1
            y_pred.append("__INVALID__")

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, _, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS,
    )

    return {
        "name": prompt_name,
        "accuracy": accuracy,
        "invalid_count": invalid_count,
        "invalid_rate": invalid_count / len(evaluation),
        "precision": precision,
        "recall": recall,
        "support": support,
        "matrix": matrix,
        "predictions": y_pred,
    }


def confusion_matrix_markdown(matrix) -> str:
    """Format a six-by-six confusion matrix as Markdown."""
    header = "| Actual \\ Predicted | " + " | ".join(LABELS) + " |"
    separator = "|" + "---|" * (len(LABELS) + 1)
    rows = [header, separator]

    for label, values in zip(LABELS, matrix):
        rows.append(
            "| " + label + " | " +
            " | ".join(str(int(value)) for value in values) +
            " |"
        )

    return "\n".join(rows)


def build_report(results: list[dict], sample_size: int) -> str:
    """Build the Task 1 report section."""
    sections = [
        "# Part D — Support Assistant",
        "",
        "## Task 1 — Prompt-engineered ticket triage",
        "",
        "### Methodology",
        "",
        f"- Evaluation sample: {sample_size} tickets.",
        "- Sampling: `tickets.sample(100, random_state=42)`.",
        "- Classifier: deterministic keyword-rule stub.",
        "- Output contract: JSON with exactly one `category` key.",
        "- Invalid predictions are counted as errors.",
        "- The same evaluation sample is used for both prompts.",
        "",
        "### Overall metrics",
        "",
        "| Prompt | Accuracy | Invalid outputs | Invalid rate |",
        "|---|---:|---:|---:|",
    ]

    for result in results:
        sections.append(
            f"| {result['name']} | {result['accuracy']:.4f} "
            f"| {result['invalid_count']} "
            f"| {result['invalid_rate']:.4f} |"
        )

    for result in results:
        sections.extend([
            "",
            f"### {result['name']} — Per-class metrics",
            "",
            "| Category | Precision | Recall | Support |",
            "|---|---:|---:|---:|",
        ])

        for i, label in enumerate(LABELS):
            sections.append(
                f"| {label} | {result['precision'][i]:.4f} "
                f"| {result['recall'][i]:.4f} "
                f"| {int(result['support'][i])} |"
            )

        sections.extend([
            "",
            f"### {result['name']} — Confusion matrix",
            "",
            confusion_matrix_markdown(result["matrix"]),
        ])

    sections.extend([
        "",
        "### Few-shot effect and limitations",
        "",
        "The deterministic stub applies the same keyword rules for both "
        "prompt templates. It does not condition its predictions on the "
        "worked examples, so a difference between zero-shot and few-shot "
        "performance is not expected. The few-shot examples are included "
        "and checked for text-level separation from the evaluation sample, "
        "but their effect on a generative model has not been measured. "
        "This limitation must be considered when interpreting the results.",
        "",
    ])

    return "\n".join(sections)


def main() -> None:
    tickets = pd.read_csv(DATA_PATH)

    required_columns = {"ticket_id", "text", "category"}
    assert required_columns.issubset(tickets.columns)
    assert len(tickets) == 600
    assert tickets[list(required_columns)].notna().all().all()
    assert set(tickets["category"].unique()) == set(LABELS)

    # Fixed evaluation sample required by the brief.
    evaluation = tickets.sample(100, random_state=42).copy()
    assert len(evaluation) == 100

    zero_prompt = load_prompt(ZERO_PROMPT_PATH)
    few_prompt = load_prompt(FEW_PROMPT_PATH)

    examples = extract_few_shot_examples(few_prompt)

    # Compare ticket text, never ticket_id.
    evaluation_texts = set(evaluation["text"].astype(str))
    example_texts = {text for text, _ in examples}

    assert example_texts.isdisjoint(evaluation_texts), (
        "Few-shot example text overlaps with evaluation tickets."
    )

    print("Evaluation tickets:", len(evaluation))
    print("Evaluation sample seed: 42")
    print("Few-shot examples:", len(examples))
    print("Few-shot/evaluation text overlap:", len(
        example_texts.intersection(evaluation_texts)
    ))

    results = [
        evaluate_prompt(evaluation, zero_prompt, "Zero-shot"),
        evaluate_prompt(evaluation, few_prompt, "Few-shot"),
    ]

    report = build_report(results, len(evaluation))

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        marker = "## Task 1 — Prompt-engineered ticket triage"
        if marker in existing:
            raise FileExistsError(
                "Task 1 section already exists. Review the report "
                "before replacing it."
            )
        report = existing.rstrip() + "\n\n" + "\n".join(
            report.splitlines()[2:]
        )

    REPORT_PATH.write_text(report, encoding="utf-8")

    print("\nTask 1 evaluation completed.")
    print("Report saved to:", REPORT_PATH.relative_to(ROOT))

    for result in results:
        print(
            f"{result['name']}: accuracy={result['accuracy']:.4f}, "
            f"invalid={result['invalid_count']}, "
            f"invalid_rate={result['invalid_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
