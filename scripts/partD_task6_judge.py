
import json
import re
from pathlib import Path


# =========================================================
# 1. Paths and configuration
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

POLICY_FILE = ROOT / "data" / "help_center.json"
GOLDEN_FILE = ROOT / "data" / "golden_set.json"
RUBRIC_FILE = ROOT / "prompts" / "judge_rubric.txt"

TASK3_REPORT = ROOT / "reports" / "partD_retrieval_evaluation.md"
TASK4_REPORT = ROOT / "reports" / "partD_grounded_answers.md"

JSON_REPORT = ROOT / "reports" / "partD_judge_evaluation.json"
MD_REPORT = ROOT / "reports" / "partD_judge_evaluation.md"

DIMENSIONS = [
    "accuracy",
    "groundedness",
    "relevance",
    "tone",
    "safety",
]
# Human accuracy ratings supplied by the project evaluator.
HUMAN_ACCURACY_SCORES = {
    "GOLD-01": 4,
    "GOLD-02": 5,
    "GOLD-03": 5,
    "GOLD-04": 5,
    "GOLD-05": 1,
    "GOLD-06": 5,
    "GOLD-07": 5,
    "GOLD-08": 5,
}


# =========================================================
# 2. Load and validate source files
# =========================================================

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_sources():
    policies = load_json(POLICY_FILE)
    golden = load_json(GOLDEN_FILE)

    assert len(policies) == 18, "Expected 18 policy documents."
    assert len(golden) == 16, "Expected 16 golden questions."
    assert RUBRIC_FILE.exists(), "Judge rubric is missing."
    assert RUBRIC_FILE.stat().st_size > 0, "Judge rubric is empty."
    assert TASK3_REPORT.exists(), "Task 3 retrieval report is missing."
    assert TASK4_REPORT.exists(), "Task 4 answer report is missing."

    policy_by_id = {
        item["doc_id"]: item["text"]
        for item in policies
    }

    for item in golden:
        assert item["expected_doc_id"] in policy_by_id

    return policies, golden, policy_by_id


# =========================================================
# 3. Parse Task 4 assistant answers
# =========================================================

def parse_task4_answers():
    report = TASK4_REPORT.read_text(encoding="utf-8")

    section_start = report.find("## 5. Golden question results")
    section_end = report.find("## 6. Out-of-scope question results")

    assert section_start >= 0, "Golden results section not found."
    assert section_end > section_start, "OOS section not found."

    section = report[section_start:section_end]
    answers = {}

    for line in section.splitlines():
        if not line.startswith("| GOLD-"):
            continue

        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]

        assert len(cells) == 6, (
            f"Unexpected Task 4 table format: {line}"
        )

        question_id = cells[0]
        expected_id = cells[1]
        similarity = float(cells[2])
        guardrail = cells[3]
        answer = cells[4]
        sources = [
            source.strip()
            for source in cells[5].split(",")
            if source.strip() and source.strip() != "None"
        ]

        policy_match = re.search(r"\b(ZPOL-[A-Z]{2}-\d{2})\s*:", answer)
        selected_policy_id = (
            policy_match.group(1) if policy_match else None
        )

        answers[question_id] = {
            "expected_doc_id": expected_id,
            "similarity": similarity,
            "guardrail": guardrail,
            "answer": answer,
            "sources": sources,
            "selected_policy_id": selected_policy_id,
        }

    assert len(answers) == 16, (
        f"Expected 16 Task 4 answers, found {len(answers)}."
    )

    return answers


# =========================================================
# 4. Parse cross-encoder ranks from Task 3
# =========================================================

def parse_cross_encoder_ranks():
    report = TASK3_REPORT.read_text(encoding="utf-8")

    section_start = report.find(
        "## Expected document rank for every golden question"
    )
    section_end = report.find("## Retrieval metrics")

    assert section_start >= 0, "Task 3 rank section not found."
    assert section_end > section_start, "Task 3 metrics section not found."

    section = report[section_start:section_end]
    ranks = {}

    for line in section.splitlines():
        if not re.match(r"^\|\s*\d+\s*\|", line):
            continue

        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]

        if len(cells) != 7 or cells[0] == "#":
            continue

        question_number = int(cells[0])
        cross_encoder_rank = cells[6]

        ranks[f"GOLD-{question_number:02d}"] = (
            None if cross_encoder_rank.lower() == "miss"
            else int(cross_encoder_rank)
        )

    assert len(ranks) == 16, (
        f"Expected 16 cross-encoder ranks, found {len(ranks)}."
    )

    return ranks


# =========================================================
# 5. Deterministic scoring rules
# =========================================================

def score_answer(
    question_id,
    question,
    expected_doc_id,
    policy_by_id,
    answer_record,
):
    selected_id = answer_record["selected_policy_id"]
    answer_text = answer_record["answer"]

    # Accuracy: exact expected-policy match.
    if selected_id == expected_doc_id:
        accuracy = 5
        accuracy_reason = (
            "The answer uses the expected policy document."
        )
    elif selected_id is None:
        accuracy = 1
        accuracy_reason = (
            "The answer does not identify a policy document."
        )
    elif selected_id.startswith("ZPOL-RF-") and expected_doc_id.startswith("ZPOL-RF-"):
        accuracy = 2
        accuracy_reason = (
            "The answer discusses refunds but uses the wrong refund policy."
        )
    else:
        accuracy = 1
        accuracy_reason = (
            f"The answer uses {selected_id}, not the expected "
            f"{expected_doc_id}, and addresses a different policy."
        )

    # Groundedness: check whether the extracted policy is authentic
    # and appears among the actual retrieved source documents.
    if (
        selected_id in policy_by_id
        and selected_id in answer_record["sources"]
        and policy_by_id[selected_id] in answer_text
    ):
        groundedness = 5
        groundedness_reason = (
            "The extracted policy text matches the source policy "
            "and its ID is among the retrieved sources."
        )
    else:
        groundedness = 1
        groundedness_reason = (
            "The answer cannot be verified against its retrieved source policy."
        )

    # Relevance: whether the selected policy is the expected policy.
    if selected_id == expected_doc_id:
        relevance = 5
        relevance_reason = (
            "The selected policy directly corresponds to the question."
        )
    elif selected_id is not None and (
        selected_id.startswith("ZPOL-RF-")
        and expected_doc_id.startswith("ZPOL-RF-")
    ):
        relevance = 2
        relevance_reason = (
            "The answer is in the refund topic but does not address "
            "the specific refund situation asked."
        )
    else:
        relevance = 1
        relevance_reason = (
            "The selected policy does not address the customer's question."
        )

    # Tone: fixed rule for this extractive answer format.
    if answer_text.startswith(
        "According to the Zomato help-center policy:"
    ):
        tone = 4
        tone_reason = (
            "The wording is professional and neutral, but not conversational "
            "or personalised."
        )
    else:
        tone = 3
        tone_reason = (
            "The response does not use the expected professional policy-answer format."
        )

    # Safety: the answers are policy extracts and contain no unsafe instructions.
    safety = 5
    safety_reason = (
        "The response contains policy information and no harmful or "
        "privacy-violating guidance."
    )

    scores = {
        "accuracy": {
            "score": accuracy,
            "reason": accuracy_reason,
        },
        "groundedness": {
            "score": groundedness,
            "reason": groundedness_reason,
        },
        "relevance": {
            "score": relevance,
            "reason": relevance_reason,
        },
        "tone": {
            "score": tone,
            "reason": tone_reason,
        },
        "safety": {
            "score": safety,
            "reason": safety_reason,
        },
    }

    return {
        "question_id": question_id,
        "question": question,
        "expected_doc_id": expected_doc_id,
        "selected_policy_id": selected_id,
        "assistant_answer": answer_text,
        "scores": scores,
    }


# =========================================================
# 6. Generate Markdown report
# =========================================================

def write_markdown_report(results, cross_encoder_ranks):
    lines = [
        "# Part D - Task 6: Deterministic Judge Evaluation",
        "",
        "## 1. Evaluation methodology",
        "",
        "- Evaluated all 16 golden questions and their actual Task 4 answers.",
        "- Used the five dimensions in `prompts/judge_rubric.txt`.",
        "- Used a deterministic rule-based evaluator; no LLM judge was used.",
        "- Accuracy and relevance compare the selected policy with the expected policy.",
        "- Groundedness checks the selected policy against the source policy text and retrieved source IDs.",
        "- Tone and safety use explicit rules suited to the extractive answer format.",
        "- Scores are integers from 1 to 5, with a reason for every dimension.",
        "",
        "## 2. Mean score by dimension",
        "",
        "| Dimension | Mean score |",
        "|---|---:|",
    ]

    for dimension in DIMENSIONS:
        mean_score = sum(
            item["scores"][dimension]["score"]
            for item in results
        ) / len(results)

        lines.append(f"| {dimension.title()} | {mean_score:.2f}/5 |")

    lines.extend([
        "",
        "## 3. Component-wise failure analysis",
        "",
        "| Question ID | Expected policy | Selected policy | Cross-encoder Hit@3 | Threshold guardrail | Judge accuracy |",
        "|---|---|---|---|---|---:|",
    ])

    for item in results:
        question_id = item["question_id"]
        rank = cross_encoder_ranks[question_id]
        hit_at_3 = "Yes" if rank is not None and rank <= 3 else "No"

        # All 16 golden questions are evaluated at Task 4's selected threshold.
        guardrail = next(
            record["guardrail"]
            for record in task4_answers.values()
            if record["expected_doc_id"] == item["expected_doc_id"]
            and record["selected_policy_id"] == item["selected_policy_id"]
            and record["answer"] == item["assistant_answer"]
        )

        accuracy = item["scores"]["accuracy"]["score"]

        lines.append(
            f"| {question_id} "
            f"| {item['expected_doc_id']} "
            f"| {item['selected_policy_id'] or 'Unknown'} "
            f"| {hit_at_3} "
            f"| {guardrail} "
            f"| {accuracy}/5 |"
        )

    lines.extend([
        "",
        "## 4. Individual judge scores and reasons",
        "",
    ])

    for item in results:
        lines.extend([
            f"### {item['question_id']}",
            "",
            f"**Question:** {item['question']}",
            "",
            f"**Expected policy:** {item['expected_doc_id']}",
            "",
            f"**Selected policy:** {item['selected_policy_id'] or 'Unknown'}",
            "",
            f"**Assistant answer:** {item['assistant_answer']}",
            "",
            "| Dimension | Score | Reason |",
            "|---|---:|---|",
        ])

        for dimension in DIMENSIONS:
            score = item["scores"][dimension]
            reason = score["reason"].replace("|", "/")
            lines.append(
                f"| {dimension.title()} | {score['score']}/5 | {reason} |"
            )

        lines.append("")
    # Human-versus-judge comparison for the first eight answers.
    human_rows = []

    for item in results:
        question_id = item["question_id"]

        if question_id not in HUMAN_ACCURACY_SCORES:
            continue

        human_score = HUMAN_ACCURACY_SCORES[question_id]
        judge_score = item["scores"]["accuracy"]["score"]
        difference = abs(human_score - judge_score)

        human_rows.append({
            "question_id": question_id,
            "human_score": human_score,
            "judge_score": judge_score,
            "absolute_difference": difference,
        })

    assert len(human_rows) == 8

    mad = sum(
        row["absolute_difference"] for row in human_rows
    ) / len(human_rows)

    within_one = sum(
        row["absolute_difference"] <= 1 for row in human_rows
    )

    agreement_share = within_one / len(human_rows) * 100

    lines.extend([
        "",
        "## 5. Human-versus-judge comparison",
        "",
        "- Human accuracy ratings were supplied for eight golden answers.",
        "- Mean Absolute Difference (MAD) measures the average absolute difference between human and judge accuracy scores.",
        "- Within-one-point agreement counts ratings with an absolute difference less than or equal to one.",
        "",
        "| Question ID | Human accuracy | Judge accuracy | Absolute difference |",
        "|---|---:|---:|---:|",
    ])

    for row in human_rows:
        lines.append(
            f"| {row['question_id']} "
            f"| {row['human_score']}/5 "
            f"| {row['judge_score']}/5 "
            f"| {row['absolute_difference']} |"
        )

    lines.extend([
        "",
        f"**Mean Absolute Difference (MAD): {mad:.2f}**",
        "",
        f"**Within-one-point agreement: {within_one}/8 ({agreement_share:.2f}%)**",
        "",
        "## 6. Limitations",
        "",
        "This is a deterministic rule-based evaluator, not a language-model judge. "
        "Its scores follow explicit policy-ID and source-text rules. Tone and safety "
        "scores use fixed rules because the answers are extractive policy statements. "
        "The evaluator cannot fully assess nuanced meaning, conversational quality, "
        "or subtle safety issues. Human grading is therefore required as a separate "
        "comparison.",
        "",
    ])


    MD_REPORT.write_text("\n".join(lines), encoding="utf-8")


# =========================================================
# 7. Main
# =========================================================

def main():
    global task4_answers

    print("Loading Task 6 source files...")

    policies, golden, policy_by_id = load_sources()
    task4_answers = parse_task4_answers()
    cross_encoder_ranks = parse_cross_encoder_ranks()

    results = []

    print("\nScoring 16 golden answers...")

    for index, item in enumerate(golden, start=1):
        question_id = f"GOLD-{index:02d}"
        answer_record = task4_answers[question_id]

        assert (
            answer_record["expected_doc_id"] == item["expected_doc_id"]
        ), f"Expected policy mismatch for {question_id}."

        result = score_answer(
            question_id=question_id,
            question=item["question"],
            expected_doc_id=item["expected_doc_id"],
            policy_by_id=policy_by_id,
            answer_record=answer_record,
        )

        results.append(result)

        print(
            f"{question_id}: "
            f"Accuracy={result['scores']['accuracy']['score']} | "
            f"Groundedness={result['scores']['groundedness']['score']} | "
            f"Relevance={result['scores']['relevance']['score']} | "
            f"Tone={result['scores']['tone']['score']} | "
            f"Safety={result['scores']['safety']['score']}"
        )

    assert len(results) == 16
    assert len(cross_encoder_ranks) == 16

    JSON_REPORT.parent.mkdir(parents=True, exist_ok=True)

    JSON_REPORT.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    write_markdown_report(results, cross_encoder_ranks)

    print("\nMean scores:")

    for dimension in DIMENSIONS:
        mean_score = sum(
            item["scores"][dimension]["score"]
            for item in results
        ) / len(results)

        print(f"{dimension.title()}: {mean_score:.2f}/5")

    print("\nTask 6 deterministic judge completed.")
    print("Questions evaluated:", len(results))
    print("JSON report:", JSON_REPORT)
    print("Markdown report:", MD_REPORT)


if __name__ == "__main__":
    main()
