from __future__ import annotations

import json

import pytest

from rag_eval_lab.evaluation import (
    METRICS,
    EvalExample,
    EvalReport,
    citation_correctness,
    evaluate_example,
    groundedness,
    is_refusal,
    keyword_coverage,
    load_evalset,
    missing_keywords,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    run_evaluation,
)
from rag_eval_lab.generation import NO_ANSWER, Answer, ExtractiveGenerator
from rag_eval_lab.ingest import Chunk
from rag_eval_lab.pipeline import RAGPipeline
from rag_eval_lab.retrieval import RetrievalResult


def test_retrieval_metrics():
    retrieved = ["b.md", "a.md", "a.md"]
    assert recall_at_k(retrieved, ["a.md", "c.md"], k=3) == 0.5
    assert recall_at_k(retrieved, ["a.md"], k=1) == 0.0
    assert precision_at_k(retrieved, ["a.md"], k=3) == pytest.approx(2 / 3)
    assert precision_at_k(["a.md"], ["a.md"], k=3) == pytest.approx(1 / 3)
    assert reciprocal_rank(retrieved, ["a.md"]) == 0.5
    assert reciprocal_rank(retrieved, ["z.md"]) == 0.0


def test_keyword_coverage_is_case_insensitive():
    assert keyword_coverage("Refunds within 14 Days. [x.md#chunk0]", ["14 days", "AES"]) == 0.5
    assert keyword_coverage("anything", []) == 1.0


def test_required_keyword_fails_the_question():
    wrong = "Uptime between 99.0% and 99.95% earns a 10% credit. [sla.md#chunk1]"
    right = "Uptime below 99.0% earns a 25% credit. [sla.md#chunk1]"
    # Without a required keyword the wrong number still earns half marks.
    assert keyword_coverage(wrong, ["25%", "credit"]) == 0.5
    # Marking the number as required turns that into a clear failure.
    assert keyword_coverage(wrong, ["credit"], required=["25%"]) == 0.0
    assert keyword_coverage(right, ["credit"], required=["25%"]) == 1.0
    # Required keywords count towards coverage, and repeats are not double counted.
    assert keyword_coverage(right, ["credit", "invoice"], required=["25%"]) == pytest.approx(2 / 3)
    assert keyword_coverage(right, ["25%"], required=["25%"]) == 1.0
    assert missing_keywords(wrong, ["25%", "CREDIT"]) == ["25%"]


def _answer(text, citations=(), chunk_text="Uptime below 99.0% earns a 25% credit."):
    chunk = Chunk("sla.md", 0, chunk_text)
    retrieved = [RetrievalResult(chunk=chunk, score=1.0, rank=1)]
    return Answer(question="q", text=text, citations=list(citations), retrieved=retrieved)


def test_is_refusal():
    assert is_refusal(_answer(NO_ANSWER))
    assert is_refusal(_answer("Sorry, I couldn't find that in the context."))
    assert is_refusal(_answer(""))
    # No citation, but a real attempt at an answer.
    assert not is_refusal(_answer("The credit is 25%."))
    # A cited answer is an attempt to answer, even when it hedges.
    assert not is_refusal(_answer("I could not find more, but it is 25%.", ["sla.md#chunk0"]))


def test_evaluate_example_reports_missing_required_keywords():
    example = EvalExample(
        id="sla-credits",
        question="What credit do I get below 99.0%?",
        expected_keywords=["credit"],
        relevant_docs=["sla.md"],
        required_keywords=["25%"],
    )
    wrong = evaluate_example(example, _answer("You get a 10% credit.", ["sla.md#chunk0"]), k=3)
    assert wrong.missing_required == ["25%"]
    assert wrong.metrics["keyword_coverage"] == 0.0
    assert wrong.metrics["refusal_accuracy"] == 1.0
    right = evaluate_example(example, _answer("You get a 25% credit.", ["sla.md#chunk0"]), k=3)
    assert right.missing_required == []
    assert right.metrics["keyword_coverage"] == 1.0
    # Declining a question the documents do answer is a refusal error.
    declined = evaluate_example(example, _answer(NO_ANSWER), k=3)
    assert declined.refused and declined.metrics["refusal_accuracy"] == 0.0
    # The split metrics say which side it was: a false refusal.
    assert declined.metrics["answered_answerable"] == 0.0
    assert declined.metrics["declined_unanswerable"] is None
    assert wrong.metrics["answered_answerable"] == 1.0


def test_unanswerable_example_is_scored_on_refusal_only():
    example = EvalExample.from_dict(
        {"question": "What is the capital of France?", "answerable": False}, default_id="q1"
    )
    assert example.relevant_docs == [] and not example.answerable

    refused = evaluate_example(example, _answer(NO_ANSWER), k=3)
    assert refused.metrics["refusal_accuracy"] == 1.0
    assert refused.metrics["declined_unanswerable"] == 1.0
    scored = {"refusal_accuracy", "declined_unanswerable"}
    assert all(refused.metrics[m] is None for m in METRICS if m not in scored)
    assert refused.low_metrics() == {}

    answered = evaluate_example(example, _answer("Paris. [sla.md#chunk0]", ["sla.md#chunk0"]), k=3)
    assert answered.metrics["refusal_accuracy"] == 0.0
    assert answered.metrics["declined_unanswerable"] == 0.0
    assert answered.low_metrics() == {"refusal_accuracy": 0.0, "declined_unanswerable": 0.0}


def test_citation_correctness():
    assert citation_correctness(["a.md#chunk0", "b.md#chunk1"], ["a.md"]) == 0.5
    assert citation_correctness([], ["a.md"]) == 0.0


def test_groundedness_detects_unsupported_sentences():
    chunk = Chunk("a.md", 0, "Data is encrypted at rest with AES-256 keys.")
    results = [RetrievalResult(chunk=chunk, score=1.0, rank=1)]
    grounded = "Data is encrypted at rest with AES-256. [a.md#chunk0]"
    mixed = grounded + " The moon is made of green cheese entirely."
    assert groundedness(grounded, results) == 1.0
    assert groundedness(mixed, results) == 0.5
    assert groundedness("", results) == 0.0


# Unanswerable questions the example generator answers anyway.
MISSED_REFUSALS = ["na-premium-phone-number", "na-bounty-payout", "na-member-limit"]


def test_load_evalset(example_evalset):
    examples = load_evalset(example_evalset)
    assert len(examples) == 20
    assert examples[0].relevant_docs == ["refund-policy.md"]
    assert examples[3].required_keywords == ["25%"]
    assert [e.id for e in examples if not e.answerable] == [
        "na-off-topic",
        "na-student-discount",
        "na-gpu-instances",
        "na-annual-cancel-fee",
        "na-premium-phone-number",
        "na-hipaa",
        "na-business-price",
        "na-bounty-payout",
        "na-backup-retention",
        "na-member-limit",
        "na-crypto-payment",
        "na-data-deletion",
    ]


def test_load_evalset_reports_bad_lines(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"question": "q", "relevant_docs": []}\n{not json}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:2"):
        load_evalset(path)
    path.write_text('{"relevant_docs": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing fields: question"):
        load_evalset(path)
    path.write_text('{"question": "q"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing fields: relevant_docs"):
        load_evalset(path)
    path.write_text('{"question": "q", "answerable": "no"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="'answerable' must be true or false"):
        load_evalset(path)
    path.write_text(
        '{"question": "q", "answerable": false, "relevant_docs": ["a.md"]}\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="cannot have relevant_docs"):
        load_evalset(path)


def test_full_evaluation_on_examples(pipeline, example_evalset):
    report = run_evaluation(pipeline, load_evalset(example_evalset))
    summary = report.summary()
    assert set(summary) == set(METRICS)
    assert all(0.0 <= v <= 1.0 for v in summary.values())
    # The example corpus is small and clean, so retrieval should be near perfect.
    assert summary["recall_at_k"] >= 0.9
    assert summary["mrr"] >= 0.9
    assert summary["groundedness"] >= 0.9
    # Unanswerable questions are left out of the retrieval and answer means.
    assert summary["precision_at_k"] == pytest.approx(0.5833, abs=1e-4)
    # The generator answers all 8 answerable questions and declines 9 of the
    # 12 unanswerable ones. The three it answers anyway use only words the
    # corpus mostly contains ("phone", "bug bounty", "invite teammates"), so
    # one sentence covers enough of the question to pass the coverage check.
    assert summary["refusal_accuracy"] == pytest.approx(17 / 20, abs=1e-4)
    assert summary["declined_unanswerable"] == pytest.approx(9 / 12, abs=1e-4)
    assert summary["answered_answerable"] == 1.0
    assert [r.id for r in report.missed_refusals()] == MISSED_REFUSALS
    assert report.false_refusals() == []
    # sla-credits gives 10% where the documents say 25%.
    assert [r.id for r in report.required_failures()] == ["sla-credits"]


def test_report_formats(pipeline, example_evalset):
    report = run_evaluation(pipeline, load_evalset(example_evalset), k=2)
    data = json.loads(report.to_json())
    assert data["k"] == 2 and data["num_examples"] == 20
    assert data["num_unanswerable"] == 12
    assert data["required_failures"] == ["sla-credits"]
    table = report.format_table()
    assert "R@2" in table and "Refusal" in table
    # Metrics that do not apply to an unanswerable question are shown as "-".
    off_topic = next(line for line in table.splitlines() if line.startswith("na-off-topic"))
    assert off_topic.split()[1:] == ["-"] * 6 + ["1.00", "1.00", "-"]
    assert data["missed_refusals"] == MISSED_REFUSALS and data["false_refusals"] == []
    markdown = report.to_markdown()
    assert markdown.startswith("# RAG evaluation report")
    assert "| recall_at_k |" in markdown
    assert "- Missing required keywords: 25%" in markdown
    assert "- Missed refusals (answered an unanswerable question): **3 of 12**" in markdown


def test_report_flags_answers_to_unanswerable_questions(example_docs, example_evalset):
    # With the coverage check off, the generator answers anything that shares
    # a few words with the corpus, which is what the harness should catch.
    eager = RAGPipeline.from_path(example_docs, generator=ExtractiveGenerator(min_coverage=0))
    report = run_evaluation(eager, load_evalset(example_evalset))
    assert report.summary()["refusal_accuracy"] == pytest.approx(9 / 20, abs=1e-4)
    wrong = [r.id for r in report.missed_refusals()]
    assert len(wrong) == 11 and "na-off-topic" not in wrong
    # The single average hides which side failed; the split shows it. One of
    # twelve unanswerable questions was declined, and no answerable question
    # was declined by mistake.
    summary = report.summary()
    assert summary["declined_unanswerable"] == pytest.approx(1 / 12, abs=1e-4)
    assert summary["answered_answerable"] == 1.0
    assert report.false_refusals() == []
    assert "- Expected a refusal: no document answers this question." in report.to_markdown()
    assert "- Missed refusals (answered an unanswerable question): **11 of 12**" in (
        report.to_markdown()
    )


def test_summary_separates_false_refusals_from_missed_refusals():
    answerable = EvalExample(
        id="a", question="q", expected_keywords=["credit"], relevant_docs=["sla.md"]
    )
    unanswerable = EvalExample(
        id="u", question="q", expected_keywords=[], relevant_docs=[], answerable=False
    )
    results = [
        evaluate_example(answerable, _answer(NO_ANSWER), k=3),
        evaluate_example(unanswerable, _answer(NO_ANSWER), k=3),
    ]
    report = EvalReport(k=3, results=results)
    summary = report.summary()
    # Same overall score as one missed refusal would give, but a different fix.
    assert summary["refusal_accuracy"] == 0.5
    assert summary["declined_unanswerable"] == 1.0
    assert summary["answered_answerable"] == 0.0
    assert [r.id for r in report.false_refusals()] == ["a"]
    assert report.missed_refusals() == []
    markdown = report.to_markdown()
    assert "- False refusals (declined an answerable question): **1 of 1**" in markdown
    assert "- The system declined, but a document answers this question." in markdown


def test_declines_are_grouped_by_what_is_missing(pipeline, example_evalset):
    report = run_evaluation(pipeline, load_evalset(example_evalset))
    groups = report.declines_by_missing()
    # Every miss asks for a number, but only half the number questions are missed.
    assert groups == {
        "name": {"declined": 1, "total": 1},
        "number": {"declined": 3, "total": 6},
        "topic": {"declined": 1, "total": 1},
        "yes_no": {"declined": 4, "total": 4},
    }
    assert report.to_dict()["declines_by_missing"] == groups
    assert "| number | 3 of 6 |" in report.to_markdown()


def test_missing_label_is_only_for_unanswerable_questions():
    with pytest.raises(ValueError, match="cannot have 'missing'"):
        EvalExample.from_dict(
            {"question": "q", "relevant_docs": ["a.md"], "missing": "number"}, default_id="q1"
        )
    example = EvalExample.from_dict(
        {"question": "q", "answerable": False, "missing": "number"}, default_id="q1"
    )
    assert example.missing == "number"
