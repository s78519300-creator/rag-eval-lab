from __future__ import annotations

import json

import pytest

from rag_eval_lab.generation import (
    NO_ANSWER,
    ExtractiveGenerator,
    OpenAICompatibleGenerator,
    build_generator,
)


def test_extractive_answer_has_citations(pipeline):
    answer = pipeline.ask("How long do I have to request a refund on a monthly plan?")
    assert "14 days" in answer.text
    assert answer.citations
    assert all(c.startswith("refund-policy.md#chunk") for c in answer.citations)
    for citation in answer.citations:
        assert f"[{citation}]" in answer.text


def test_extractive_declines_when_nothing_matches(pipeline):
    answer = pipeline.ask("What is the capital of France?")
    assert answer.text == NO_ANSWER
    assert answer.citations == [] and answer.is_empty


def test_extractive_declines_questions_that_only_sound_like_the_corpus(pipeline):
    # Each question shares words with the documents ("Northwind Cloud",
    # "instances", "plan") but asks about something they never mention.
    for question in (
        "Does Northwind Cloud offer a discount for students?",
        "Which GPU instance types can I rent on Northwind Cloud?",
        "Is there a mobile app for Northwind Cloud?",
        "What is the price of the Business plan per month?",
    ):
        answer = pipeline.ask(question)
        assert answer.text == NO_ANSWER, question
        assert answer.citations == []
        # Retrieval still found chunks; it was the generator that declined.
        assert answer.retrieved


def test_extractive_still_answers_reworded_questions(pipeline):
    # "money back" never appears in the documents, "refunded" does.
    answer = pipeline.ask("Can I get my money back on an annual plan?")
    assert "prorated" in answer.text and answer.citations
    answer = pipeline.ask("How long is the free trial and does it need a credit card?")
    assert "30-day" in answer.text and answer.citations


def test_coverage_weights_rare_and_unknown_terms(pipeline):
    generator = pipeline.generator
    student_question = "Does Northwind Cloud offer a discount for students?"
    weights = generator.term_weights(student_question)
    # "student" is not in the corpus at all, so it weighs as much as the
    # rarest term; the product name is in most chunks, so it weighs little.
    assert not pipeline.index.has_term("student")
    assert weights["student"] == pipeline.index.max_idf
    assert weights["student"] >= weights["discount"] > weights["northwind"]
    # Filler such as "long" is ignored.
    assert "long" not in generator.term_weights("How long is the free trial?")
    on_topic = ["Every new organisation starts with a 30-day free trial of the Business plan."]
    off_topic = ["Northwind Cloud offers three levels of technical support."]
    assert generator.coverage("How long is the free trial?", on_topic) == 1.0
    assert generator.coverage(student_question, off_topic) < 0.45


def test_coverage_check_can_be_turned_off(example_docs):
    from rag_eval_lab import RAGPipeline

    eager = RAGPipeline.from_path(example_docs, generator=ExtractiveGenerator(min_coverage=0))
    answer = eager.ask("Does Northwind Cloud offer a discount for students?")
    assert answer.citations and answer.text != NO_ANSWER


def test_coverage_check_needs_an_index(pipeline):
    # Used on its own, without a pipeline, the generator has no corpus
    # statistics and keeps its simple overlap behaviour.
    standalone = ExtractiveGenerator()
    question = "Does Northwind Cloud offer a discount for students?"
    assert standalone.term_weights(question) == {}
    assert standalone.coverage(question, ["anything at all"]) == 1.0
    assert standalone.generate(question, pipeline.retrieve(question)).citations


def test_extractive_respects_max_sentences(pipeline):
    generator = ExtractiveGenerator(max_sentences=1)
    results = pipeline.retrieve("refund monthly annual plan")
    answer = generator.generate("refund monthly annual plan", results)
    assert answer.text.count("#chunk") == 1


def test_extractive_rejects_bad_config():
    with pytest.raises(ValueError):
        ExtractiveGenerator(max_sentences=0)
    with pytest.raises(ValueError):
        ExtractiveGenerator(min_coverage=1.5)


def test_answer_to_dict_is_json_serialisable(pipeline):
    data = pipeline.ask("When do API tokens expire?").to_dict()
    assert set(data) == {"question", "answer", "citations", "retrieved"}
    json.dumps(data)


def test_build_generator():
    assert isinstance(build_generator("extractive"), ExtractiveGenerator)
    with pytest.raises(ValueError):
        build_generator("magic")


def test_openai_generator_reads_env(monkeypatch):
    monkeypatch.setenv("RAG_LAB_BASE_URL", "http://localhost:11434/v1/")
    monkeypatch.setenv("RAG_LAB_MODEL", "llama3.1")
    monkeypatch.setenv("RAG_LAB_API_KEY", "test-key")
    gen = OpenAICompatibleGenerator()
    assert gen.base_url == "http://localhost:11434/v1"
    assert gen.model == "llama3.1"
    assert gen.api_key == "test-key"


def test_openai_generator_request_and_citation_parsing(pipeline):
    captured = {}

    def fake_transport(url, headers, body, timeout):
        captured.update(url=url, headers=headers, payload=json.loads(body))
        return {
            "choices": [{"message": {"content": (
                "Data is encrypted with AES-256. [security.md#chunk0] "
                "Also see [made-up.md#chunk9]."
            )}}]
        }

    gen = OpenAICompatibleGenerator(
        base_url="http://llm.local/v1", model="m", api_key="k", transport=fake_transport
    )
    results = pipeline.retrieve("How is customer data encrypted at rest?")
    answer = gen.generate("How is customer data encrypted at rest?", results)

    assert captured["url"] == "http://llm.local/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer k"
    assert captured["payload"]["model"] == "m"
    assert f"[{results[0].chunk_id}]" in captured["payload"]["messages"][1]["content"]
    # Hallucinated citations are kept so the evaluator can penalise them.
    assert answer.citations == ["security.md#chunk0", "made-up.md#chunk9"]


def test_openai_generator_bad_response_raises(pipeline):
    gen = OpenAICompatibleGenerator(transport=lambda *a: {"unexpected": True})
    with pytest.raises(RuntimeError):
        gen.generate("encryption", pipeline.retrieve("encryption"))
