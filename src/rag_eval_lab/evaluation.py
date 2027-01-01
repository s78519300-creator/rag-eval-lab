"""Evaluation harness for retrieval and answer quality.

Metric definitions (all in ``[0, 1]``, higher is better):

Retrieval - relevance is judged at the *document* level, because eval sets
are much easier to write and maintain that way than per-chunk labels.

* ``recall@k`` - share of relevant documents that appear in the top-k chunks.
* ``precision@k`` - share of the top-k slots filled by chunks from relevant
  documents (empty slots count as misses).
* ``mrr`` - reciprocal rank of the first chunk from a relevant document.

Answer

* ``keyword_coverage`` - share of expected keywords present in the answer.
  A missing *required* keyword scores the whole question 0, so one wrong
  number cannot hide behind the other keywords.
* ``citation_correctness`` - share of cited chunks that belong to a relevant
  document. An answer with no citations scores 0.
* ``groundedness`` - share of answer sentences that are supported by a
  retrieved chunk (at least ``support_threshold`` of the sentence's content
  words appear in one chunk).

Refusal

* ``refusal_accuracy`` - 1 when the system answered an answerable question or
  declined an unanswerable one, 0 otherwise.
* ``declined_unanswerable`` - unanswerable questions only: 1 when the system
  declined, 0 when it answered anyway (a missed refusal).
* ``answered_answerable`` - answerable questions only: 1 when the system
  answered, 0 when it declined by mistake (a false refusal).

``refusal_accuracy`` is the average over every question, so it cannot say
which side failed. The other two split it: one mean per kind of question.

Unanswerable examples (``"answerable": false``) have no relevant documents and
no right answer, so they are scored on ``refusal_accuracy`` and
``declined_unanswerable`` only. Every other metric is ``None`` for them and is
left out of the means.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .generation import NO_ANSWER, Answer
from .ingest import PathLike
from .retrieval import RetrievalResult
from .text import split_sentences, strip_citations, tokenize

METRICS = (
    "recall_at_k",
    "precision_at_k",
    "mrr",
    "keyword_coverage",
    "citation_correctness",
    "groundedness",
    "refusal_accuracy",
    "declined_unanswerable",
    "answered_answerable",
)

_SHORT_NAMES = {
    "recall_at_k": "R@k",
    "precision_at_k": "P@k",
    "mrr": "MRR",
    "keyword_coverage": "Keywords",
    "citation_correctness": "Citations",
    "groundedness": "Grounded",
    "refusal_accuracy": "Refusal",
    "declined_unanswerable": "Declined",
    "answered_answerable": "Answered",
}

# Phrases that mark an answer as a refusal when it carries no citations. This
# is a lexical proxy, like keyword coverage: cheap and deterministic, but a
# model that declines in unusual words will be counted as having answered.
REFUSAL_MARKERS = (
    "could not find",
    "couldn't find",
    "cannot find",
    "can't find",
    "unable to find",
    "not able to find",
    "do not know",
    "don't know",
    "no answer",
    "does not contain",
    "doesn't contain",
    "does not mention",
    "doesn't mention",
    "not mentioned",
    "no information",
)


@dataclass(frozen=True)
class EvalExample:
    """One labelled question from the eval set."""

    id: str
    question: str
    expected_keywords: List[str]
    relevant_docs: List[str]
    required_keywords: List[str] = field(default_factory=list)
    answerable: bool = True
    # For an unanswerable question: what kind of fact the documents lack
    # ("number", "yes_no", "name", ...). Free text, used to group the report.
    missing: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any], default_id: str) -> "EvalExample":
        answerable = data.get("answerable", True)
        if not isinstance(answerable, bool):
            raise ValueError(f"Eval example {default_id}: 'answerable' must be true or false")
        # An unanswerable question has no document that answers it.
        needed = ("question", "relevant_docs") if answerable else ("question",)
        missing = [key for key in needed if key not in data]
        if missing:
            raise ValueError(f"Eval example {default_id} is missing fields: {', '.join(missing)}")
        if not answerable:
            labelled = [
                key
                for key in ("relevant_docs", "expected_keywords", "required_keywords")
                if data.get(key)
            ]
            if labelled:
                raise ValueError(
                    f"Eval example {default_id} is marked unanswerable, "
                    f"so it cannot have {', '.join(labelled)}"
                )
        if answerable and data.get("missing"):
            raise ValueError(
                f"Eval example {default_id} is answerable, so it cannot have 'missing'"
            )
        return cls(
            id=str(data.get("id", default_id)),
            question=str(data["question"]),
            expected_keywords=[str(k) for k in data.get("expected_keywords", [])],
            relevant_docs=[str(d) for d in data.get("relevant_docs", [])],
            required_keywords=[str(k) for k in data.get("required_keywords", [])],
            answerable=answerable,
            missing=str(data["missing"]) if data.get("missing") else None,
        )


def load_evalset(path: PathLike) -> List[EvalExample]:
    """Load a JSONL eval set. Blank lines and ``//`` comment lines are skipped."""
    examples: List[EvalExample] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc
            examples.append(EvalExample.from_dict(data, default_id=f"q{len(examples) + 1}"))
    if not examples:
        raise ValueError(f"Eval set {path} contains no examples")
    return examples


# --- retrieval metrics ------------------------------------------------------


def recall_at_k(retrieved_docs: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Share of relevant documents found among the first ``k`` retrieved items."""
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    return len(relevant_set & set(retrieved_docs[:k])) / len(relevant_set)


def precision_at_k(retrieved_docs: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Share of the first ``k`` retrieved items that come from relevant documents."""
    if k <= 0:
        return 0.0
    relevant_set = set(relevant)
    return sum(1 for doc in retrieved_docs[:k] if doc in relevant_set) / k


def reciprocal_rank(retrieved_docs: Sequence[str], relevant: Sequence[str]) -> float:
    """``1 / rank`` of the first relevant item, or 0 if none was retrieved."""
    relevant_set = set(relevant)
    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc in relevant_set:
            return 1.0 / rank
    return 0.0


# --- answer metrics ---------------------------------------------------------


def missing_keywords(answer_text: str, keywords: Sequence[str]) -> List[str]:
    """The ``keywords`` that do not appear (case-insensitively) in the answer."""
    text = strip_citations(answer_text).lower()
    return [kw for kw in keywords if kw.lower() not in text]


def keyword_coverage(
    answer_text: str, keywords: Sequence[str], required: Sequence[str] = ()
) -> float:
    """Share of ``keywords`` and ``required`` that appear in the answer.

    ``required`` keywords are the facts the answer is wrong without, such as
    the number the question asks for. If any of them is missing the score is
    0, whatever else the answer contains.
    """
    if missing_keywords(answer_text, required):
        return 0.0
    wanted = list(dict.fromkeys(list(keywords) + list(required)))
    if not wanted:
        return 1.0
    return (len(wanted) - len(missing_keywords(answer_text, wanted))) / len(wanted)


def citation_correctness(citations: Sequence[str], relevant: Sequence[str]) -> float:
    """Share of cited chunk ids whose document is in ``relevant``."""
    if not citations:
        return 0.0
    relevant_set = set(relevant)
    return sum(1 for c in citations if c.split("#", 1)[0] in relevant_set) / len(citations)


def groundedness(
    answer_text: str, results: Sequence[RetrievalResult], support_threshold: float = 0.7
) -> float:
    """Share of answer sentences supported by at least one retrieved chunk."""
    sentences = split_sentences(strip_citations(answer_text))
    if not sentences:
        return 0.0
    chunk_terms = [set(tokenize(r.chunk.text)) for r in results]
    supported = 0
    for sentence in sentences:
        terms = set(tokenize(sentence))
        if not terms:
            continue
        best = max((len(terms & ct) / len(terms) for ct in chunk_terms), default=0.0)
        if best >= support_threshold:
            supported += 1
    return supported / len(sentences)


# --- refusal ----------------------------------------------------------------


def is_refusal(answer: Answer) -> bool:
    """True when the generator declined to answer instead of giving one.

    An answer counts as a refusal when it cites nothing and its text is the
    built-in ``NO_ANSWER`` message or contains one of ``REFUSAL_MARKERS``.
    An answer that cites a source is treated as an attempt to answer, even if
    it also hedges.
    """
    if answer.citations:
        return False
    text = answer.text.strip().lower()
    if not text or text == NO_ANSWER.lower():
        return True
    return any(marker in text for marker in REFUSAL_MARKERS)


# --- harness ----------------------------------------------------------------


@dataclass
class ExampleResult:
    """Per-question metrics plus the artefacts needed to debug a failure."""

    id: str
    question: str
    answer: str
    citations: List[str]
    retrieved: List[str]
    metrics: Dict[str, Optional[float]]
    answerable: bool = True
    refused: bool = False
    missing_required: List[str] = field(default_factory=list)
    missing: Optional[str] = None

    def low_metrics(self, threshold: float = 0.5) -> Dict[str, float]:
        """Metrics that apply to this question and scored below ``threshold``."""
        return {m: v for m, v in self.metrics.items() if v is not None and v < threshold}


@dataclass
class EvalReport:
    """Aggregated results of an evaluation run."""

    k: int
    results: List[ExampleResult]
    config: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, float]:
        """Mean of every metric across the examples it applies to.

        Unanswerable examples only have refusal scores, so they do not pull
        the retrieval and answer means up or down. ``declined_unanswerable``
        is the mean over unanswerable examples and ``answered_answerable`` the
        mean over answerable ones. A metric that applies to no example at all
        is reported as 0.0.
        """
        means: Dict[str, float] = {}
        for name in METRICS:
            values = [r.metrics[name] for r in self.results if r.metrics.get(name) is not None]
            means[name] = round(sum(values) / len(values), 4) if values else 0.0
        return means

    def missed_refusals(self) -> List[ExampleResult]:
        """Unanswerable examples the system answered instead of declining."""
        return [r for r in self.results if not r.answerable and not r.refused]

    def false_refusals(self) -> List[ExampleResult]:
        """Answerable examples the system declined by mistake."""
        return [r for r in self.results if r.answerable and r.refused]

    def declines_by_missing(self) -> Dict[str, Dict[str, int]]:
        """Unanswerable examples grouped by their ``missing`` label.

        Shows which kind of missing fact the system fails to notice. Examples
        without a label are grouped under ``"unlabelled"``.
        """
        groups: Dict[str, Dict[str, int]] = {}
        for result in self.results:
            if result.answerable:
                continue
            group = groups.setdefault(result.missing or "unlabelled", {"declined": 0, "total": 0})
            group["total"] += 1
            group["declined"] += 1 if result.refused else 0
        return dict(sorted(groups.items()))

    def required_failures(self) -> List[ExampleResult]:
        """Answerable examples whose answer is missing a required keyword."""
        return [r for r in self.results if r.missing_required]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "k": self.k,
            "num_examples": len(self.results),
            "num_unanswerable": sum(1 for r in self.results if not r.answerable),
            "required_failures": [r.id for r in self.required_failures()],
            "missed_refusals": [r.id for r in self.missed_refusals()],
            "false_refusals": [r.id for r in self.false_refusals()],
            "declines_by_missing": self.declines_by_missing(),
            "config": self.config,
            "summary": self.summary(),
            "examples": [asdict(r) for r in self.results],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def _rows(self) -> List[List[str]]:
        def cell(value: Optional[float]) -> str:
            return "-" if value is None else f"{value:.2f}"

        rows = [[r.id] + [cell(r.metrics.get(m)) for m in METRICS] for r in self.results]
        summary = self.summary()
        rows.append(["mean"] + [f"{summary[m]:.2f}" for m in METRICS])
        return rows

    def _headers(self) -> List[str]:
        return ["id"] + [_SHORT_NAMES[m].replace("@k", f"@{self.k}") for m in METRICS]

    def format_table(self) -> str:
        """Fixed-width text table for terminal output."""
        headers = self._headers()
        rows = self._rows()
        widths = [max(len(row[i]) for row in [headers] + rows) for i in range(len(headers))]

        def fmt(row: List[str]) -> str:
            first = row[0].ljust(widths[0])
            rest = [cell.rjust(w) for cell, w in zip(row[1:], widths[1:], strict=True)]
            return "  ".join([first] + rest)

        rule = "-" * len(fmt(headers))
        lines = [fmt(headers), rule] + [fmt(r) for r in rows[:-1]] + [rule, fmt(rows[-1])]
        return "\n".join(lines)

    def to_markdown(self) -> str:
        """Markdown report with a summary, a per-question table and failures."""
        headers = self._headers()
        summary = self.summary()
        lines = [
            "# RAG evaluation report",
            "",
            f"- Examples: **{len(self.results)}**",
            f"- Unanswerable examples: **{sum(1 for r in self.results if not r.answerable)}**",
            f"- Retrieval depth (k): **{self.k}**",
        ]
        num_unanswerable = sum(1 for r in self.results if not r.answerable)
        lines += [
            f"- Missed refusals (answered an unanswerable question): "
            f"**{len(self.missed_refusals())} of {num_unanswerable}**",
            f"- False refusals (declined an answerable question): "
            f"**{len(self.false_refusals())} of {len(self.results) - num_unanswerable}**",
        ]
        for key, value in self.config.items():
            lines.append(f"- {key.replace('_', ' ').capitalize()}: `{value}`")
        lines += ["", "## Summary", "", "| Metric | Score |", "| --- | ---: |"]
        lines += [f"| {name} | {summary[name]:.3f} |" for name in METRICS]
        by_missing = self.declines_by_missing()
        if any(label != "unlabelled" for label in by_missing):
            lines += [
                "",
                "## Unanswerable questions by what is missing",
                "",
                "| Missing | Declined |",
                "| --- | ---: |",
            ]
            lines += [
                f"| {label} | {group['declined']} of {group['total']} |"
                for label, group in by_missing.items()
            ]
        lines += [
            "",
            "## Per-question results",
            "",
            "| " + " | ".join(headers) + " |",
            "| --- | " + " | ".join("---:" for _ in headers[1:]) + " |",
        ]
        lines += ["| " + " | ".join(row) + " |" for row in self._rows()[:-1]]

        weak = [r for r in self.results if r.low_metrics() or r.missing_required]
        lines += ["", "## Questions to review", ""]
        if not weak:
            lines.append("Every question scored at least 0.5 on every metric.")
        for r in weak:
            low = ", ".join(f"{m}={v:.2f}" for m, v in r.low_metrics().items())
            lines += [f"### {r.id}: {r.question}", "", f"- Low metrics: {low}"]
            if r.missing_required:
                lines.append(f"- Missing required keywords: {', '.join(r.missing_required)}")
            if not r.answerable and not r.refused:
                lines.append("- Expected a refusal: no document answers this question.")
            if r.answerable and r.refused:
                lines.append("- The system declined, but a document answers this question.")
            lines += [
                f"- Retrieved: {', '.join(r.retrieved) or '(nothing)'}",
                f"- Answer: {r.answer}",
                "",
            ]
        return "\n".join(lines).rstrip() + "\n"


def evaluate_example(
    example: EvalExample, answer: Answer, k: int, support_threshold: float = 0.7
) -> ExampleResult:
    """Score a single answer against its labelled example."""
    retrieved_docs = [r.doc_id for r in answer.retrieved]
    refused = is_refusal(answer)
    metrics: Dict[str, Optional[float]]
    missing_required: List[str] = []
    if example.answerable:
        missing_required = missing_keywords(answer.text, example.required_keywords)
        metrics = {
            "recall_at_k": recall_at_k(retrieved_docs, example.relevant_docs, k),
            "precision_at_k": precision_at_k(retrieved_docs, example.relevant_docs, k),
            "mrr": reciprocal_rank(retrieved_docs[:k], example.relevant_docs),
            "keyword_coverage": keyword_coverage(
                answer.text, example.expected_keywords, example.required_keywords
            ),
            "citation_correctness": citation_correctness(answer.citations, example.relevant_docs),
            "groundedness": groundedness(answer.text, answer.retrieved, support_threshold),
            "refusal_accuracy": 0.0 if refused else 1.0,
            "declined_unanswerable": None,
            "answered_answerable": 0.0 if refused else 1.0,
        }
    else:
        # Nothing to retrieve and nothing to say: the only right move is to decline.
        metrics = {name: None for name in METRICS}
        metrics["refusal_accuracy"] = 1.0 if refused else 0.0
        metrics["declined_unanswerable"] = 1.0 if refused else 0.0
    return ExampleResult(
        id=example.id,
        question=example.question,
        answer=answer.text,
        citations=list(answer.citations),
        retrieved=[r.chunk_id for r in answer.retrieved],
        metrics={
            name: None if value is None else round(value, 4) for name, value in metrics.items()
        },
        answerable=example.answerable,
        refused=refused,
        missing_required=missing_required,
        missing=example.missing,
    )


def run_evaluation(
    pipeline: Any,
    examples: Sequence[EvalExample],
    k: Optional[int] = None,
    support_threshold: float = 0.7,
) -> EvalReport:
    """Ask every question through ``pipeline`` and score the answers.

    ``pipeline`` is anything with an ``ask(question, k=...)`` method returning
    an :class:`~rag_eval_lab.generation.Answer` and a ``top_k`` attribute,
    which keeps the harness usable with custom pipelines.
    """
    depth = k or pipeline.top_k
    results = [
        evaluate_example(ex, pipeline.ask(ex.question, k=depth), depth, support_threshold)
        for ex in examples
    ]
    config = {"generator": getattr(getattr(pipeline, "generator", None), "name", "custom")}
    return EvalReport(k=depth, results=results, config=config)
