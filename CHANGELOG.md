# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## Unreleased

- Unanswerable questions can carry a `missing` label saying what kind of fact
  the documents lack. The report groups declines by that label
  (`declines_by_missing` in JSON, a table in Markdown). Suggested by a reviewer.

- Example evaluation set: nine more unanswerable questions (12 in total, 20
  questions overall), after a reviewer pointed out that three is too few to
  gate on. They were written before running them and the generator was not
  changed. Result: `declined_unanswerable` is 0.75, not 1.00. In the three
  misses one sentence of the documents covers enough of the question's words
  to pass the coverage check, although the asked-for fact is absent.

## [Unreleased]

### Added
- `required_keywords` in the eval set: if an answer is missing one,
  `keyword_coverage` is 0 for that question and the question is reported as a
  required-keyword failure. `rag-lab eval --fail-on-required` turns that into
  a non-zero exit code.
- Unanswerable questions (`"answerable": false`) and a `refusal_accuracy`
  metric that checks the system answers when it can and declines when it
  cannot. Unanswerable questions are left out of the other metric means.
- Three unanswerable questions in the example eval set, which now has 11
  questions.

- `ExtractiveGenerator` declines when no answer sentence covers what the
  question is about. Question words are weighted by how rare they are in the
  corpus, and a word the corpus never mentions weighs the most. The threshold
  is the new `min_coverage` argument (default 0.45; 0 turns the check off).
  Refusal accuracy on the example set goes from 0.82 to 1.00.

- `declined_unanswerable` and `answered_answerable` metrics, which split
  refusal accuracy by side: unanswerable questions the system declined, and
  answerable questions it answered. A single average cannot tell a missed
  refusal from a false refusal. Both work with `--fail-under`.
- `EvalReport.missed_refusals()` and `EvalReport.false_refusals()`. The
  terminal output and the Markdown report list both, and JSON reports include
  `missed_refusals` and `false_refusals`.

### Changed
- The example eval set marks the key fact of each question as required. The
  wrong answer to `sla-credits` (10% instead of 25%) now scores 0 on keywords
  instead of 0.5.
- JSON reports include `num_unanswerable` and `required_failures`, and each
  example includes `answerable`, `refused` and `missing_required`. Metrics
  that do not apply to an unanswerable question are `null`.
- Python 3.9 is no longer supported or tested. It reached end of life in
  October 2025 and is not available on current GitHub Actions runners. The
  minimum version is now Python 3.10.

## [0.1.0] - 2026-11-08

### Added
- Document loading for `.md` and `.txt` files with word-window chunking
  (configurable size and overlap) and stable `doc#chunkN` ids.
- Pure-Python BM25 retriever with deterministic top-k ranking.
- `ExtractiveGenerator`: offline, deterministic answers with inline citations.
- `OpenAICompatibleGenerator`: optional generator for any OpenAI-compatible
  chat completions endpoint, configured through `RAG_LAB_*` environment variables.
- Evaluation harness: recall@k, precision@k, MRR, keyword coverage, citation
  correctness and groundedness, with terminal, JSON and Markdown reports.
- `--fail-under` quality gates for CI.
- Minimal REST API (`POST /ask`, `GET /health`) on the standard library.
- `rag-lab` CLI with `ingest`, `ask`, `eval` and `serve` commands.
- Northwind Cloud example corpus and an 8-question eval set.
