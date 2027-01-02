# rag-eval-lab

[![CI](https://github.com/s78519300-creator/rag-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/s78519300-creator/rag-eval-lab/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Document Q&A with cited answers, plus an evaluation harness that tells you whether those answers are any good.**

rag-eval-lab is a small, readable Retrieval-Augmented Generation (RAG) system:
it loads your documents, retrieves the relevant passages with BM25, and answers
questions with inline citations such as `[refund-policy.md#chunk0]`. Alongside
it ships an evaluation harness that scores retrieval and answer quality over a
labelled question set, so changes to chunking, retrieval or prompts can be
measured instead of eyeballed.

It runs **fully offline with zero dependencies** by default. When you want a
real LLM, point it at any OpenAI-compatible endpoint with three environment
variables.

---

> **Want your own RAG system or agent checked?** I do fixed-price evaluation work. For agents that change something (refunds, emails, bookings), the offer and prices are in [AUDIT.md](https://github.com/s78519300-creator/onceguard/blob/main/AUDIT.md). For RAG answer quality (answers that look grounded but are wrong, questions it should have declined), open an issue titled "Audit" and tell me what you run; scope and price are agreed in writing before any work starts.

## Why evaluation matters for RAG

A RAG system can fail in several independent places, and a fluent answer hides
all of them:

- **Retrieval misses** - the right passage never reaches the generator, so the
  model answers from nothing (or from its training data).
- **Ranking problems** - the right passage is retrieved, but buried under
  noise that dilutes the context.
- **Unsupported answers** - the generator adds claims that are not in the
  retrieved text.
- **Wrong citations** - the answer points at sources that do not back it up,
  which is arguably worse than no citation at all.

Each of these needs its own metric. "The demo looked fine" does not survive a
new embedding model, a chunk-size tweak or a prompt rewrite. A fixed eval set
with per-question scores does, and it can run in CI on every pull request.

## Features

- **Ingestion** - `.md` / `.txt` loading, word-window chunking with
  configurable size and overlap, stable `doc#chunkN` ids for citations.
- **Retrieval** - pure-Python Okapi BM25 with deterministic top-k ranking.
- **Generation**
  - `ExtractiveGenerator` (default): picks the retrieved sentences that best
    match the question and cites each one, and declines when no sentence
    covers what the question is about. Offline and deterministic, which
    makes it a good baseline and a stable test fixture.
  - `OpenAICompatibleGenerator`: calls any `/chat/completions` endpoint
    (OpenAI, vLLM, Ollama, LM Studio, gateways) using only `urllib`.
- **Evaluation** - recall@k, precision@k, MRR, keyword coverage with required
  keywords, citation correctness, groundedness and refusal accuracy on
  unanswerable questions; terminal table, JSON and Markdown reports;
  `--fail-under` and `--fail-on-required` quality gates for CI.
- **REST API** - `POST /ask` and `GET /health` on the standard library's
  `http.server`.
- **CLI** - `rag-lab ingest | ask | eval | serve`, also available as
  `python -m rag_eval_lab`.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        D[".md / .txt files"] --> L[load_documents]
        L --> C["chunk_documents<br/>size + overlap"]
    end
    C --> I[(BM25Index)]

    Q[Question] --> R[retrieve top-k]
    I --> R
    R --> G{Generator}
    G -->|default| E[ExtractiveGenerator]
    G -->|optional| O[OpenAICompatibleGenerator]
    E --> A["Answer + citations"]
    O --> A

    A --> CLI[rag-lab CLI]
    A --> API["REST API<br/>POST /ask"]

    subgraph Evaluation
        S[evalset.jsonl] --> H[run_evaluation]
        A --> H
        H --> M["recall@k, precision@k, MRR<br/>keywords, citations, groundedness, refusals"]
        M --> REP["table / JSON / Markdown"]
    end
```

## Quickstart

```bash
git clone https://github.com/s78519300-creator/rag-eval-lab.git
cd rag-eval-lab
pip install -e .            # no runtime dependencies
```

The repository includes a small corpus for a fictional company, Northwind
Cloud (refund policy, SLA, security, onboarding, support), and an 11-question
eval set: 8 questions the documents answer and 3 they do not.

### Index the documents

```console
$ rag-lab ingest --docs examples/docs
Indexed 5 documents into 12 chunks (avg 101.5 words/chunk)
  onboarding.md                2 chunks
  refund-policy.md             2 chunks
  security.md                  3 chunks
  sla.md                       3 chunks
  support.md                   2 chunks
```

### Ask a question

```console
$ rag-lab ask "How long do I have to request a refund on a monthly plan?" --docs examples/docs
Q: How long do I have to request a refund on a monthly plan?

A: Customers on monthly plans can request a full refund within 14 days of their first
   payment. [refund-policy.md#chunk0] After the first 14 days, monthly plans are not
   refundable, but you can cancel at any time and keep access until the end of the
   current billing period. [refund-policy.md#chunk0]

Sources:
 * 1. refund-policy.md#chunk0      score=6.555
   2. refund-policy.md#chunk1      score=4.659
   3. sla.md#chunk0                score=4.154
```

`*` marks the retrieved chunks the answer actually cites. Add `--json` for
machine-readable output or `--show-context` to print the retrieved text.

A question with nothing in common with the corpus gets a refusal rather than a
guess:

```console
$ rag-lab ask "What is the capital of France?" --docs examples/docs
Q: What is the capital of France?

A: I could not find an answer to that in the provided documents.

Sources:
```

The harder case is a question that sounds like the corpus but is not answered
by it. It shares words such as "Northwind Cloud" with many sentences, so plain
word overlap would return one of them:

```console
$ rag-lab ask "Does Northwind Cloud offer a discount for students?" --docs examples/docs
Q: Does Northwind Cloud offer a discount for students?

A: I could not find an answer to that in the provided documents.

Sources:
   1. support.md#chunk0            score=2.923
   2. refund-policy.md#chunk0      score=2.871
   3. security.md#chunk0           score=1.220
```

Retrieval still finds chunks, but the generator declines. It weights each
question word by how rare it is in the corpus, and a word the corpus never
mentions ("students") gets the highest weight. If no answer sentence covers at
least 45% of that weight, it says it could not find an answer.

This check is lexical, so it leans towards declining. On 16 extra questions
that were not used to choose the threshold, it declined all 8 unanswerable
ones and answered 7 of the 8 answerable ones. It does worse on
questions whose main words do appear in the documents: see the three misses in
the evaluation below. The miss was "Which compliance
certifications does Northwind Cloud hold?": the documents say "certified", and
the generator does not know the two words are related. Pass
`ExtractiveGenerator(min_coverage=0)` to turn the check off.

### Run the evaluation

```console
$ rag-lab eval --docs examples/docs --evalset examples/evalset.jsonl --md-out reports/eval.md
Evaluated 20 questions (k=3, generator=extractive)

id                        R@3   P@3   MRR  Keywords  Citations  Grounded  Refusal  Declined  Answered
-----------------------------------------------------------------------------------------------------
refund-window            1.00  0.67  1.00      1.00       1.00      1.00     1.00         -      1.00
refund-usage             1.00  0.33  1.00      1.00       1.00      1.00     1.00         -      1.00
sla-uptime               1.00  0.67  1.00      1.00       1.00      1.00     1.00         -      1.00
sla-credits              1.00  0.67  1.00      0.00       1.00      1.00     1.00         -      1.00
encryption               1.00  1.00  1.00      1.00       1.00      1.00     1.00         -      1.00
api-tokens               1.00  0.33  1.00      1.00       1.00      1.00     1.00         -      1.00
free-trial               1.00  0.33  1.00      1.00       1.00      1.00     1.00         -      1.00
sev1-response            1.00  0.67  1.00      1.00       1.00      1.00     1.00         -      1.00
na-off-topic                -     -     -         -          -         -     1.00      1.00         -
na-student-discount         -     -     -         -          -         -     1.00      1.00         -
na-gpu-instances            -     -     -         -          -         -     1.00      1.00         -
na-annual-cancel-fee        -     -     -         -          -         -     1.00      1.00         -
na-premium-phone-number     -     -     -         -          -         -     0.00      0.00         -
na-hipaa                    -     -     -         -          -         -     1.00      1.00         -
na-business-price           -     -     -         -          -         -     1.00      1.00         -
na-bounty-payout            -     -     -         -          -         -     0.00      0.00         -
na-backup-retention         -     -     -         -          -         -     1.00      1.00         -
na-member-limit             -     -     -         -          -         -     0.00      0.00         -
na-crypto-payment           -     -     -         -          -         -     1.00      1.00         -
na-data-deletion            -     -     -         -          -         -     1.00      1.00         -
-----------------------------------------------------------------------------------------------------
mean                     1.00  0.58  1.00      0.88       1.00      1.00     0.85      0.75      1.00

Missing required keywords in 1 question: sla-credits (25%)

Answered 3 unanswerable questions (missed refusal): na-premium-phone-number, na-bounty-payout, na-member-limit

```

Reading this output:

- **Retrieval is solid**: every relevant document is found, always at rank 1
  (recall@3 = MRR = 1.0).
- **Precision@3 is 0.58** because most questions have a single relevant
  document, so the remaining top-3 slots are filled with other documents. On a
  corpus this small that is expected; on a real corpus it is the number to
  watch when tuning `--top-k`.
- **`sla-credits` scores 0.00 on keywords.** The question asks for the
  credit when uptime drops *below 99.0%* (25%), and the extractive generator
  picks the neighbouring sentence about the 99.0-99.95% band (10%) instead.
  The answer is grounded and correctly cited, yet still wrong. Both sentences
  sit in the same document, so a document-level citation check cannot tell
  them apart. `25%` is a **required keyword** for this question, so the wrong
  number fails it outright instead of earning half marks for the word
  "credit". It is listed under "Questions to review" in the Markdown report.
- **Refusal accuracy is 0.85.** The twelve `na-` questions have no answer
  in the documents, so the only right response is to decline. The generator
  declines nine and answers three anyway. Metrics that need a right answer
  are shown as `-` for these questions and are left out of the means.
- **Refusals are split by side.** `Declined` is the share of unanswerable
  questions the system declined (0.75), and `Answered` is the share of
  answerable questions it answered (1.00). The single `Refusal` average
  cannot tell a missed refusal (it answered something it should have
  declined) from a false refusal (it declined something the documents
  answer), and the two need opposite fixes. Here every error is on the
  declined side: the generator is too eager, not too cautious.
- **The three misses share one cause.** "What is the phone number for Premium
  support?", "What is the maximum bug bounty payout?" and "How many teammates
  can I invite?" each have enough of their main words in one sentence of the
  documents (phone support, bug bounty, invite teammates) to clear the 45%
  coverage threshold. What is missing is the fact itself, and a word-overlap
  check cannot see that. Word presence alone does not explain it: the bounty
  question is answered although "maximum" and "payout" never appear in the
  documents, and the cancellation-fee question is declined although its main
  words do appear. What decides it is how much of the question one sentence
  covers.
- **Each unanswerable question is labelled with what is missing.** Add
  `"missing": "number"` (or `"yes_no"`, `"name"`, any label you like) and the
  report groups the declines by it. Here all three misses ask for a number,
  but only half of the number questions are missed (3 of 6 declined), while
  every yes/no question is declined (4 of 4). The label alone does not
  predict a miss, and six questions per label is too few to conclude more.
- **Twelve questions is still a small sample.** One miss moves `Declined` by
  0.08. Earlier versions of this set had three, where one miss moved it by a
  third and the score read 1.00. With the coverage check turned off,
  `Declined` drops to 0.08 (it declines only the off-topic question) while
  `Answered` stays at 1.00.

Use `--json-out` for the full per-question report (answers, citations,
retrieved chunks), and `--fail-under METRIC=VALUE` to make the command exit
non-zero when quality regresses:

```bash
rag-lab eval --docs examples/docs --evalset examples/evalset.jsonl \
  --fail-under recall_at_k=0.9 --fail-under groundedness=0.9
```

Add `--fail-on-required` to also exit non-zero when any answer is missing one
of its required keywords. Without it, missing required keywords are reported
but do not change the exit code.

## Metrics explained

All metrics are in `[0, 1]`, higher is better, and are averaged across the
questions they apply to.

| Metric | Question it answers | How it is computed |
| --- | --- | --- |
| `recall_at_k` | Did we retrieve what we needed? | Share of the relevant documents that appear among the top-k chunks. |
| `precision_at_k` | How much of the context is noise? | Share of the k retrieval slots filled by chunks from relevant documents. |
| `mrr` | How high is the first good hit? | `1 / rank` of the first chunk from a relevant document (0 if none). |
| `keyword_coverage` | Does the answer contain the key facts? | Share of the expected and required keywords present in the answer (case-insensitive). 0 if any required keyword is missing. |
| `citation_correctness` | Do the citations point at the right sources? | Share of cited chunks that belong to a relevant document; no citations scores 0. |
| `groundedness` | Is the answer supported by the retrieved text? | Share of answer sentences where at least 70% of the content words appear in a single retrieved chunk. |
| `refusal_accuracy` | Does it answer when it can and decline when it cannot? | 1 if an answerable question was answered or an unanswerable one was declined, otherwise 0. |
| `declined_unanswerable` | Does it decline what it cannot answer? | Unanswerable questions only: 1 if declined, 0 if answered anyway (a missed refusal). |
| `answered_answerable` | Does it answer what it can? | Answerable questions only: 1 if answered, 0 if declined by mistake (a false refusal). |

Retrieval relevance is labelled at the document level. Chunk-level labels go
stale every time the chunking changes; document labels do not, which keeps the
eval set cheap to maintain.

Keyword coverage, groundedness and refusal detection are lexical proxies. They
are fast, deterministic and free, which makes them a good CI gate, but they are
not a substitute for human review or an LLM-as-judge pass on a sample of
answers. A refusal is an answer with no citations that uses the built-in
"could not find" message or a similar phrase, so a model that declines in
unusual words is counted as having answered.

### Eval set format

One JSON object per line:

```json
{"id": "api-tokens", "question": "When do API tokens expire?", "expected_keywords": ["90 days"], "relevant_docs": ["security.md"]}
```

`id` and `expected_keywords` are optional. `relevant_docs` uses the document
path relative to `--docs`.

Two more optional fields make the eval set stricter:

```json
{"id": "sla-credits", "question": "What service credit do I get if uptime falls below 99.0%?", "expected_keywords": ["credit"], "required_keywords": ["25%"], "relevant_docs": ["sla.md"]}
{"id": "na-student-discount", "question": "Does Northwind Cloud offer a discount for students?", "answerable": false}
```

- `required_keywords` lists the facts the answer is wrong without, usually the
  number or name the question asks for. If one is missing, `keyword_coverage`
  is 0 for that question and the question is listed as a required-keyword
  failure.
- `"answerable": false` marks a question the documents do not answer. It takes
  no `relevant_docs` or keywords and is scored on `refusal_accuracy` and
  `declined_unanswerable` only.

## Plugging in a real LLM

Any OpenAI-compatible chat completions API works. Configuration is read from
the environment so keys never land in code or shell history files:

| Variable | Default | Purpose |
| --- | --- | --- |
| `RAG_LAB_BASE_URL` | `https://api.openai.com/v1` | API base URL |
| `RAG_LAB_MODEL` | `gpt-4o-mini` | Model name |
| `RAG_LAB_API_KEY` | falls back to `OPENAI_API_KEY` | Bearer token (optional for local servers) |

```bash
# Hosted API
export RAG_LAB_API_KEY=...
rag-lab ask "What uptime is guaranteed for managed databases?" \
  --docs examples/docs --generator openai

# Local model through Ollama
export RAG_LAB_BASE_URL=http://localhost:11434/v1
export RAG_LAB_MODEL=llama3.1
rag-lab eval --docs examples/docs --evalset examples/evalset.jsonl --generator openai
```

The model is instructed to cite context blocks by id. Every citation it
produces is kept, including ones that point at chunks it was never shown, so
hallucinated sources show up as a lower `citation_correctness` score instead of
being silently dropped. Running the same eval set with both generators gives
you a direct, like-for-like comparison.

From Python:

```python
from rag_eval_lab import RAGPipeline, OpenAICompatibleGenerator, load_evalset, run_evaluation

pipeline = RAGPipeline.from_path("examples/docs", chunk_size=120, overlap=20, top_k=3)
print(pipeline.ask("When do API tokens expire?").text)

report = run_evaluation(pipeline, load_evalset("examples/evalset.jsonl"))
print(report.format_table())
```

## REST API

```bash
rag-lab serve --docs examples/docs --port 8000
```

```console
$ curl -s -X POST http://127.0.0.1:8000/ask \
    -H "Content-Type: application/json" \
    -d '{"question": "What is the first response time for severity 1 tickets on Premium support?", "top_k": 2}'
{
  "question": "What is the first response time for severity 1 tickets on Premium support?",
  "answer": "For Premium support, critical (severity 1) tickets receive a first response within 15 minutes, at any time of day. [support.md#chunk0]",
  "citations": ["support.md#chunk0"],
  "retrieved": [
    {"chunk_id": "support.md#chunk0", "doc_id": "support.md", "rank": 1, "score": 16.9727},
    {"chunk_id": "support.md#chunk1", "doc_id": "support.md", "rank": 2, "score": 9.4703}
  ]
}

$ curl -s http://127.0.0.1:8000/health
{"status": "ok", "chunks": 12}
```

Invalid input returns `400` with an `{"error": ...}` body; generator failures
(for example an unreachable LLM endpoint) return `502`. The server is built on
`http.server` and intended for demos and local integration, not production
traffic.

## Project structure

```
rag-eval-lab/
├── src/rag_eval_lab/
│   ├── __init__.py       # public API
│   ├── __main__.py       # python -m rag_eval_lab
│   ├── api.py            # stdlib REST API (POST /ask, GET /health)
│   ├── cli.py            # rag-lab command line
│   ├── evaluation.py     # metrics, harness and reports
│   ├── generation.py     # extractive + OpenAI-compatible generators
│   ├── ingest.py         # document loading and chunking
│   ├── pipeline.py       # retrieve-then-generate pipeline
│   ├── retrieval.py      # BM25 index
│   └── text.py           # tokenising and sentence splitting
├── tests/                # pytest suite (unit, CLI and HTTP tests)
├── examples/
│   ├── docs/             # Northwind Cloud sample corpus
│   └── evalset.jsonl     # labelled questions
├── .github/workflows/ci.yml
├── pyproject.toml
├── CHANGELOG.md
├── CONTRIBUTING.md
└── LICENSE
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

CI runs the test suite on Python 3.10 to 3.12, lints with ruff, and runs
`rag-lab eval` against the example set with quality gates. The Markdown report
is published to the workflow summary.

## Roadmap

- [ ] Dense and hybrid retrieval (BM25 + embeddings with reciprocal rank fusion)
- [ ] Optional LLM-as-judge metrics for faithfulness and answer relevance
- [ ] Compare two eval runs and highlight regressions per question
- [ ] Sentence-aware chunking and PDF/HTML loaders
- [ ] Persisted index so large corpora are not re-indexed on every command
- [x] Unanswerable questions in the eval set, scored on correct refusals

## License

Released under the [MIT License](LICENSE).

---

Built by Shalu Kumari - [LinkedIn](https://www.linkedin.com/in/shalu-kumari-a20616188)
