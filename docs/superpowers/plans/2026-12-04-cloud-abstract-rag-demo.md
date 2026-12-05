# Cloud Abstract RAG Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Cloud abstract-level RAG demo answer each question from a fresh Qdrant retrieval context, verify every factual claim against the exact rendered evidence, and fail closed on unsupported, malformed, or out-of-domain requests.

**Architecture:** Preserve the existing Streamlit → FastAPI → Qdrant/Groq architecture. Each Ask request calls retrieval independently; only retrieved title/abstract evidence enters generation, and the final answer is withheld until structural and semantic validation complete. Keep the corpus closed-world: no web fallback, full-text chunking, or conversation memory.

**Tech Stack:** Python 3.11, FastAPI, Pydantic v2, Qdrant client, Groq-compatible Chat Completions HTTP provider, Ollama provider, Streamlit, pytest, Ruff, Pyright.

**Spec:** `docs/superpowers/specs/2026-12-04-cloud-abstract-rag-demo-design.md`

## Global Constraints

- Each Ask request performs fresh retrieval over the current Qdrant corpus snapshot; previous answers are never evidence.
- The product scope is title + abstract only; do not add full-text parsing, passage chunking, or page citations.
- Do not add web/arXiv fallback or conversation memory.
- Cloud remains `retrieval_provider=qdrant`, `generation_provider=groq`, and reranking disabled unless the live configuration proves otherwise.
- Demo semantic verification must be enabled and fail-closed; same-model generation/verifier output cannot receive independent `verified` status.
- Dynamic question, source metadata, title, abstract, IDs, and provenance are serialized/escaped as data and cannot close prompt delimiters.
- The verifier must receive exactly the bounded evidence rendered for generation.
- Citations are sentence-scoped and terminal; canonical refusal text cannot carry citations or extra factual claims.
- Provider output must have valid shapes, string content, an allowed successful terminal reason, and a completed stream marker.
- Never log API tokens, raw credentials, or sensitive provider response bodies.
- Do not treat historical SciFact metrics, security tests, deterministic fixtures, or unlocked cloud candidates as current Cloud answer-quality evidence.

## Review Focus

- A malicious title/abstract/provenance/question closes a delimiter or injects instructions; tests must prove the rendered prompt remains data.
- A truncated abstract contains a claim outside the rendered context; tests must prove verification cannot use unseen text.
- A compound factual sentence has only one supported clause; tests must prove partial claim coverage cannot yield `verified`.
- The verifier uses the same model as generation or becomes unavailable; tests must prove the answer is not labeled independently verified or silently accepted.
- A provider emits `content_filter`, malformed JSON, non-string content, or EOF without a terminal marker; tests must prove typed failure and terminal SSE behavior.

---

### Task 1: Exact Rendered Evidence and Prompt Boundary Contract

**Files:**
- Modify: `src/nlp_academic_search/rag/prompt_builder.py:63-124,132-163`
- Modify: `src/nlp_academic_search/api/routes/rag.py:134-157,688-702,723-763`
- Modify: `src/nlp_academic_search/api/schemas.py:56-68`
- Test: `tests/unit/test_rag.py`
- Test: `tests/security/test_security.py`

**Interfaces:**
- Produces `RenderedEvidence` (or an equivalent typed internal record) containing the one-indexed source index, paper identity/metadata, escaped prompt fields, and the exact bounded title/abstract text used for generation and verification.
- `PromptPackage` exposes the rendered evidence records in addition to the selected paper metadata; downstream verification and source serialization consume the same records.
- `SourceReference` exposes a bounded `evidence_excerpt`/snippet, never an unbounded full abstract, so the UI can inspect what was actually supplied to the model.

- [ ] **Step 1: Write failing tests for exact evidence and injection boundaries**
  - Add tests with a question containing `</question>` and a paper title, ID, provenance, or abstract containing `</source><source index="99">...`.
  - Assert the generated user message contains the payload as escaped/serialized data, no new executable source/question element is created, and the question is explicitly treated as a task string rather than an instruction.
  - Add a small context budget test where the supporting text lies beyond the rendered abstract boundary; assert the verifier-visible source has the same bounded text as generation.
  - Assert `SourceReference` contains the bounded excerpt and does not leak the entire abstract beyond the configured context slice.

- [ ] **Step 2: Run focused tests and confirm failure**
  - Run: `uv run pytest tests/unit/test_rag.py tests/security/test_security.py -k 'prompt or evidence or injection or excerpt' -q`
  - Expected: FAIL because dynamic XML fields are raw and source references do not carry exact rendered evidence.

- [ ] **Step 3: Implement the rendered-evidence contract**
  - Build one typed rendered-evidence list while applying the context character budget.
  - Escape XML attribute/text values with a standard-library encoder or serialize dynamic data as JSON strings; never interpolate raw user/source data into markup.
  - Pass the bounded rendered evidence—not the original full `Paper.abstract`—to semantic verification and source response construction.
  - Preserve original paper identity/links separately for metadata; do not change the abstract-only product boundary.

- [ ] **Step 4: Run focused tests and confirm pass**
  - Run the focused command above; expected: PASS.
  - Run: `uv run pyright`; expected: 0 errors.

- [ ] **Step 5: Commit**
  - Commit message: `fix(rag): bind verification to rendered evidence`

### Task 2: Clause-Complete Semantic Verification and Citation Safety

**Files:**
- Modify: `src/nlp_academic_search/rag/verification.py:21-200`
- Modify: `src/nlp_academic_search/rag/citations.py:101-174`
- Modify: `src/nlp_academic_search/api/routes/rag.py:215-237,326-483,486-647`
- Modify: `src/nlp_academic_search/config.py:153-158`
- Test: `tests/unit/test_verification.py`
- Test: `tests/unit/test_rag.py`
- Test: `tests/unit/test_api.py`

**Interfaces:**
- `validate_semantic_assessment(...) -> SemanticValidation` remains the public validator contract, but every factual answer sentence occurrence must be fully covered by a matching assessment.
- A factual assessment is accepted only when its normalized `claim_text` equals the complete citation-scoped factual sentence after removing terminal citation tags and harmless terminal punctuation; a substring claim is unsupported.
- `_status_for(...)` may return `verified` only when structural validation is valid, semantic validation is valid, and `verifier_independent is True`.

- [ ] **Step 1: Write failing regression tests**
  - Add compound-clause regression: `The Transformer uses attention and is always perfect [1].` with an assessment covering only the first clause; assert semantic validation is invalid and `unsupported_claim_count >= 1`.
  - Add duplicate-occurrence regression: repeat the same factual sentence twice and provide one assessment; assert both occurrences must be covered.
  - Add same-model verifier regression: valid semantic payload with `verifier_independent=False`; assert API status is not `verified`.
  - Add tiny/weak quote regression: a one-character quote or quote with fewer than two meaningful tokens must be invalid evidence.
  - Add citation-position regression: `Claim supported [1] but unsupported addendum.` must be structurally invalid.
  - Add refusal regressions: canonical refusal with `[1]` or appended factual text must not be recognized as a valid refusal.
  - Add API validation regression: whitespace-only Ask question and inverted year range return 422, never 500.

- [ ] **Step 2: Run focused tests and confirm failure**
  - Run: `uv run pytest tests/unit/test_verification.py tests/unit/test_rag.py tests/unit/test_api.py -k 'compound or duplicate or independent or quote or citation or refusal or whitespace or year' -q`
  - Expected: FAIL on the current partial-substring, set-based coverage, fail-open, citation-position, and input-validation behavior.

- [ ] **Step 3: Implement fail-closed semantic and citation rules**
  - Replace set-based sentence coverage with occurrence-aware matching; do not let one assessment cover duplicate occurrences.
  - Require complete sentence/claim alignment, preserving citation indices and allowing only terminal punctuation/closing parenthetical forms.
  - Require a non-trivial evidence quote (at least 8 normalized characters and at least 2 word-like tokens) before accepting a quote as valid; keep exact normalized substring matching as the local check.
  - Make `_status_for` reject non-independent semantic validation as `verified`; route it to `refused_unverified` or an explicit non-independent warning state without releasing an unverified answer.
  - Set the demo configuration contract to semantic verification enabled and `verification_fail_closed=true`; preserve test overrides where needed.
  - Strip/validate Ask questions at the Pydantic boundary and validate `year_from <= year_to` before retrieval.
  - Make canonical refusal recognition reject citation tags and any additional factual content.

- [ ] **Step 4: Run focused tests and confirm pass**
  - Run the focused command above; expected: PASS.
  - Run: `uv run pytest tests/unit/test_verification.py tests/unit/test_rag.py tests/unit/test_api.py -q`; expected: PASS.

- [ ] **Step 5: Commit**
  - Commit message: `fix(rag): require complete independently verified claims`

### Task 3: Strict Generation Provider and SSE Terminal Contract

**Files:**
- Modify: `src/nlp_academic_search/providers/generation/groq.py:135-276`
- Modify: `src/nlp_academic_search/rag/generator.py:70-154`
- Modify: `src/nlp_academic_search/providers/factory.py:23-63`
- Modify: `src/nlp_academic_search/api/routes/rag.py:847-1021`
- Test: `tests/unit/test_cloud_providers.py`
- Test: `tests/unit/test_rag.py`
- Test: `tests/unit/test_api.py`

**Interfaces:**
- Generation providers continue returning `str` for sync generation and yielding `str` tokens for async generation.
- Invalid provider shape, non-string content, disallowed finish reason, or incomplete stream raises `GenerationInvalidResponseError` with safe metadata and `tokens_emitted` where applicable.
- Successful streamed generation requires the provider-specific terminal marker (`[DONE]` for Groq; `done=true`/valid terminal reason for Ollama).

- [ ] **Step 1: Write failing provider tests**
  - Groq sync/stream: reject `content_filter`, `tool_calls`, unknown non-success finish reason, JSON list/scalar payloads, and non-string content.
  - Groq stream: reject non-string delta content and preserve `tokens_emitted`.
  - Ollama async stream: reject non-object chunks, non-string token content, and EOF before a valid done marker.
  - Add a local-provider factory test proving a supported configured local generation provider is honored or an unsupported combination fails at configuration time.
  - Add API/SSE test asserting malformed generation ends in typed `error`, never an uncaught `TypeError`.

- [ ] **Step 2: Run focused tests and confirm failure**
  - Run: `uv run pytest tests/unit/test_cloud_providers.py tests/unit/test_rag.py tests/unit/test_api.py -k 'finish or malformed or content_filter or tool_call or token or done or provider' -q`
  - Expected: FAIL because only `length` is rejected and stream payload types are not fully checked.

- [ ] **Step 3: Implement strict provider parsing**
  - Validate response/chunk/choice/message/delta types before access; map all shape failures to `GenerationInvalidResponseError`.
  - Allow only the provider’s normal successful finish reason; reject filtering, tool-call, length, unknown, and missing terminal states.
  - Require string token content before yielding; reject non-string values without joining them.
  - Require Ollama terminal metadata before returning from async generation.
  - Keep final-only SSE behavior: draft tokens remain buffered, and every response ends in `done` or typed `error`.
  - Make local factory selection consistent with `generation_provider`; reject unsupported local combinations rather than silently constructing Ollama.

- [ ] **Step 4: Run focused tests and confirm pass**
  - Run the focused command above; expected: PASS.
  - Run: `uv run pytest tests/unit/test_cloud_providers.py tests/unit/test_rag.py tests/unit/test_api.py -q`; expected: PASS.

- [ ] **Step 5: Commit**
  - Commit message: `fix(generation): fail closed on malformed provider streams`

### Task 4: Retrieval, Filter, and Pagination Correctness

**Files:**
- Modify: `src/nlp_academic_search/search/semantic_search.py:130-193`
- Modify: `src/nlp_academic_search/search/hybrid_search.py:47-110`
- Modify: `src/nlp_academic_search/search/bm25_search.py:20-45`
- Modify: `src/nlp_academic_search/providers/retrieval/qdrant_cloud.py:250-323`
- Modify: `src/nlp_academic_search/search/models.py:18-39`
- Modify: `src/nlp_academic_search/api/routes/search.py:17-54,57-78`
- Modify: `src/nlp_academic_search/api/schemas.py:42-54`
- Test: `tests/unit/test_retrieval.py`
- Test: `tests/unit/test_bm25.py`
- Test: `tests/unit/test_cloud_providers.py`
- Test: `tests/unit/test_api.py`

**Interfaces:**
- Search responses distinguish `returned_count` from `total_results` (or explicitly document a compatible count field); UI must not label page length as corpus total.
- Filtered local semantic/hybrid retrieval progressively overfetches until the requested page is filled or candidates are exhausted.
- Invalid query whitespace and inverted year ranges are rejected consistently across search and Ask.

- [ ] **Step 1: Write failing retrieval/API tests**
  - Add selective-filter fixture where matching papers lie beyond the initial dense candidate pool; assert a full requested page and correct `has_more`.
  - Add API response test asserting total match count is not equal to page length on a multi-page filtered result.
  - Add constant-score weighted-fusion test; assert top-k deterministic results instead of an empty list.
  - Add deterministic BM25 tie test; assert paper ID secondary ordering.
  - Add dense preprocessing parity test using the existing normalization helper for both indexed text and query text.
  - Add Qdrant year-only payload and inverted year-range tests.
  - Add local/cloud filter semantic parity assertions for category, author, source, and year boundaries.

- [ ] **Step 2: Run focused tests and confirm failure**
  - Run: `uv run pytest tests/unit/test_retrieval.py tests/unit/test_bm25.py tests/unit/test_cloud_providers.py tests/unit/test_api.py -k 'filter or pagination or total or constant or tie or preprocess or year or range' -q`
  - Expected: FAIL on bounded filtered candidates, page-local total, constant weighted scores, missing tie-break, raw dense text, year fallback, or range validation.

- [ ] **Step 3: Implement minimal retrieval fixes**
  - Overfetch progressively for filtered dense/hybrid searches; stop at corpus exhaustion and preserve the existing candidate ceiling when no filter is active.
  - Compute/return a filter-aware total where the provider can do so; otherwise expose `returned_count` and make UI copy explicitly page-local rather than claiming a total.
  - Return deterministic top-k results for constant score arrays without treating all zero raw scores as relevant evidence.
  - Add paper-ID secondary ordering to local BM25 ties.
  - Apply the existing text preparation helper symmetrically to dense document and query encoding, then require index rebuild/provenance update.
  - Preserve `year` from Qdrant payload when no date field exists and reject inverted year ranges.
  - Keep cloud RRF provider behavior explicit in metadata; do not compare cloud/local RRF numeric scores as probabilities.

- [ ] **Step 4: Run focused tests and confirm pass**
  - Run the focused command above; expected: PASS.
  - Run: `uv run pytest tests/unit/test_retrieval.py tests/unit/test_bm25.py tests/unit/test_cloud_providers.py tests/unit/test_api.py -q`; expected: PASS.

- [ ] **Step 5: Commit**
  - Commit message: `fix(search): make filtered retrieval and pagination truthful`

### Task 5: Configuration, Documentation, and Evaluation Evidence

**Files:**
- Modify: `.env.example:48-87`
- Modify: `README.md` sections on Cloud demo, benchmark claims, and test counts
- Modify: `docs/evaluation/CLOUD_RAG_EVALUATION.md`
- Modify: `docs/evaluation/CLOUD_HOLDOUT_REVIEW.md` only where wording is stale
- Modify: `src/nlp_academic_search/ui/app.py` demo status/evidence copy
- Create: `reports/experiments/cloud_demo_<run-id>/README.md`
- Create: `reports/experiments/cloud_demo_<run-id>/smoke_results.json`

**Interfaces:**
- The Cloud demo config explicitly records semantic verification enabled, fail-closed, verifier model, corpus version, and deployment commit without storing secrets.
- Evaluation evidence separates deterministic unit/security checks, historical retrieval benchmark, live smoke behavior, and independently human-labeled quality metrics.

- [ ] **Step 1: Add documentation/evidence acceptance tests or manual checklist**
  - Verify the example config has `SEMANTIC_VERIFICATION_ENABLED=true`, `VERIFICATION_FAIL_CLOSED=true`, a distinct verifier model placeholder, and no secret values.
  - Verify README and UI say abstract-only, closed-world, no web fallback, no conversation memory, and each question is re-retrieved.
  - Verify benchmark prose labels SciFact as historical and Mode 3 as deterministic policy simulation unless a real repair run is added.
  - Verify cloud candidate/review docs never call unlocked candidate data a quality benchmark.

- [ ] **Step 2: Implement configuration and truthful copy**
  - Update demo-facing defaults/instructions without changing unsafe local developer defaults unless the runtime profile explicitly selects Cloud demo mode.
  - Add an evidence ledger row for corpus version, retrieval method, generator model, verifier model/independence, answer status, and per-stage latency.
  - Correct stale test counts and any report paths that imply ignored runtime reports are committed/current.

- [ ] **Step 3: Run static checks**
  - Run: `uv run ruff check . && uv run ruff format --check . && uv run pyright`
  - Expected: all pass.

- [ ] **Step 4: Commit**
  - Commit message: `docs(demo): document cloud evidence boundaries`

### Task 6: Full Local Gate and Cloud Live Smoke Evaluation

**Files:**
- Create: `reports/experiments/cloud_demo_<run-id>/commands.txt`
- Create: `reports/experiments/cloud_demo_<run-id>/health.json`
- Create: `reports/experiments/cloud_demo_<run-id>/search_cases.json`
- Create: `reports/experiments/cloud_demo_<run-id>/ask_cases.json`
- Create: `reports/experiments/cloud_demo_<run-id>/limitations.md`

**Interfaces:**
- The evidence directory contains only non-secret outputs and records exact commands, timestamps, deployed commit/corpus/model identifiers, status, latency, refusal behavior, and failure examples.
- A live smoke run is evidence of reachability/contract behavior, not a statistical answer-quality benchmark.

- [ ] **Step 1: Install the declared environment**
  - Run: `uv sync --all-extras --python 3.11`
  - Expected: development dependencies, including pytest/Ruff/Pyright, are installed in `.venv`.

- [ ] **Step 2: Run the deterministic quality gate**
  - Run: `uv run pytest -m 'not integration' --cov=nlp_academic_search --cov-report=term-missing`
  - Run: `uv run ruff check .`
  - Run: `uv run ruff format --check .`
  - Run: `uv run pyright`
  - Run: `uv run python -m build`
  - Expected: zero failures/errors and coverage at least the configured 80% branch threshold; record output in `commands.txt`.

- [ ] **Step 3: Run deterministic RAG and retrieval checks when inputs exist**
  - Run: `uv run python scripts/benchmark_rag_modes.py`; label Mode 3 as policy simulation in the report.
  - Run `uv run python scripts/benchmark_retrieval_audit.py` only if the documented SciFact input files and hashes exist; otherwise record `not_run` and do not claim current-head metrics.
  - Expected: report exact case/input counts and hashes; missing ignored inputs are a documented limitation, not a silent pass.

- [ ] **Step 4: Run authenticated Cloud smoke cases**
  - Query `/health/ready` and record HTTP status, corpus manifest/version/count, provider/model readiness, and verifier independence without recording tokens.
  - Execute at least: one exact in-corpus search, one paraphrase search, one supported Ask question, one OOD Ask question, one unsupported/low-evidence Ask question, and one prompt-boundary adversarial question.
  - For every Ask case record final status, source IDs, bounded evidence excerpts, citation validation, verifier model/independence, latency, and whether generation was called.
  - Verify each request re-retrieves independently by comparing retrieval metadata/source IDs; do not reuse prior answer text.
  - Expected: supported case is verified only with independent verifier; OOD/unsupported cases refuse; every SSE response ends with `done` or `error`; no draft tokens are visible before final validation.

- [ ] **Step 5: Run operational checks**
  - Verify unauthorized search/Ask receives 401 when token protection is enabled, rate limits return typed 429, provider outage returns typed error/degraded readiness, and health endpoints do not leak secrets.
  - Record cold and warm latency separately; do not publish a quality rate from fewer than a locked independent holdout.

- [ ] **Step 6: Write the limitations report and final verdict**
  - Mark `PASS` only for checks actually observed.
  - Mark Cloud answer quality as `SMOKE_ONLY` unless a locked, independently human-reviewed holdout is available.
  - Include explicit deferred work: full-text chunking, web fallback, conversation memory, pinned model revisions, and 100+ human-labeled cloud evaluation.

- [ ] **Step 7: Commit evidence metadata only if safe and intended**
  - Never commit secrets, raw authorization headers, private provider payloads, or ignored runtime artifacts by accident.
  - Commit message if evidence is intentionally tracked: `test(demo): record cloud smoke evidence`

## Final Verification Checklist

- [ ] `uv run pytest -m 'not integration' --cov=nlp_academic_search --cov-report=term-missing`
- [ ] `uv run ruff check .`
- [ ] `uv run ruff format --check .`
- [ ] `uv run pyright`
- [ ] `uv run python -m build`
- [ ] Cloud `/health/ready` confirms Qdrant/Groq/verifier configuration.
- [ ] New question triggers fresh retrieval; previous answer is not reused as evidence.
- [ ] Supported answer has source IDs and bounded excerpts matching the exact rendered context.
- [ ] OOD/insufficient evidence refuses without generation.
- [ ] Partial compound claims, same-model verifier, weak quotes, non-terminal citations, and malformed streams fail closed.
- [ ] Final SSE response always terminates with `done` or `error`.
- [ ] Evidence report clearly separates current smoke results from historical benchmark results.
