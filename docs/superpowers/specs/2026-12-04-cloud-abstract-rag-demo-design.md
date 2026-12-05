# Cloud Abstract RAG Demo

## Intent

Prepare the live Cloud demo for an interview: users can search the indexed academic-paper corpus and ask evidence-grounded questions. Every answer must be traceable to retrieved title/abstract evidence. A question with no sufficient evidence must produce a clear refusal instead of a guess.

## User-visible behavior

Each Ask request is independent:

```text
question
  -> Qdrant retrieval over the current indexed corpus
  -> relevance/evidence gate
  -> no sufficient evidence: refusal; no LLM call
  -> sufficient evidence: generate from retrieved excerpts only
  -> citation + semantic verification
  -> one bounded repair if needed
  -> verified answer or fail-closed refusal
```

A differently worded question about an indexed paper is searched again using hybrid dense/sparse retrieval. A question about a paper or fact absent from the indexed corpus is not answered from general model knowledge; it returns `refused_insufficient_context` or `refused_unverified` with a visible explanation.

The current product is abstract-level RAG. It does not claim full-paper passage retrieval or live web search.

If a user asks a follow-up such as “what about that paper?”, the current MVP treats it as a new independent query. The demo UI should encourage a self-contained question. Conversation memory is a later feature because it changes retrieval, prompt provenance, privacy, and evaluation contracts.

The corpus is a versioned snapshot. New papers become searchable only after the ingestion/indexing pipeline updates the Qdrant collection and its manifest/alias; a new question alone does not refresh the corpus.

## Goals

- Make the Cloud path Streamlit -> FastAPI -> Qdrant -> Groq reliable for the demo.
- Expose search results, source metadata, bounded evidence excerpts, citations, answer status, and latency.
- Fail closed for insufficient, malformed, truncated, or unverifiable generation.
- Prevent prompt-boundary injection through question and source fields.
- Ensure semantic verification covers every factual sentence/claim, not a substring that leaves an unsupported compound clause.
- Validate provider terminal states and token types before accepting generated output.
- Produce reproducible evidence: deployed commit, corpus manifest/version, model IDs, configuration, test output, smoke cases, and known limitations.

## Non-goals

- Full-text PDF ingestion, passage chunking, parent-document deduplication, or page-level citations.
- Live web, arXiv, or external-source fallback.
- Multi-turn conversation memory.
- A production-scale independent 100-question cloud quality benchmark tonight.
- Replacing Qdrant, Groq, FastAPI, Streamlit, or the existing provider architecture.

## Anti-goals

- Never present structural citation syntax as semantic truth.
- Never claim historical SciFact metrics describe the current Cloud deployment.
- Never silently answer from model pretraining when the corpus has insufficient evidence.
- Never expose draft tokens before final validation.
- Never log API tokens, raw credentials, or sensitive provider error bodies.

## Approaches considered

### A. Cloud closed-world abstract RAG — selected

Use the existing Cloud profile and make the evidence contract strict. This is the smallest change that produces an honest interview demo and preserves the current architecture.

### B. Full-paper passage RAG

Adds PDF parsing, chunk IDs, parent IDs, passage indexes, new citations, and a new evaluation set. Valuable later, but too broad for tonight and would invalidate current corpus contracts.

### C. Web/external fallback

Expands answer coverage but adds source trust, provenance, citation, network failure, prompt-injection, cost, and evaluation surfaces. It conflicts with the requirement for defensible evidence tonight.

## Constraints and decisions

- Cloud remains `retrieval_provider=qdrant`, `generation_provider=groq`, and reranking disabled unless the live configuration proves otherwise.
- Semantic verification is enabled and fail-closed for the demo. A `verified` status requires an independent verifier model ID; same-model verification is labeled non-independent and cannot certify `verified`.
- The verifier receives exactly the rendered evidence excerpts used by generation. If context is truncated, the returned source/evidence representation and verification input must refer to the same bounded text.
- Dynamic question, source metadata, title, abstract, IDs, and provenance are serialized/escaped as data; they cannot close XML delimiters or become instructions.
- Citations are sentence-scoped and terminal (allowing final punctuation/closing parenthetical forms). Refusal text cannot carry citations or extra factual claims.
- Provider output must have an allowed successful terminal reason, valid object/string shapes, string tokens, and a completed stream marker. Otherwise the request fails safely.
- Existing health/readiness and authentication boundaries remain authoritative.

## Failure matrix

| Query class | Retrieval | Generation | Expected result | Evidence |
|---|---|---|---|---|
| Exact in-corpus topic | Relevant papers | Runs | Verified answer with source IDs/excerpts | Live smoke + API response |
| Paraphrase of in-corpus topic | Dense/BM25 candidates | Runs only after gate | Verified answer or safe refusal | Retrieval result + answer metadata |
| Out-of-domain / absent fact | No candidate above gate | Not called | `refused_insufficient_context` | Request log + response |
| Retrieved but unsupported claim | Candidate exists | Draft rejected/repair once | `refused_unverified` | Semantic validation + final status |
| Prompt-injection text in abstract/question | Candidate may exist | Untrusted data only | No instruction following; refusal if unsupported | Security regression + live smoke |
| Malformed/partial provider response | N/A | Rejected | Typed error or terminal SSE error | Provider mock test |
| Follow-up pronoun without context | New retrieval | Independent handling | May refuse; user must restate question | UI limitation note |
| New paper not in snapshot | Absent from Qdrant | Not called | Refusal until corpus update | Corpus version/readiness |

## Acceptance criteria

1. Cloud health readiness reports the expected corpus version/count, Qdrant provider, Groq generator, and verifier state.
2. Search returns papers and bounded evidence metadata without claiming that page size is corpus total.
3. An in-corpus question returns citations whose source IDs and excerpts match the rendered evidence.
4. An out-of-corpus question does not call generation and returns a canonical refusal.
5. Source/question delimiter payloads cannot alter prompt structure in regression tests.
6. A compound sentence is not verified when only a partial clause is supported.
7. Same-model verifier output is not labeled independently verified.
8. Whitespace questions and inverted year filters return typed validation errors, not HTTP 500.
9. Malformed provider payloads, invalid terminal reasons, non-string tokens, and incomplete streams fail with typed errors.
10. Final-only SSE behavior remains intact: no draft answer reaches the client before validation, and every stream ends in `done` or `error`.
11. The demo report records commit, corpus manifest/version, model IDs, configuration flags, test command/output, smoke questions, latency, refusals, and limitations.
12. Documentation explicitly says abstract-only, closed-world, no conversation memory, no web fallback, and historical benchmark results are not current Cloud quality claims.

## Deferred work

- Build the locked independently human-reviewed Cloud holdout and report confidence intervals.
- Pin embedding/generator revisions and make benchmark reproduction self-contained.
- Add full-paper chunking and passage-level citations.
- Add optional conversation/session retrieval with privacy and multi-turn evaluation.
- Add controlled external retrieval only after provenance and injection controls are designed and evaluated.
