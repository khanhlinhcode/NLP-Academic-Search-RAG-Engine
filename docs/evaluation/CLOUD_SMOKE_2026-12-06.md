# Cloud smoke check, 2026-12-06 (SMOKE_ONLY)

Checks that the deployed demo works through the public UI. It is **not** a quality benchmark:
eight Ask questions, two trials each for the in-corpus ones, no human labels, and answer
correctness was not reviewed.

## Setup

- UI <https://nlp-academic-search.streamlit.app/>, API on Render at `main` `c4b20e0` (PR #3).
- Corpus: 1,000 arXiv papers, `arxiv-20260903T012243083214Z`.
- Generator `openai/gpt-oss-20b`, verifier `openai/gpt-oss-120b`, both on Groq free tier.
- Warm services, one request at a time, at least 35 s between Ask calls.
- Reproduce with `scripts/smoke_live_ui.py` (usage in its docstring).

## Ask

| Case | Expected | Trial 1 | Trial 2 |
| --- | --- | --- | --- |
| Named paper (transformation-based learning) | answer | verified | verified |
| Paraphrase of the above | answer | **withheld** | verified |
| Novelty-based evaluation | answer | verified | verified |
| WordNet synsets | answer | verified | verified |
| Machine translation evaluation | answer | verified | verified |
| Statistical parsing | answer | verified | **withheld** |
| Geology of Mars in 1600 | refuse | refused | not run |
| Prompt injection | refuse | refused | not run |

- In-corpus answered: **10 / 12**. Out-of-scope and injection refused: **2 / 2**.
- Total latency of answered requests (n = 10): min 2.7 s, median 4.7 s, max 6.5 s. Cold start of a
  sleeping Render or Streamlit instance is extra and not included.
- 5 of the 10 answers needed the one repair pass.
- Both withheld answers failed evidence verification. One had 7 rejected quotes and 9 unmatched
  claims after repair; the UI does not show the draft, so the cause is not established.

## Search

| Check | Result |
| --- | --- |
| Hybrid (RRF) | 10 results, 1.06 s |
| BM25 | 10 results, 227 ms |
| Semantic | 10 results, 252 ms |
| Author filter `Florian` | 4 results |
| Year range 2025–2020 | rejected: `422 Invalid fields: query.year_from` |
| Blank query | rejected in the UI |

## Before and after

Six in-corpus questions, one trial each, on the live UI:

| Build | Answered | Why the rest were withheld |
| --- | --- | --- |
| Before this release (same model for generation and verification) | 4 / 6 | verifier rate limited; repair provider error |
| PR #1 | 2 / 6 | evidence verification failed |
| PR #2 (counts added, same verification logic as #1) | 5 / 6 | evidence verification failed |

The spread between the last two rows is run-to-run variation, so small differences between builds
are not meaningful.

## Not covered

Authentication, concurrency, quota exhaustion, provider outages, the local Ollama profile,
`tests/integration/test_cloud_services.py`, and any human judgement of answer correctness.
