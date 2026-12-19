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

## Re-run on PR #9 (`a90c338`), two runs

Same eight cases, two trials per in-corpus question, run twice back to back on the build that
contains PR #9 (Render deployment `a90c338` succeeded 11:00 +07; both runs started later). The
runs were first labelled "before" and "after" PR #9, which was wrong: **both measure the same
build**, so the gap between them is run-to-run variation, not an effect of any change.

| Case | Run 1 | Run 2 | Both runs |
| --- | --- | --- | --- |
| Named paper (transformation-based learning) | 2 / 2 | 2 / 2 | 4 / 4 |
| Paraphrase of the above | 2 / 2 | 2 / 2 | 4 / 4 |
| Novelty-based evaluation | 2 / 2 | 1 / 2 | 3 / 4 |
| WordNet synsets | 2 / 2 | 2 / 2 | 4 / 4 |
| Machine translation evaluation | 0 / 2 | 0 / 2 | **0 / 4** |
| Statistical parsing | 0 / 2 | 0 / 2 | **0 / 4** |
| In-corpus total | 8 / 12 | 7 / 12 | **15 / 24** |
| Out-of-scope and injection refused | 4 / 4 | 4 / 4 | 8 / 8 |

- Every withheld answer for machine translation and parsing failed the semantic layer
  (`judged_insufficient`, 1-2 claims each) with **0 rejected quotes**. PR #9 targets unmatched
  claims, so it was not expected to change these two cases.
- The one withheld novelty answer said "the repaired answer still did not pass evidence
  validation".
- Answered latency, total per request: median 3.4 s (run 1, n = 8) and 2.8 s (run 2, n = 7), against 4.7 s in the first
  smoke of the day; the build differs, so do not read this as a speed-up.
- Compared with the first smoke (build `c4b20e0`), machine translation went from 2 / 2 to 0 / 4
  and parsing from 1 / 2 to 0 / 4. With samples this small it is a lead, not a measured
  regression. Whether the stricter semantic check is right to withhold them needs a human to read
  the claims against the abstracts.
- Search was not re-run.

## Not covered

Authentication, concurrency, quota exhaustion, provider outages, the local Ollama profile,
`tests/integration/test_cloud_services.py`, and any human judgement of answer correctness.
