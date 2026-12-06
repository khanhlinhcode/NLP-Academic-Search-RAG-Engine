# Cloud Ask, AI-provisional run, 2026-12-06 (partial: 57 of 100)

Synchronous `POST /api/v1/ask` over the 100-question cloud candidate set, collected with
`scripts/collect_cloud_ask_observations.py --allow-ai-provisional`. The labels are
`ai_assisted_provisional`: written by agents, **not reviewed by a human**, not a locked holdout.
Treat the numbers as an engineering check on the deployed pipeline, not a quality benchmark.

## Setup

- API on Render, `main` `a90c338` (PR #9). The commit is asserted in the manifest; the readiness
  endpoint does not attest it. The GitHub deployment for this SHA succeeded at 11:00 +07.
- Corpus 1,000 arXiv papers, `arxiv-20260903T012243083214Z`. Generator `openai/gpt-oss-20b`,
  verifier `openai/gpt-oss-120b`, Groq free tier.
- One request at a time, 6 s delay, then 15 s after the first stop.

## What was collected

The sheet runs in id order, so every observation so far is an **answerable** question
(`cloud-candidate-a-001` to `a-057`). No unanswerable or adversarial question was sent: refusal
behaviour on this set is **not measured**. The collector stopped twice on HTTP 429 (at
`a-021` and `a-057`), even with a 15 s delay, so the cause is not the 10-per-minute Ask limit
alone. It may be Groq quota or a busy queue; the sheet records only `http_429`. Those two rows
stay in the sheet as errors.

| Outcome | Count | Share of 57 |
| --- | ---: | ---: |
| Answered, evidence verified | 45 | 78.9 % |
| Withheld (`refused_unverified`) | 10 | 17.5 % |
| Request error (HTTP 429) | 2 | 3.5 % |

- Of the 55 requests that returned a result, 45 (81.8 %) were answered.
- "Verified" means the pipeline's checks passed. No human has checked that the answer is correct
  or that each claim matches its paper, so this is not accuracy.
- Latency of the 55 results, request to final answer: min 2.1 s, P50 3.1 s, P95 5.3 s,
  max 16.2 s. Warm services; cold start is not included.

## Not covered

The remaining 43 questions (3 answerable, 40 unanswerable or adversarial), refusal correctness,
false refusal against human labels, and claim-level correctness. Resume the run with the same
command and output directory after the Groq quota recovers.
