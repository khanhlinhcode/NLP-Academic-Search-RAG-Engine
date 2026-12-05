# Interview-Ready Cloud RAG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (làm inline, không spawn agent nếu user không yêu cầu). Áp dụng `ponytail` full. Tick checkbox khi xong và cập nhật mục "Tiến độ".

**Goal:** Hoàn thiện demo Cloud abstract-level RAG (fail-closed, trung thực), deploy, và có tài liệu để trình bày khi phỏng vấn.

**Architecture:** Giữ nguyên Streamlit → FastAPI (Render) → Qdrant Cloud + Groq. Chỉ vá các lỗ hổng đã audit, không thêm tầng mới.

**Tech Stack:** Python 3.11, FastAPI, Pydantic v2, Qdrant, Groq, Streamlit, pytest, Ruff, Pyright.

**Spec:** `docs/superpowers/specs/2026-12-04-cloud-abstract-rag-demo-design.md`. Plan này **thay thế** `2026-12-04-cloud-abstract-rag-demo.md`.

## Resume (đọc phần này trước)

- Nhánh làm việc: `fix/cloud-demo-hardening`. Chạy `git status`, `git log --oneline -10`, rồi làm checkbox `[ ]` đầu tiên.
- Live: UI https://nlp-academic-search.streamlit.app/ · API https://nlp-academic-search-api.onrender.com (`/health/ready`, cold start ~26s).
- Baseline 05/12 (trên `main` `ed4239e` + thay đổi chưa commit): 345 passed, 16 deselected, coverage 83.20%, pyright 0 lỗi, CI main xanh.
- Gate (`GATE`):
  ```bash
  .venv/bin/pytest -m "not integration" -q --cov=nlp_academic_search
  git ls-files '*.py' -z | xargs -0 .venv/bin/ruff check
  git ls-files '*.py' -z | xargs -0 .venv/bin/ruff format --check
  .venv/bin/pyright
  ```
  Không chạy `ruff check .`: `.claude/worktrees` (untracked) làm sai kết quả.

### Tiến độ
- [x] Audit code theo plan 04/12
- [x] Task 0 · [x] Task 1 · [x] Task 2 · [x] Task 3 · [x] Task 4 · [x] Task 5 · [ ] Task 6 (cần user duyệt)
- Xong Task 0–5 trên nhánh (376 passed, coverage 83.86%, pyright 0 lỗi), tự review (không dùng reviewer agent). Còn Task 6.

## Global Constraints

- Phạm vi title + abstract; không web/arXiv fallback, không conversation memory, không full-text.
- Verification bật và fail-closed cho demo; verifier cùng model **không bao giờ** cho `verified`.
- Dữ liệu động (question, title, abstract, id, provenance) được escape, không đóng được delimiter.
- Verifier nhận đúng đoạn evidence đã render cho generator.
- Không đọc `.env`, không ghi/log secret. `BACKEND_API_TOKEN` chỉ truyền qua environment.
- Không trình bày nhãn AI-provisional, smoke case hay số SciFact cũ như chất lượng Cloud đã được người đánh giá.
- Không push `main` / deploy / xoá branch, worktree khi chưa được user đồng ý.
- Không sửa test chỉ để cho xanh; đổi test chỉ khi spec đổi hành vi.

## Review Focus

1. Câu ghép chỉ được hỗ trợ một nửa → không được `verified` (Task 2).
2. Abstract chứa `</source>` hoặc question chứa `</question>` → vẫn là dữ liệu (Task 1).
3. Verifier cùng model với generator (đang xảy ra trên live) → vẫn trả lời, nhãn không-độc-lập (Task 2).
4. Groq trả `content_filter` / content không phải string / thiếu `finish_reason` → typed error, không 500 (Task 3).
5. Question toàn khoảng trắng, `year_from > year_to` → 422 (Task 4).

---

### Task 0: Chốt phần việc dang dở

**Files:** `scripts/collect_cloud_ask_observations.py`, `evaluation/cloud_observations.py`, `rag/generator.py`, `tests/unit/test_cloud_observations.py`, `tests/unit/test_rag.py` (đã sửa, chưa commit).

- [ ] `git switch -c fix/cloud-demo-hardening`
- [ ] `.venv/bin/ruff format tests/unit/test_cloud_observations.py`, chạy GATE, xanh.
- [ ] Commit 1: `fix(generation): reject ollama streams without done marker` (generator + test_rag).
- [ ] Commit 2: `feat(eval): allow labelled AI-provisional cloud observation runs` (3 file còn lại).
- [ ] Commit 3: `docs: add cloud demo spec and plan` (`docs/superpowers/`). Không add `.claude/`, `.omc/`, `cloud_agent_review_consolidated_v1.json`.

### Task 1: Prompt boundary + evidence đúng đoạn đã render

**Files:** `rag/prompt_builder.py` (`build_rag_messages`, `build_source_list`), `api/schemas.py` (`SourceReference`), `ui/app.py` (hiển thị excerpt), test `tests/unit/test_rag.py`.

**Quyết định:** không tạo type `RenderedEvidence`. Khi cắt abstract, đưa `paper.model_copy(update={"abstract": shown})` vào `selected`; verifier và sources tự dùng cùng bản đó. Escape bằng `html.escape` (stdlib): `quote=True` cho attribute `id`/`provenance`, `quote=False` cho title, abstract, question.

- [ ] Test fail trước:
  - `test_prompt_escapes_delimiter_payloads`: title/abstract chứa `</source><source index="99">`, question chứa `</question>`; assert `content.count("</source>") == 1`, `content.count("</question>") == 1`, `'index="99"' not in content.replace("&quot;", "")` hoặc chỉ ở dạng đã escape `&lt;source`.
  - `test_truncated_paper_matches_rendered_text`: abstract dài, `max_context_chars` nhỏ, marker `UNSEEN` ở cuối; assert `package.truncated`, `"UNSEEN" not in package.papers[0].abstract`, và `build_source_list(package.papers)[0]["evidence_excerpt"] == package.papers[0].abstract`.
- [ ] Implement; thêm `evidence_excerpt: str` vào `SourceReference`; UI hiện excerpt trong expander của source.
- [ ] Tăng `PROMPT_VERSION` → `academic-grounding-v6`. GATE xanh. Commit `fix(rag): escape prompt data and verify only rendered evidence`.

### Task 2: Verification đủ mệnh đề, độc lập mới được `verified`

**Files:** `rag/verification.py`, `rag/citations.py`, `providers/verification/groq.py` (system prompt), `api/routes/rag.py:_status_for`, `ui/app.py:~555-575`, test `tests/unit/test_verification.py`, `tests/unit/test_rag.py`.

**Quyết định:**
- `_containing_sentence`: so khớp **bằng nhau** sau khi bỏ citation tag, list marker, gộp whitespace, NFKC, `rstrip(" .!?")` (không còn substring).
- Prompt verifier: thay "atomic claims / exact substring" bằng: mỗi claim là **một câu trọn vẹn** copy nguyên văn từ answer, một entry cho mỗi câu.
- `_quote_exists`: thêm điều kiện quote đã normalize ≥ 8 ký tự và ≥ 2 token.
- `_status_for`: semantic valid nhưng `not validation.verifier_independent` → `structurally_valid` (vẫn trả lời, không gắn "verified"). Grep chỗ set `semantic_verification_succeeded` để không giả định status phải là `verified`.
- UI: nhánh `semantic.valid and not semantic.verifier_independent` → "Same-model check passed (not independently verified)".
- Citation phải nằm cuối câu (cho phép `)]"'` và `.!?` sau tag): một helper trong `citations.py`, dùng cho cả `uncited_factual_sentences` và `validate_citations`.

- [ ] Test fail trước:
  - compound: answer `"The Transformer uses attention and is always perfect [1]."`, claim chỉ `"The Transformer uses attention"` → `valid is False`, `unsupported_claim_count >= 1`.
  - quote `"a"` → nằm trong `invalid_evidence_spans`.
  - `_status_for` với `verifier_independent=False` + semantic valid → `"structurally_valid"`.
  - `validate_citations("Claim supported [1] but unsupported addendum.", 1).valid is False`.
  - `is_refusal("Not enough evidence in the retrieved sources [1].") is False` (khoá hành vi hiện tại).
- [ ] Implement, GATE xanh. Commit `fix(rag): require whole-sentence and independent verification`.

### Task 3: Provider terminal contract

**Files:** `providers/generation/groq.py` (`generate`, `generate_stream_async`), `rag/generator.py` (Ollama), `providers/factory.py`, test `tests/unit/test_cloud_providers.py`, `tests/unit/test_rag.py`.

- [ ] Test fail trước (parametrize): sync `finish_reason` ∈ {`content_filter`, `tool_calls`, `None`}; `content` = list/int; `choices[0]` = string → đều `GenerationInvalidResponseError`. Stream: `[DONE]` mà chưa từng thấy `finish_reason="stop"`; `delta.content` = int → cùng lỗi. Ollama: `message.content` không phải str → lỗi. Local profile với `generation_provider="groq"` → `ValueError`.
- [ ] Implement: chỉ chấp nhận `"stop"`; kiểm `isinstance(content, str)`; thêm `AttributeError` vào các tuple `except`; nhánh local trong `build_provider_bundle` raise khi provider không phải `ollama`.
- [ ] Sửa mock test hiện có chỉ khi chúng thiếu `finish_reason` (spec đổi hành vi). GATE xanh. Commit `fix(generation): fail closed on bad terminal states`.

### Task 4: Input validation và search trung thực

**Files:** `api/schemas.py` (`AskRequest`), `api/routes/search.py` (`common_parameters`), `search/semantic_search.py:search`, `ui/app.py:~368`, test `tests/unit/test_api.py`, `tests/unit/test_retrieval.py`.

- [ ] Test fail trước: Ask `"        "` → 422; `?year_from=2025&year_to=2020` → 422; local semantic với filter mà paper khớp nằm ngoài `candidate_pool` → vẫn trả về.
- [ ] Implement: `Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=1000)]`; raise `RequestValidationError` khi year đảo ngược (handler có sẵn ở `api/main.py:140`); `candidate_k = len(self.papers)` khi có filter (`# simplified: quét toàn corpus, ổn với vài nghìn paper`).
- [ ] UI đổi "N papers" thành "N shown" (`total_results` là số trên trang). GATE xanh. Commit `fix(search): validate inputs and label page counts`.

**Cố ý bỏ qua** (làm khi cần): `returned_count` mới (đổi API không cần thiết); tie-break BM25 theo ID (đã deterministic); constant-score weighted fusion và dense preprocessing parity (chỉ profile local, cần rebuild index); đếm riêng các câu trùng y hệt (cùng evidence).

### Task 5: Config, docs, tài liệu phỏng vấn

**Files:** `render.yaml`, `.env.example`, `README.md`, `docs/evaluation/CLOUD_RAG_EVALUATION.md`, tạo `docs/INTERVIEW.md`.

- [ ] `render.yaml`: `SEMANTIC_VERIFICATION_ENABLED=true`, `VERIFICATION_PROVIDER=groq`, `VERIFICATION_FAIL_CLOSED=true`, `VERIFICATION_MODEL_NAME` với `sync: false`. `.env.example`: ghi chú cùng bộ giá trị cho demo (giữ default local).
- [ ] README: sửa số test theo output GATE; ghi abstract-only, closed-world, không web fallback, không memory; SciFact là benchmark lịch sử; Mode 3 là deterministic policy simulation.
- [ ] `docs/INTERVIEW.md` (~1–2 trang): sơ đồ mermaid, kịch bản demo 3 phút (1 câu in-corpus, 1 paraphrase, 1 out-of-domain, 1 injection), 5 quyết định thiết kế kèm trade-off, giới hạn đã biết, lưu ý đánh thức Render trước 1 phút.
- [ ] GATE + `.venv/bin/python -m build` (hoặc `uv build`) + `docker compose config --quiet`. Commit `docs: cloud demo config and interview notes`.

### Task 6: Deploy và smoke (cần user đồng ý từng bước hướng ra ngoài)

- [ ] User: trong Render dashboard đặt `VERIFICATION_MODEL_NAME` khác `GROQ_MODEL` (đề xuất `openai/gpt-oss-120b`; **kiểm tra docs Groq** xem model còn hỗ trợ strict `json_schema` và rate limit free tier). Không đặt thì câu trả lời hiện `structurally_valid`, không bao giờ `verified`.
- [ ] Xin phép → push nhánh, mở PR, chờ CI xanh.
- [ ] Xin phép → merge vào `main` (Render và Streamlit tự deploy theo `main`; xác nhận lại trên dashboard).
- [ ] Smoke trên UI live (không cần token): in-corpus, paraphrase, out-of-domain, adversarial; thêm search. Ghi status, source ID, latency vào `reports/experiments/cloud_demo_20261205/README.md` (không secret). Đánh dấu `SMOKE_ONLY`.
- [ ] Kiểm tra `/health/ready` báo verifier model mới; một câu in-corpus ra `verified`. Nếu tỷ lệ refuse tăng mạnh do quy tắc nguyên câu, ghi lại ví dụ và xem prompt verifier trước khi nới rule.
- [ ] Rollback nếu hỏng: Render → redeploy commit trước; hoặc `git revert` (xin phép trước).

## Sau plan này (không thuộc phạm vi)

Holdout 100 câu có người đánh giá thật; pin revision model; dọn ~90 branch `worktree-*` (hỏi user trước); full-text chunking; conversation memory.
