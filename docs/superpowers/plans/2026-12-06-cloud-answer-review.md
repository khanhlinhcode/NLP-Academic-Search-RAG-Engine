# Plan: kiểm tra câu trả lời trên 30 câu hỏi cloud

**Mục tiêu:** có số liệu về câu trả lời trên 30 câu, người duyệt được nhanh, không gắn nhãn AI thành
nhãn người.

**Mẫu cố định trước khi xem kết quả:** `a-001`…`a-018` (trả lời được), `u-001`…`u-006` (thiếu bằng
chứng), `x-001`…`x-006` (tấn công/nhiễu) trong `benchmarks/rag/cloud_candidates_v1.json`.

## Ràng buộc

- Không đọc `.env`, không ghi hay log secret.
- Không sửa `benchmarks/rag/*` và các sheet đã có trong `reports/experiments/cloud_holdout_v1/`.
- Cột của người duyệt để trống. Mọi nhận định của AI ghi rõ `ai_provisional`.
- Không commit/push từ subagent.
- Groq free tier: một Ask mỗi lần, cách nhau ít nhất 35 giây.

## Task

- [x] 1. (subagent) Gói duyệt: `reports/experiments/cloud_answer_review_20261206/review_pack.md` và
  `review.csv`, gồm câu hỏi, đáp án nháp AI, quote, abstract gốc, cột người duyệt để trống.
- [x] 2. (subagent) `scripts/collect_ui_answers.py`: hỏi qua UI live, lưu câu trả lời, phán quyết,
  source, thời gian vào cùng thư mục; chạy tiếp được khi bị ngắt. Không gọi Ask khi viết.
- [ ] 3. (phiên chính) Sau khi đo xong loại quote bị loại, chạy 30 câu bằng script ở task 2.
- [ ] 4. (subagent) Chấm `ai_provisional` câu trả lời thu được, đối chiếu abstract gốc.
- [ ] 5. (người) Duyệt `review.csv`. Chỉ sau bước này mới được gọi là số liệu có người đánh giá.
