# LAB 21 · Báo cáo (1 trang)

Nhóm: Võ Hồng Lương (cá nhân, MSSV 2A202603839, lớp L3B) · Máy: Google Colab Tesla T4 (15 GB VRAM, fp16 train / fp32 HF eval / CUDA 12 llama-server) · Adapter: live do cá nhân tự train
Đường: LogiX (mặc định: train Contract A `tool`, regression Contract B `sql`) · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3B-Track3-Day21-VoHongLuong-2A202603839-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/1V2F2qB3SPWkMDui_-jGXPkO85WNWptKL (gồm `adapters/n21-lora/`, `adapters/n21-qv-r70/` và `gguf/n21-{f16,Q8_0,Q4_K_M}.gguf`) · Công cụ AI đã dùng: Antigravity (Gemini) — hỗ trợ thiết lập notebook Colab, debug cấu hình CUDA 12 cho `llama-server` và đối chiếu số liệu từ `results/`

## 1 · Mask audit
Trên dòng mẫu `A-0002` (quyết định 3/4, mode `decision`), chỉ 37 / 1,194 token (3.1%) của quyết định cuối (`<tool_call>…</tool_call><|im_end|>`) mang loss; toàn bộ system prompt, 6 tool schema, câu người dùng, các lượt trước, `<tool_response>` và `<think>\n\n</think>\n\n` đều bị mask (`-100`). Tool result bị loại (`tool results supervised = False`) vì đó là phản hồi của thế giới (SQLite), nếu tính loss sẽ dạy model tự bịa observation; đồng thời tách mỗi quyết định thành một dòng giữ `eval prompt is a prefix = True` (tránh lệch prefix ở 3/4 lượt giữa khi render cả trajectory).

## 2 · Train
Config: LoRA `r = 16`, `α = 32`, `dropout = 0.05`, `target_modules = all-linear` (10,092,544 / 606,142,464 tham số = 1.67%), `lr = 2e-4` (cosine, warmup 10 bước), `epochs = 1.0`, `batch_size = 1` × `grad_accum = 8` (`effective_batch = 8`), `max_length = 1536`, `seed = 21` · rows: 1,040 (`supervised_share = 3.08%`, từ pool 1,058 → 782 PASS → 727 dedupe) · split theo `task_id`: mỗi contract gồm 360 task `train` và 60 task `dev` (tổng 840 task), kiểm tra bằng `assert_no_leak()` đã chạy qua (0 task `dev` lọt vào tập train) · thời gian: 10.5 phút (`631.1s`, 130 bước).
Training loss giảm mạnh từ `0.6454` (step 5) xuống `0.0035` (step 130), cho thấy adapter học khớp phân phối token trên tập train; tuy nhiên không dùng loss để chọn model hay kết luận vì loss nhỏ không bảo đảm model gọi đúng chuỗi tool và đạt đúng state cuối của database trên dev.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3, 60 task / contract, temperature = 0.7, toàn bộ `live`)

| | prompt | pass^1 | pass^k | format | prompt tok/call | tokens / solved |
|---|---|---|---|---|---|---|
| base (zero-shot, tham chiếu) | zero | 0.11 | 0.07 | 1.00 | 947 | 16,631 |
| base (prompt tốt nhất) | few (4 ví dụ) | 0.30 | 0.27 | 1.00 | 1,920 | 13,283 |
| adapted | zero | 0.98 | 0.95 | 1.00 | 1,053 | 3,428 |
| regression: Contract B (`sql`) | base → adapted (`few`) | 0.28 → 0.41 | 0.17 → 0.37 (`+0.20`) | 0.68 → 1.00 | 471 → 471 | 1,816 → 1,245 |

Kết luận: Trên Contract A (`tool`), `adapted (zero)` thắng áp đảo baseline mạnh nhất của base (`few`): `pass^3` tăng từ `0.27` (`0.2667`) lên `0.95` (`0.9500`, 57/60 task đúng cả 3/3 lượt; chỉ còn 4/180 lượt lỗi), đồng thời giảm chi phí từ `13,283` xuống `3,428` tokens/solved (gần 4×) do bỏ được 4 ví dụ few-shot khỏi mỗi lượt gọi và giảm mạnh lượt fail. Đổi lại về regression trên Contract B (`sql`, không được train), adapter không những không làm hỏng mà còn tăng `pass^3` từ `0.17` lên `0.37` (`delta = +0.20`) chủ yếu nhờ kéo tỷ lệ đúng định dạng khối ```` ```sql ```` từ `0.68` (58 lỗi format ở base) lên `1.00` (0 lỗi format ở adapted).

## 4 · Export (30 dev task đầu của Contract A, k = 3, `llama.cpp b12977`)
| file | MB | pass^1 | pass^k | format |
|---|---|---|---|---|
| trước export (HF · cùng 30 task) | — | 0.99 | 0.97 | 1.00 |
| `n21-f16.gguf` | 1,198.2 | 0.99 | 0.97 | 1.00 |
| `n21-Q8_0.gguf` | 639.4 | 0.98 | 0.97 | 1.00 |
| `n21-Q4_K_M.gguf` | 396.7 | 0.96 | 0.90 | 1.00 |

Chat template đã nằm trong file GGUF (`template_in_gguf = true`, 4,168 ký tự; `same_task_ids = true`, `template_kwargs_sent = true`). Xuất `f16` và nén `Q8_0` không làm mất điểm `pass^3` (`0.97`, `Q8_0` giảm ~47% dung lượng), còn nén sâu `Q4_K_M` giảm còn 396.7 MB (~1/3 `f16`) nhưng làm `pass^3` giảm nhẹ 0.07 xuống `0.90` (thêm lỗi sai loại xe `truck` thay vì `van` và bỏ qua `get_shipment`).

### Bonus 1 · Export với `--no-template-kwargs` (`results/bonus_no_kwargs/export.json`)
| file (`template_kwargs_sent = false`, cùng 30 task) | MB | pass^1 | pass^k | format |
|---|---|---|---|---|
| `n21-f16.gguf` (`--no-template-kwargs`) | 1,198.2 | 0.36 | 0.30 | 0.84 |
| `n21-Q8_0.gguf` (`--no-template-kwargs`) | 639.4 | 0.32 | 0.20 | 0.86 |
| `n21-Q4_K_M.gguf` (`--no-template-kwargs`) | 396.7 | 0.24 | 0.20 | 0.87 |

Khi không gửi `enable_thinking=false` tới `llama-server`, `pass^3` rơi mạnh từ `0.97 → 0.30` (`f16`), `0.97 → 0.20` (`Q8_0`) và `0.90 → 0.20` (`Q4_K_M`) dù server không báo lỗi. Nguyên nhân là template Qwen3 trong GGUF không chèn sẵn khối `<think>\n\n</think>\n\n` rỗng (lệch prefix so với lúc train) nên model chuyển sang suy nghĩ và tiêu hết giới hạn sinh `max_new_tokens = 160` (mặc định trong `labkit/generate.py`) ngay bên trong khối `<think>`. Hệ quả là lượt sinh kết thúc mà không kịp phát ra `<tool_call>` hay câu trả lời (cả 52/52 lượt lỗi `"không có câu trả lời cuối"` ở `f16` đều chạm `completion_tokens >= 160`, và ở `Q4_K_M` là 65/90 lượt), đồng thời kéo `format` tụt xuống `0.84–0.87`.

### Bonus 2 · So sánh `--target q_proj,v_proj` với `all-linear` ở số tham số tương đương (`results/bonus_qv/`)
| Cấu hình (`seed = 21`, `lr = 2e-4`, `α/r = 2`, 1 epoch, 130 bước, toàn bộ `live`) | Tham số train (%) | Thời gian | Loss (step 5 → 130) | Tool `pass^1` / `pass^3` (`zero`) | Tool tok/solved | SQL `pass^1` / `pass^3` (`few`, format) |
|---|---|---|---|---|---|---|
| `all-linear` (`r = 16`, `α = 32`, chuẩn CP2–CP3) | 10,092,544 (1.67%) | 10.5 phút (`631.1s`) | `0.6454 → 0.0035` | `0.98` / `0.95` | 3,428 | `0.41` / `0.37` (`+0.20`, fmt `1.00`) |
| `q_proj,v_proj` (`r = 70`, `α = 140`, `results/bonus_qv/`) | 10,035,200 (1.66%) | 7.8 phút (`466.7s`) | `0.6355 → 0.0046` | `1.00` / `1.00` | 3,396 | `0.37` / `0.32` (`+0.15`, fmt `0.97`) |

Chọn `r = 70, α = 140` cho `q_proj,v_proj` giúp số tham số huấn luyện gần như bằng `all-linear` (`10.04M` vs `10.09M`, lệch 0.57%) và giữ nguyên tỷ lệ `α/r = 2`, mọi siêu tham số và 60 dev task/contract đều giống hệt. Trên miền hẹp 6 tool của Contract A, `q_proj,v_proj` đạt `pass^3 = 1.00` (60/60 task, 0/180 lượt lỗi; nhỉnh hơn 3 task so với `all-linear` `0.95`) và train nhanh hơn ~26% (`7.8` vs `10.5` phút) do ít lớp gắn adapter hơn — cho thấy trên bài toán cấu trúc hẹp/lặp lại, chỉ adapter ở attention vẫn đủ mạnh (cần lưu ý chênh lệch 3/60 task vẫn nằm trong phương sai của 1 seed duy nhất). Ngược lại, xét sang contract không được train (SQL), `all-linear` giữ độ ổn định format và điểm regression nhỉnh hơn (`pass^3 = 0.37`, `format = 1.00` so với `0.32`, `format = 0.97`).

## 5 · Điều chúng tôi chưa chắc
Phép đo chỉ dùng `k = 3`, `temperature = 0.7`, một seed huấn luyện (`seed = 21`) và một cấu hình cố định trên dữ liệu synthetic LogiX-VN (60 task dev ở Bước 3, 30 task dev ở Bước 4), nên chưa loại trừ phương sai theo seed hoặc độ tổng quát ngoài miền thật. Baseline của base mới thử `zero` và `few` (4 ví dụ), chưa chạy `--many` (12 ví dụ) nên chưa đo được liệu many-shot có thu hẹp khoảng cách với adapter không. Ngoài ra, trên T4 huấn luyện chạy `fp16` còn đánh giá HF chạy `fp32`, và `llama-server` dùng thư viện CUDA 12 qua `LD_LIBRARY_PATH` — chạy trên phần cứng hoặc phiên bản `llama.cpp` khác có thể cho sai số lấy mẫu nhẹ.
