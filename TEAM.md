# LAB 21 · Nhóm

Tên nhóm: Cá nhân (Võ Hồng Lương) · Lớp: L3B · Repo: K5-L3B-Track3-Day21-VoHongLuong-2A202603839-LoRASFT

| STT | Họ và tên | MSSV | Vai trò | Đã nộp link LMS |
|---|---|---|---|---|
| 1 | Võ Hồng Lương (trưởng nhóm) | 2A202603839 | Cá nhân — thực hiện toàn bộ CP1–CP4 & Bonus | chưa |

# Cá nhân

## VoHongLuong-2A202603839

- Checkpoint đã làm: CP1, CP2, CP3, CP4 + Bonus (`--no-template-kwargs`, `--target q_proj,v_proj`)
- Đã làm gì: Thực hiện toàn bộ bài lab cá nhân trên đường LogiX gồm mask audit (`A-0002`, quyết định 3/4), huấn luyện LoRA SFT trên `Qwen/Qwen3-0.6B` (1,040 dòng, T4 GPU, 10.5 phút), so sánh công bằng base (`zero`/`few`) vs adapted (`zero`) kèm kiểm tra regression Contract B (`sql`) trên 60 dev task × `k = 3`, export GGUF (`f16`, `Q8_0`, `Q4_K_M`) đánh giá round-trip, cùng 2 thực nghiệm Bonus: export `--no-template-kwargs` và so sánh `--target q_proj,v_proj` (`r = 70, α = 140`) với `all-linear` ở số tham số tương đương.
- Đóng góp: 100%
