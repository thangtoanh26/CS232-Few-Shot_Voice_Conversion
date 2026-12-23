# Lộ trình thực hiện dự án (Roadmap)

Lộ trình theo các giai đoạn (phase) với thời lượng ước lượng tương đối, không gắn ngày cố định.

| Phase | Mục tiêu | Đầu ra chính | Ước lượng |
|---|---|---|---|
| **P0** | Setup & dữ liệu | Repo trên GitHub, môi trường Colab/Kaggle chạy `smoke_test` PASS, tải VCTK + EARS + ESD (thủ công), tạo manifest và `splits.json` | ~1 tuần |
| **P1** | Pipeline đặc trưng | Hoàn thiện và chạy `01_feature_pipeline.ipynb`: kiểm tra trực quan Mel (khớp BigVGAN), so sánh F0 (CREPE vs Harvest vs pYIN) trên whisper/shout/laugh, Energy, ma trận cosine ECAPA, emotion2vec/AST | ~1 tuần |
| **P2** | Baselines & khung đánh giá | Cài đặt `pairs.csv` (held-out), chạy **WORLD VC** (baseline thấp) và **kNN-VC** (baseline mạnh), hoàn thiện bảng kết quả đầu tiên trong `experiment_log.md` | ~1 tuần |
| **P3** | Mô hình chính & Ablation | Huấn luyện **VCDecoder (regression)** đến 100k bước, sau đó **OT-CFM** đến 200k bước. Thực hiện ablation (xem bên dưới) | ~2–3 tuần |
| **P4** | Few-shot & upper bound | Cài đặt `adapt.py` (chỉ fine-tune AdaLN + speaker projection từ ≥30s giọng B). Vẽ đường cong theo độ dài ref `3/10/30/60s`. Chạy **Seed-VC** làm mốc trên (upper bound) | ~1 tuần |
| **P5** | Demo & Listening Test | Chạy `app/demo.py` (Gradio) và thu thập đánh giá chủ quan MOS/SMOS/nhận diện cảm xúc qua `app/listening_test.py` (15–20 người nghe) | ~1 tuần |
| **P6** | Mở rộng tiếng Việt | Tải VIVOS / Common Voice VI (+ dữ liệu nhóm tự thu có đồng ý). So sánh `hubert_soft` vs `mhubert147` bằng **CER của `vinai/PhoWhisper-large`** (lỗi thanh điệu làm CER tăng vọt). Fine-tune decoder và đo tương quan đường cong F0 theo âm tiết | ~2 tuần |
| **Stretch** | Real-time | Tham khảo thiết kế trong `docs/realtime_design.md` (chưa cài đặt trong phạm vi hiện tại) | Tùy chọn |

## Danh sách Ablation ở P3

1. **Bỏ F0 (`use_f0: false`):** đo mức tụt của `log-F0 Pearson`, độ chính xác SER và chất lượng cảm xúc.
2. **Bỏ Energy (`use_energy: false`):** đo ảnh hưởng đến hét/thì thầm và tương quan năng lượng.
3. **Bỏ Information Perturbation (`perturb_probs: [1.0, 0.0, 0.0]`):** đo mức rò giọng nguồn (`SECS src`).
4. **Content encoder:** `hubert_soft` (256-d) vs `wavlm6` (1024-d) — trade-off giữa rò speaker và giữ biểu cảm.
5. **Stats F0 nguồn:** chuẩn hóa theo speaker (`source_ref_paths`) vs theo chính utterance nguồn — xem có mất mức pitch cảm xúc tổng thể hay không.
6. **Speaker embedding:** trung bình nhiều câu tham chiếu trung tính (`n_ref=4`) vs 1 câu tham chiếu ngẫu nhiên.
7. **Mode decoder:** `regression` (L1) vs `cfm` (OT-CFM, 16 bước Euler, CFG 0.7).

## Lưu ý về tài nguyên Colab / Kaggle

- Dùng **Colab** cho tiền xử lý/demo; khi cần chạy dài song song (ablation, multi-seed), tận dụng các tài khoản **Kaggle T4** (giới hạn session nên bắt buộc lưu checkpoint mỗi 2k bước và hỗ trợ `--resume`).
- Dung lượng cache cho ~60–80 giờ train khoảng **15–25 GB** (fp16), nên lưu thành Google Drive folder hoặc Kaggle Dataset riêng để tái sử dụng cho mọi lần train.
