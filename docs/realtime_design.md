# Thiết kế streaming / real-time (Tham khảo — chưa cài đặt)

Mục tiêu real-time là **stretch goal** (không bắt buộc trong đồ án). Tài liệu này phác thảo kiến trúc để triển khai nếu còn thời gian sau P5.

## Mục tiêu độ trễ

- Chunk audio xử lý: `~160–240 ms` (khoảng 14–20 frame Mel ở 86.13 Hz).
- Lookahead: `~80–120 ms` (cần thiết cho conv & F0 causal ổn định).
- Tổng độ trễ đầu-cuối mục tiêu: **`< 350 ms`** trên GPU T4/RTX.

## Các nút thắt cần thay thế từ pipeline offline

| Khối offline | Vấn đề khi streaming | Thay thế real-time |
|---|---|---|
| `HuBERT-soft` (full utterance) | Non-causal attention nhìn tương lai | Causal HuBERT / Streaming SSL với ring buffer & cross-fade |
| `CREPE full` | Chậm, cửa sổ đối xứng | `CREPE tiny` hoặc `FCPE` (causal / sliding window 10–20 ms) |
| `stats F0 / energy nguồn` | Cần cả câu hoặc ref | Dùng `source_ref_paths` tính sẵn 1 lần, hoặc running EMA trên frame voiced |
| `ECAPA-TDNN` của đích B | Chỉ cần tính 1 lần | **Pre-compute & cache** embedding của B trước phiên live |
| `Conformer full-sequence` | Self-attention toàn câu | Sliding-window attention (left context 1–2s, right context ≤ 120 ms) + cache conv state |
| `OT-CFM (16 bước)` | Chi phí tính toán ×16 mỗi chunk | Chế độ **`regression`** (1 forward pass) hoặc CFM distilled 2–4 bước |
| `BigVGAN` (`use_cuda_kernel=False`) | Python loop chậm | Bật CUDA kernel tùy biến của BigVGAN hoặc chuyển sang HiFi-GAN / Vocos nhẹ |

## Cơ chế ghép chunk (Cross-fade)

- Giữ vùng chồng lấp (overlap) `20–40 ms` giữa hai chunk liên tiếp ở đầu ra waveform.
- Áp dụng cửa sổ Hann fade-in / fade-out (SOLA hoặc linear cross-fade) để tránh tiếng "tách/click".
- Luôn kiểm tra artifact ở biên chunk với `laugh` và `whisper` vì năng lượng biến thiên nhanh.
