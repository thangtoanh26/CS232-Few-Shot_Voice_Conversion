# Đánh giá chất lượng đầu ra (Evaluation)

## 1. Thiết kế bộ kiểm thử (`protocol.py`)

- **Không rò người nói:** Chỉ dùng speaker trong tập **`test` (held-out)** của `data/splits/splits.json`:
  - VCTK: 8 speaker (4M / 4F)
  - ESD-EN: 2 speaker (1M / 1F)
  - EARS: 6 speaker (3M / 3F)
- **Đa dạng biểu cảm:** Mỗi category lấy `N = 20` utterance nguồn:
  - ESD: `neutral, happy, angry, sad, surprise`
  - EARS: `whisper, shout, laugh, breath, conversational`
- **Đủ 4 cặp giới tính:** `M2M`, `M2F`, `F2M`, `F2F` (nguồn ≠ đích).
- **Ref của đích chỉ dùng câu `neutral` / `regular`** để đảm bảo mọi biểu cảm xuất hiện ở đầu ra đều đến từ **nguồn A**, không bị "ăn may" từ ref đích.
- **Độ dài tham chiếu B:** ghép các câu neutral thành 4 mức `3s / 10s / 30s / 60s` để vẽ đường cong chất lượng few-shot.

## 2. Bộ chỉ số khách quan

| Khía cạnh | Chỉ số | Mô hình / Công thức | Ghi chú |
|---|---|---|---|
| **Nội dung** | `WER`, `CER` ↓ | `openai/whisper-large-v3-turbo` + `EnglishTextNormalizer` + `jiwer` | Bỏ qua với `laugh`, `breath`. Giai đoạn tiếng Việt dùng `vinai/PhoWhisper-large` |
| **Giống giọng B** | `SECS (out↔tgt)` ↑ | Cosine `microsoft/wavlm-base-plus-sv` | **Khác mô hình ECAPA dùng khi train** để tránh thiên lệch |
| **Rò giọng A** | `SECS (out↔src)` ↓ | Cosine `microsoft/wavlm-base-plus-sv` | Thấp hơn nghĩa là tách âm sắc tốt hơn |
| **Giữ ngữ điệu F0** | `log-F0 Pearson` ↑ | Pearson giữa z-norm log-F0 của A và đầu ra trên frame voiced chung | Mục tiêu gần 1 |
| **Sai số V/UV** | `VDE` ↓ | Tỉ lệ frame lệch cờ voiced/unvoiced | — |
| **Độ lệch cao độ** | `F0 RMSE (cents)` ↓ | $1200 \cdot \text{RMSE}(\log_2 F0_{\text{out}} - \log_2 F0_{\text{src}})$ sau khi khử mean | Loại trừ dịch quãng giọng cố định |
| **Giữ nhấn nhá** | `Energy Pearson` ↑ | Pearson của `log-RMS` giữa nguồn và đầu ra | Quan trọng với hét/thì thầm |
| **Cảm xúc** | `emotion2vec match` ↑, `emb cosine` ↑, `ESD acc` ↑ | `emotion2vec/emotion2vec_plus_base` | So sánh trực tiếp trên 5 cảm xúc ESD |
| **Phi ngôn ngữ** | `AST target prob ratio` | `MIT/ast-finetuned-audioset-10-10-0.4593` | Đo xác suất tag đích (`Laughter`, `Whispering`, `Shout/Yell/Screaming`, `Breathing/Sigh`) |
| **Độ tự nhiên** | `UTMOS` ↑ | `tarepan/SpeechMOS:v1.2.0` (`utmos22_strong`) | Không cần tham chiếu |
| **Phổ (song song)** | `MCD-DTW` ↓ *(tùy chọn)* | MFCC + DTW trên cặp song song ESD | Dùng khi có bản ghi cùng câu của B |

Mọi kết quả tổng hợp trong `aggregate.py` được báo cáo dạng **`mean ± 95% CI`** ($1.96 \cdot s / \sqrt{n}$) theo từng `method × category × gender_combo × ref_len`.

## 3. Đánh giá chủ quan (Listening Test)

Sử dụng `app/listening_test.py` (Gradio):
- Ẩn tên phương pháp, phát mẫu ngẫu nhiên cân bằng giữa các category và method.
- Thu thập từ **15–20 người nghe**:
  - **MOS (1–5):** độ tự nhiên, ít artifact/méo.
  - **SMOS (1–5):** mức độ giống giọng tham chiếu B.
  - **Nhận diện biểu cảm:** chọn cảm xúc/phi ngôn ngữ nghe được (tính confusion matrix).
- Dữ liệu lưu trực tiếp vào CSV để tính thống kê và khoảng tin cậy.

## 4. Hình ảnh trực quan bắt buộc trong báo cáo

Dùng `fsvc/eval/plots.py`:
- Mel-spectrogram nguồn và đầu ra cạnh nhau.
- Đường cong F0 chồng lên nhau: **F0 nguồn**, **F0 kỳ vọng sau chuẩn hóa**, và **F0 trích ngược từ đầu ra** (bằng chứng thuyết phục nhất cho việc giữ biểu cảm).
- Biểu đồ đường cong metric (`SECS`, `UTMOS`, `WER`, `F0 Pearson`) theo độ dài tham chiếu `3/10/30/60s`.
