# Pipeline trích xuất đặc trưng âm thanh

Tất cả đặc trưng dùng trong mô hình đều được căn chỉnh về trục thời gian gốc **`T_mel`** của Mel-spectrogram (`sr=22050`, `hop=256`, tức `~86.13 Hz` hay `~11.61 ms/frame`).

```text
wav (gốc 16/22.05/48 kHz)
  ├─► resample 22.05 kHz, mono, RMS -23 dBFS, trim silence
  │     ├─► Reflect pad (n_fft-hop)//2 → STFT → |X| → Mel(80, fmax=null) → log → Mel [80, T_mel]
  │     ├─► RMS cùng padding → log-RMS → Energy [T_mel]
  │     └─► (World baseline) Harvest / CheapTrick / D4C
  └─► resample 16 kHz, mono
        ├─► F0 backend (CREPE / FCPE / Harvest / pYIN) → interp log-F0 → f0 [T_mel], uv [T_mel]
        ├─► Content encoder (HuBERT-soft / WavLM-6 / mHuBERT-147) @ 50 Hz → interp → [T_mel, D]
        ├─► Speaker encoder (ECAPA-TDNN, chunk 3s, mean + L2-norm) → [192]
        └─► (Chỉ dùng eval/demo) emotion2vec (768-d + nhãn), AST AudioSet (tag phi ngôn ngữ)
```

---

## 1. Mel-spectrogram (khớp tuyệt đối BigVGAN v2 22k)

Một trong những lỗi phổ biến nhất khi kết hợp decoder và neural vocoder là lệch tham số STFT/Mel. Dự án dùng **đúng** cấu hình của `nvidia/bigvgan_v2_22khz_80band_256x`:

- `sampling_rate = 22050`, `n_fft = 1024`, `win_size = 1024`, `hop_size = 256`
- `num_mels = 80`, `fmin = 0`, `fmax = null` (tức `sr / 2 = 11025 Hz`, **KHÔNG** dùng `8000 Hz` như HiFi-GAN cũ)
- Padding reflect `(n_fft - hop) // 2 = 384` mẫu ở cả hai đầu, gọi `torch.stft(..., center=False)` với cửa sổ Hann.
- Magnitude: $|X| = \sqrt{\text{Re}^2 + \text{Im}^2 + 10^{-9}}$.
- Thang tần số Mel: $m = 2595 \log_{10}(1 + f / 700)$, dùng basis Slaney của `librosa.filters.mel`.
- Nén biên độ log: $\log(\max(M, 10^{-5}))$.

`fsvc/models/vocoder.py` tự động đọc `config.json` của BigVGAN và **assert khớp** với `configs/base.yaml`.

---

## 2. Cao độ cơ bản F0 & chuẩn hóa log-F0

### So sánh các thuật toán trích F0

| Backend | Nguyên lý | Ưu điểm | Nhược điểm |
|---|---|---|---|
| **YIN / pYIN** (`librosa`) | Tự tương quan / hàm sai phân kết hợp HMM | Nhẹ, không cần GPU | Dễ lỗi quãng tám (octave error) khi hét/cười |
| **Harvest** (`pyworld`) | Phân tích phổ & ứng viên tần số cơ bản + làm mịn | Rất mượt cho giọng đọc thường | Kém ổn định với thì thầm/giọng khàn |
| **CREPE** (`torchcrepe`) | CNN trên waveform trực tiếp, trả thêm `periodicity` | Rất chính xác, chịu nhiễu & biểu cảm mạnh | Chậm trên CPU (dùng `tiny` khi test CPU, `full` trên GPU) |
| **FCPE** (`torchfcpe`, tùy chọn) | Neural pitch estimator nhanh | Nhanh và chính xác | Phụ thuộc API gói ngoài (fallback sang CREPE nếu không cài) |

Dải tần mặc định đặt rộng **`[50, 1100] Hz`** để không cắt cụt tiếng hét hoặc cười cao giọng. Ngưỡng voiced của CREPE (`crepe_periodicity_threshold = 0.4`) để trong config để dễ tinh chỉnh.

### Chuẩn hóa log-F0 (giữ biểu cảm, đổi khoảng giọng)

F0 chứa đồng thời **danh tính người nói** (mức trung bình $\mu$ và độ rộng quãng giọng $\sigma$) và **ngữ điệu/biểu cảm** (hình dạng đường cong chuẩn hóa). Công thức chuyển từ A sang B chỉ áp dụng trên các frame *voiced*:

$$\log F0_{\text{out}}(t) = \frac{\log F0_A(t) - \mu_A}{\sigma_A} \cdot \sigma_B + \mu_B + \Delta_{\text{semi}} \cdot \frac{\ln 2}{12}$$

- $\mu, \sigma$ tính trên miền log-F0 sau khi **cắt outlier ngoài phân vị `[2.5%, 97.5%]`**.
- **Chặn dưới `sigma_floor = 0.05`** để tránh chia cho 0 với giọng quá phẳng hoặc clip ngắn.
- **Xử lý thì thầm / không hữu thanh:** nếu tỉ lệ frame voiced `< min_voiced_ratio (0.05)`, hàm `logf0_stats` trả về `None` và `convert_f0` giữ nguyên đầu vào (không ép tạo F0 giả).
- **Lượng tử hóa coarse F0 cho decoder:** 256 bin trên thang log từ 50 đến 1100 Hz; `bin 0` dành riêng cho unvoiced.

### Đánh đổi khi tính $\mu_A, \sigma_A$ của nguồn

- Nếu có `source_ref_paths` (các câu neutral của A): giữ được **mức pitch tổng thể của cảm xúc** (ví dụ câu giận/hét của A cao hơn giọng thường của A nên sau khi chuẩn hóa sang B vẫn cao hơn giọng thường của B).
- Nếu chỉ có 1 câu nguồn (không có `source_ref_paths`): phải tính $\mu_A, \sigma_A$ ngay trên câu đó — khi đó mức pitch trung bình của cảm xúc bị "kéo" về trung bình của B (chỉ giữ hình dạng dao động nội tại). `convert.py` in cảnh báo rõ ràng khi rơi vào trường hợp này.

---

## 3. Năng lượng khung (Frame Log-Energy)

- Tính `RMS` theo từng khung với cùng reflect padding `(n_fft - hop) // 2` và `hop = 256` như Mel để đảm bảo số frame khớp tuyệt đối.
- Lấy `log(RMS + 1e-6)` rồi chuẩn hóa **z-score theo người nói** (`(e - μ_spk) / σ_spk`) để giữ *độ to tương đối* (phân biệt rõ hét vs nói thường vs thì thầm) khi đổi sang người nói đích.

---

## 4. Đặc trưng nội dung (Content SSL) & Information Perturbation

- **HuBERT-soft** (`bshall/hubert:main`, 256-d @ 50 Hz): gọn, tách speaker khá tốt.
- **WavLM-large lớp 6** (`microsoft/wavlm-large`, 1024-d @ 50 Hz): giàu thông tin ngữ âm nhưng có thể rò nhẹ âm sắc — cần ablation.
- **mHuBERT-147 lớp 9** (`utter-project/mHuBERT-147`, 768-d @ 50 Hz): đa ngôn ngữ, dùng cho giai đoạn tiếng Việt.

**Information Perturbation khi huấn luyện (tự tái tạo A → A):**
Vì không có dữ liệu song song giữa mọi cặp người nói và cảm xúc, khi train ta tạo 2 biến thể làm nhiễu âm sắc (`p1`, `p2`) bằng Praat `Change gender` (dịch ngẫu nhiên formant và pitch median). Content encoder chỉ nhìn biến thể nhiễu (xác suất `0.2 orig / 0.4 p1 / 0.4 p2`), trong khi F0, energy và mel đích **luôn lấy từ bản gốc**. Nhờ đó decoder buộc phải lấy âm sắc từ ECAPA embedding thay vì "nhìn trộm" từ content.

Nếu Praat thất bại (thường gặp trên clip thì thầm không có pitch), `perturb.py` tự động chuyển sang EQ ngẫu nhiên (scipy biquad peaking) để vẫn làm biến đổi nhẹ đặc tính phổ.

---

## 5. Căn chỉnh tần số khung (50 Hz ↔ 86.13 Hz)

Content SSL xuất ở `~50 Hz` (hop 320 @ 16 kHz), còn Mel xuất ở `~86.13 Hz` (hop 256 @ 22.05 kHz). Quy ước toàn repo:
- Đặc trưng liên tục (`content`): lưu ở tần số gốc trong cache cho gọn dung lượng, khi vào dataset/inference mới nội suy tuyến tính theo thời gian (`interp_to_length`) về đúng `T_mel`.
- `F0` và cờ `uv`: nội suy **trên miền log-F0 giữa các frame voiced** (không nội suy trực tiếp 0 Hz với 200 Hz để tránh méo sườn), cờ `uv` lấy theo láng giềng gần nhất (`nearest`).

---

## 6. Speaker Embedding & Emotion/Audio Tagging

- **ECAPA-TDNN** (`speechbrain/spkrec-ecapa-voxceleb`, 192-d, L2-norm): dùng làm điều kiện giọng đích. Với few-shot, cắt các audio tham chiếu thành chunk 3 giây, trích embedding từng chunk, lấy trung bình rồi L2-norm. Khi train chỉ ưu tiên câu `neutral/regular` để giảm rò cảm xúc vào speaker vector.
- **WavLM-base-plus-sv** (`microsoft/wavlm-base-plus-sv`): chỉ dùng để **đánh giá SECS** (khác mô hình với lúc train để tránh thiên lệch).
- **emotion2vec+ base** (`emotion2vec/emotion2vec_plus_base`): trích nhãn cảm xúc + vector 768-d cho đánh giá/demo.
- **AST AudioSet** (`MIT/ast-finetuned-audioset-10-10-0.4593`): xác suất các lớp phi ngôn ngữ (`Laughter`, `Breathing`, `Whispering`, `Shout`, `Yell`, `Screaming`, `Sigh`, `Crying sobbing`, `Speech`).
