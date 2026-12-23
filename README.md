# Few-shot Expressive Voice Conversion (CS232)

Dự án **biến đổi giọng nói ít mẫu có giữ biểu cảm** (Few-shot Expressive Voice Conversion): chuyển đổi giọng người nói **A (nguồn)** sang giọng người nói **B (đích)** chỉ từ vài giây đến vài chục giây audio tham chiếu của B, đồng thời **giữ nguyên nội dung nói** và **biểu cảm** (5 cảm xúc cơ bản: neutral, happy, angry, sad, surprise; cùng với cười, thở, thì thầm, hét).

> [!IMPORTANT]
> **Lưu ý đạo đức & đồng ý của người nói:** Chỉ sử dụng giọng nói tham chiếu từ bộ dữ liệu công khai đúng license hoặc từ người nói đã **đồng ý rõ ràng**. Không sử dụng dự án cho mục đích mạo danh, lừa đảo hoặc giả mạo danh tính.

## Hướng tiếp cận

Thay vì dùng một công cụ end-to-end có sẵn, dự án xây dựng pipeline **tách rời (disentangled)** gồm các khối có thể giải thích và làm ablation rõ ràng:

- **Nội dung (Content):** HuBERT-soft (hoặc WavLM lớp 6 / mHuBERT-147 cho tiếng Việt) trên audio bị *information perturbation* khi huấn luyện để giảm rò âm sắc.
- **Biểu cảm (Prosody):** Đường cong `log-F0` chuẩn hóa theo người nói (CREPE/Harvest/pYIN) + năng lượng `log-RMS` z-score.
- **Âm sắc (Speaker identity):** Trung bình ECAPA-TDNN embedding trên nhiều câu tham chiếu (ưu tiên câu trung tính).
- **Decoder:** Conformer + AdaLN hỗ trợ 2 chế độ: **Regression (L1)** và **OT-CFM (Flow Matching)**.
- **Vocoder:** `nvidia/bigvgan_v2_22khz_80band_256x` (22.05 kHz, 80 mel, hop 256, `fmax=null=11025`).
- **Baselines đối chiếu:** WORLD vocoder (xử lý tín hiệu cổ điển), kNN-VC (baseline mạnh không train), và Seed-VC (mốc trên, tùy chọn).

## Cấu trúc thư mục

```text
CS232/
  configs/          # Cấu hình YAML (base, regression, cfm, eval_protocol)
  docs/             # Tài liệu tiếng Việt: roadmap, pipeline, datasets, eval, realtime, log
  fsvc/             # Thư viện Python chính
    features/       # Trích xuất Mel, F0, Energy, Content SSL, Speaker, Emotion, AST, Align
    data/           # Tải dữ liệu, manifests, splits, perturbation, preprocess, dataset
    baselines/      # WORLD VC, kNN-VC, wrapper Seed-VC
    models/         # AdaLN Conformer, VCDecoder (Regression/CFM), BigVGAN wrapper
    eval/           # Protocol tạo cặp kiểm thử, metrics, runner, aggregate, plots
  app/              # Demo Gradio & ứng dụng listening test (MOS/SMOS)
  tools/            # Script sinh các notebook Colab/Kaggle
  notebooks/        # 01–05 notebook chạy trên Colab/Kaggle
  tests/            # Unit tests (numpy chạy local; torch/librosa tự skip nếu thiếu)
```

## Quickstart

### 1. Kiểm tra local (Windows / CPU nhẹ)
Máy local chỉ dùng để viết code và chạy unit test nhẹ (không tải dataset hay train ở local):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -q
```

### 2. Chạy trên Google Colab / Kaggle T4
1. Push repo này lên GitHub (hoặc nén copy lên Google Drive).
2. Mở lần lượt các notebook trong `notebooks/`:
   - `01_feature_pipeline.ipynb`: Minh họa và so sánh pipeline đặc trưng âm thanh (Mel, 3 backend F0 trên clip thì thầm/hét/cười, Energy, ma trận cosine speaker, emotion2vec/AST).
   - `02_data_preprocess.ipynb`: Tải VCTK/EARS (và tải thủ công ESD), tạo manifest, chia split, tiền xử lý vào `cache/` (có thể resume).
   - `03_train.ipynb`: Huấn luyện `regression` → `cfm` (lưu checkpoint lên Drive / Kaggle output, tự resume giữa các session).
   - `04_eval.ipynb`: Tạo `pairs.csv` held-out, chạy đánh giá các method, xuất bảng markdown + biểu đồ.
   - `05_demo.ipynb`: Khởi chạy Gradio demo có `--share`.

## Tài liệu chi tiết

- [Lộ trình P0–P6 & mở rộng](docs/roadmap.md)
- [Pipeline trích xuất đặc trưng âm thanh](docs/feature_pipeline.md)
- [Bộ dữ liệu, license & dung lượng](docs/datasets.md)
- [Phương pháp đánh giá & listening test](docs/evaluation.md)
- [Thiết kế streaming real-time (tham khảo)](docs/realtime_design.md)
- [Nhật ký thí nghiệm](docs/experiment_log.md)
