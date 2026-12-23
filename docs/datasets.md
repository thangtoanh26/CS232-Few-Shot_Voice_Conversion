# Bộ dữ liệu, License & Quản lý lưu trữ

## Tổng quan bộ dữ liệu tiếng Anh (P0–P5)

| Dataset | Vai trò | Số người nói / Thời lượng | Tần số gốc | License | Cách tải |
|---|---|---|---|---|---|
| **VCTK 0.92** | Nền đa người nói (neutral) | ~110 người, ~44 giờ | 48 kHz | CC BY 4.0 (xem trang Edinburgh DataShare) | Tự động: `python -m fsvc.data.download vctk` |
| **ESD (English)** | 5 cảm xúc song song (`neutral/happy/angry/sad/surprise`) — **chủ lực cho SER & MCD** | 10 người (`0011`–`0020`), ~12–15 giờ | 16 kHz | Phi thương mại / nghiên cứu (theo điều khoản HLTSingapore) | **Thủ công** (Google Drive từ README `HLTSingapore/Emotional-Speech-Data`) |
| **EARS** | Bao phủ whisper, shout/loud, cười, thở, 22 cảm xúc, hội thoại tự do | 107 người (`p001`–`p107`), ~100 giờ | 48 kHz | CC BY-NC 4.0 (phi thương mại) | Tự động từng speaker: `python -m fsvc.data.download ears --speakers p001 p002 ...` |
| **Expresso** *(tùy chọn)* | Đọc & hội thoại biểu cảm (laugh, whisper, …) | 4 người, ~40 giờ | 48 kHz | CC BY-NC 4.0 | Tùy chọn — URL tarball `# UNVERIFIED`, khuyến nghị mirror Hugging Face `ylacombe/expresso` |
| **LibriTTS-R (`train-clean-100`)** *(tùy chọn)* | Tăng đa dạng người nói cho zero/few-shot | ~247 người, ~54 giờ | 24 kHz | CC BY 4.0 | Tự động: `python -m fsvc.data.download libritts_r` |

### Giai đoạn tiếng Việt (P6)
- **VIVOS** (~15 giờ, đọc sạch, phi thương mại / nghiên cứu)
- **Common Voice VI** (CC0)
- **Tự thu âm nội bộ** (có đồng ý của người nói) cho các giọng đích B và một số mẫu cảm xúc tiếng Việt.

## Chi tiết URL & trạng thái xác minh

- **VCTK 0.92:** `https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip` (đã xác minh từ docs cộng đồng & handle `10283/3443`).
- **EARS:** `https://github.com/facebookresearch/ears_dataset/releases/download/dataset/{spk}.zip` với `spk` từ `p001` đến `p107` (đã xác minh format `p001.zip`). Metadata `speaker_statistics.json` và `transcripts.json` lấy từ repo `facebookresearch/ears_dataset`.
- **LibriTTS-R (`train-clean-100`):** `https://www.openslr.org/resources/141/train_clean_100.tar.gz` (đã xác minh trên OpenSLR 141).
- **Expresso:** `https://dl.fbaipublicfiles.com/textless_nlp/expresso/expresso.tar` — đánh dấu **`# UNVERIFIED`** trong `download.py`; nếu link không phản hồi, tải qua Hugging Face `ylacombe/expresso`.
- **ESD:** Tải thủ công theo README tại `https://github.com/HLTSingapore/Emotional-Speech-Data` (mục Google Drive link). Giải nén phần English (`0011`–`0020`) vào `data/raw/esd/`.

## Phân bố giới tính ESD-EN (`0011`–`0020`)
- **Nam (M):** `0011, 0012, 0013, 0014, 0019, 0020`
- **Nữ (F):** `0015, 0016, 0017, 0018`

## Cấu trúc thư mục dữ liệu

```text
data/
  raw/
    vctk/VCTK-Corpus-0.92/{wav48_silence_trimmed, txt, speaker-info.txt}
    esd/{0011..0020}/{Neutral,Happy,Angry,Sad,Surprise}/*.wav + <spk>.txt
    ears/{speaker_statistics.json, transcripts.json, p001..p107/...}
    expresso/   # tùy chọn
    libritts_r/ # tùy chọn
  manifests/
    vctk.csv  esd.csv  ears.csv
  splits/
    splits.json
cache/
  <dataset>/<utt_id>.pt
  stats/{speaker_stats.json, mel_stats.pt}
```

## Ước lượng dung lượng & mẹo lưu trữ

Với ~60–80 giờ dữ liệu huấn luyện (giả sử chọn VCTK + ESD + tập con/toàn bộ EARS):
- Audio gốc (nén): ~15–40 GB (tùy có tải full EARS hay không).
- **Cache đặc trưng fp16** (mel, f0, uv, energy, 3 biến thể content `{orig, p1, p2}`, ecapa): khoảng **15–25 GB**.
- Khuyến nghị:
  - Chạy `preprocess.py` một lần (có hỗ trợ resume — tự bỏ qua file `.pt` đã tồn tại).
  - Nén/upload `cache/` thành **Google Drive folder** (nếu dùng Colab) hoặc **Kaggle Dataset riêng** (private, tối ưu cho 4 tài khoản T4 đọc song song mà không phải trích đặc trưng lại).
  - Nếu đĩa hạn hẹp, tải EARS theo danh sách speaker cân bằng giới tính (ví dụ 30–50 speaker) thay vì cả 107 speaker.

## Đạo đức & quyền riêng tư
- Các bộ EARS, Expresso, ESD đều mang điều khoản **phi thương mại** — phù hợp cho đồ án môn học và nghiên cứu, không dùng cho sản phẩm thương mại.
- Với giọng tự thu để demo: bắt buộc có sự đồng ý của người nói và ghi chú rõ trong báo cáo/demo.
