# Nhật ký thí nghiệm (Experiment Log)

Ghi lại toàn bộ kết quả chạy chính thức và ablation ở đây. Mọi con số nên có dạng `mean ± 95% CI` từ `python -m fsvc.eval.aggregate`.

## Bảng so sánh tổng thể (English Held-out Test)

| Run ID | Method | Config / Ghi chú | Ref len | WER ↓ | SECS (tgt) ↑ | SECS (src) ↓ | F0 Corr ↑ | VDE ↓ | Energy Corr ↑ | Emo Match ↑ | UTMOS ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | `world` | Baseline xử lý tín hiệu | 30s | — | — | — | — | — | — | — | — |
| B1 | `knnvc` | Baseline mạnh không train (k=4) | 30s | — | — | — | — | — | — | — | — |
| M0 | `ours-reg` | `configs/regression.yaml` (100k) | 30s | — | — | — | — | — | — | — | — |
| M1 | `ours-cfm` | `configs/cfm.yaml` (200k, steps=16, cfg=0.7) | 30s | — | — | — | — | — | — | — | — |
| M2 | `ours-cfm-adapt` | Few-shot adapt 600 steps (AdaLN + spk proj) | 30s | — | — | — | — | — | — | — | — |
| UB | `seedvc` | Upper bound (pretrained) | 30s | — | — | — | — | — | — | — | — |

## Bảng theo nhóm biểu cảm (Category Breakdown)

| Method | neutral | happy | angry | sad | surprise | whisper | shout | laugh | breath | conversational |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `world` | — | — | — | — | — | — | — | — | — | — |
| `knnvc` | — | — | — | — | — | — | — | — | — | — |
| `ours-cfm` | — | — | — | — | — | — | — | — | — | — |

*(Điền metric chính tương ứng: Emo match / AST tag ratio / UTMOS tùy mục phân tích.)*

## Ablation Studies (trên cùng split held-out)

| ID | Thay đổi so với M1 | WER ↓ | SECS (tgt) ↑ | SECS (src) ↓ | F0 Corr ↑ | Emo Match ↑ | Nhận xét |
|---|---|---:|---:|---:|---:|---:|---|
| A1 | `use_f0: false` | — | — | — | — | — | — |
| A2 | `use_energy: false` | — | — | — | — | — | — |
| A3 | `perturb_probs: [1, 0, 0]` | — | — | — | — | — | — |
| A4 | `content.backend: wavlm6` | — | — | — | — | — | — |
| A5 | Không truyền `source_ref_paths` | — | — | — | — | — | — |
| A6 | `n_ref_utts_train: 1` | — | — | — | — | — | — |

## Mở rộng tiếng Việt (P6)

| Run ID | Content Encoder | CER (PhoWhisper) ↓ | SECS (tgt) ↑ | F0 Syllable Corr ↑ | UTMOS ↑ | Ghi chú |
|---|---|---:|---:|---:|---:|---|
| VI-0 | `hubert_soft` | — | — | — | — | Zero-shot chuyển sang tiếng Việt |
| VI-1 | `mhubert147` (layer 9) | — | — | — | — | So sánh giữ thanh điệu |
