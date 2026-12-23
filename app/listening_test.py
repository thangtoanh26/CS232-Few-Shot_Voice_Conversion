"""Blinded subjective listening test app (MOS, SMOS, emotion/expression identification)."""

from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime
from pathlib import Path


def build_listening_app(samples_dir: Path, log_csv: Path):
    import gradio as gr

    wavs = sorted(samples_dir.rglob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"No .wav samples found in {samples_dir}")

    labels = ["neutral", "happy", "angry", "sad", "surprise", "whisper", "shout", "laugh", "breath", "other"]

    def _next_sample():
        chosen = random.choice(wavs)
        return str(chosen), str(chosen.relative_to(samples_dir))

    def _submit(rater_id, sample_rel, mos, smos, emotion):
        if not sample_rel:
            raise gr.Error("Nhấn 'Lấy mẫu mới' trước khi gửi đánh giá.")
        log_csv.parent.mkdir(parents=True, exist_ok=True)
        write_header = not log_csv.exists()
        with open(log_csv, "a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["timestamp", "rater_id", "sample_rel", "mos", "smos", "emotion"])
            writer.writerow([datetime.utcnow().isoformat(), rater_id or "anon", sample_rel, mos, smos, emotion])
        nxt_path, nxt_rel = _next_sample()
        return f"Đã lưu đánh giá cho `{sample_rel}`. Tiếp tục mẫu mới!", nxt_path, nxt_rel

    with gr.Blocks(title="FSVC Listening Test") as app:
        gr.Markdown(
            "# Đánh giá chủ quan (Blinded Listening Test)\n"
            "Nghe mẫu ngẫu nhiên (tên phương pháp đã được ẩn) và chấm điểm **MOS**, **SMOS**, và **biểu cảm**."
        )
        rater_id = gr.Textbox(label="Mã người nghe (tùy chọn)")
        sample_rel = gr.State("")
        btn_next = gr.Button("Lấy mẫu mới")
        audio = gr.Audio(label="Mẫu âm thanh", type="filepath")
        mos = gr.Slider(1, 5, value=3, step=1, label="MOS — Độ tự nhiên (1=rất tệ, 5=rất tự nhiên)")
        smos = gr.Slider(1, 5, value=3, step=1, label="SMOS — Giống giọng đích (1=khác hẳn, 5=rất giống)")
        emotion = gr.Radio(labels, value="neutral", label="Cảm xúc / biểu cảm bạn nghe được")
        btn_submit = gr.Button("Gửi đánh giá & sang mẫu tiếp", variant="primary")
        status = gr.Markdown("")

        btn_next.click(_next_sample, outputs=[audio, sample_rel])
        btn_submit.click(
            _submit,
            inputs=[rater_id, sample_rel, mos, smos, emotion],
            outputs=[status, audio, sample_rel],
        )
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch blinded listening test app.")
    parser.add_argument("--samples-dir", type=Path, default=Path("results"))
    parser.add_argument("--log-csv", type=Path, default=Path("results/listening_test.csv"))
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    app = build_listening_app(args.samples_dir, args.log_csv)
    app.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
