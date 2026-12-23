"""Gradio Blocks demo for Few-shot Expressive Voice Conversion."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from fsvc.audio import load_wav, resample_audio, save_wav
from fsvc.config import load_config
from fsvc.convert import convert
from fsvc.eval.metrics import logf0_metrics
from fsvc.eval.plots import plot_mel_and_f0
from fsvc.features.f0 import extract_f0


def build_demo(default_ckpt: str = "", device: str = "cuda"):
    import gradio as gr

    cfg = load_config()
    sr = int(cfg["audio"]["sr"])

    def _run(src_audio, ref_files, src_ref_files, method, ckpt_path, semitone, cfm_steps):
        if not src_audio:
            raise gr.Error("Vui lòng tải lên hoặc thu âm giọng nguồn (A).")
        if not ref_files:
            raise gr.Error("Vui lòng cung cấp ít nhất 1 file giọng tham chiếu đích (B).")

        refs = [f if isinstance(f, str) else f.name for f in ref_files]
        src_refs = [f if isinstance(f, str) else f.name for f in src_ref_files] if src_ref_files else None
        ckpt = ckpt_path.strip() or None

        wav_out, out_sr, info = convert(
            source_path=src_audio,
            ref_paths=refs,
            method=method,
            source_ref_paths=src_refs,
            semitone_shift=float(semitone),
            ckpt=ckpt,
            cfm_steps=int(cfm_steps),
            device=device,
        )
        fd = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        out_path = Path(fd.name)
        fd.close()
        save_wav(out_path, wav_out, out_sr)

        # Quick diagnostics (F0 overlay + optional pretrained eval metrics)
        wav_src = load_wav(src_audio, sr=sr)
        wav_src16 = resample_audio(wav_src, sr, 16000)
        wav_out16 = resample_audio(wav_out, out_sr, 16000)
        wav_ref16 = resample_audio(load_wav(refs[0], sr=sr), sr, 16000)
        t_len = max(8, len(wav_src) // int(cfg["audio"]["hop"]))
        f0_s, uv_s = extract_f0(wav_src16, 16000, t_len, f0_cfg=cfg["f0"], device=device)
        f0_o, uv_o = extract_f0(wav_out16, 16000, t_len, f0_cfg=cfg["f0"], device=device)
        f0m = logf0_metrics(f0_s, uv_s, f0_o, uv_o)

        lines = [f"- **F0 Corr (z-norm):** `{f0m['f0_corr']:.3f}` | **VDE:** `{f0m['vde']:.3f}`"]
        try:
            from fsvc.features.speaker import cosine, get_wavlm_sv_encoder

            sv = get_wavlm_sv_encoder(device=device)
            secs = cosine(sv.embed(wav_out16), sv.embed(wav_ref16))
            lines.append(f"- **SECS (WavLM-SV, out↔tgt):** `{secs:.3f}`")
        except Exception:
            lines.append("- **SECS:** *(bỏ qua — chưa tải WavLM-SV)*")
        try:
            from fsvc.features.emotion import get_emotion_analyzer

            emo = get_emotion_analyzer()
            es = emo.analyze(wav_src16, sr=16000)
            eo = emo.analyze(wav_out16, sr=16000)
            lines.append(f"- **Emotion (emotion2vec):** `{es['label']}` → `{eo['label']}`")
        except Exception:
            lines.append("- **Emotion:** *(bỏ qua — chưa cài/tải funasr emotion2vec)*")
        try:
            from fsvc.features.emotion import get_ast_tagger

            ast = get_ast_tagger(device=device)
            ts = ast.tag(wav_src16, sr=16000)
            to = ast.tag(wav_out16, sr=16000)
            top_k = sorted(ts.items(), key=lambda x: x[1], reverse=True)[:3]
            ast_str = ", ".join(f"{k}: {v:.2f}→{to.get(k, 0.0):.2f}" for k, v in top_k)
            lines.append(f"- **AST tags (src→out):** {ast_str}")
        except Exception:
            lines.append("- **AST tags:** *(bỏ qua — chưa tải AST)*")

        fig = plot_mel_and_f0(
            info.get("mel_src"),
            info.get("mel_out"),
            f0_src=info.get("f0_src", f0_s),
            f0_expected=info.get("f0_expected"),
            f0_out=f0_o,
            sr=sr,
            hop=int(cfg["audio"]["hop"]),
            title=f"Method: {method}",
        )
        return str(out_path), fig, "\n".join(lines)

    with gr.Blocks(title="Few-shot Expressive VC (CS232)") as demo:
        gr.Markdown(
            "# Few-shot Expressive Voice Conversion (CS232)\n"
            "> **Lưu ý đạo đức:** Chỉ sử dụng giọng nói tham chiếu từ bộ dữ liệu công khai hoặc từ người nói đã **đồng ý rõ ràng**."
        )
        with gr.Row():
            with gr.Column():
                src_audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Giọng nguồn (A)")
                ref_files = gr.File(file_count="multiple", file_types=["audio"], label="Giọng tham chiếu đích (B)")
                src_ref_files = gr.File(
                    file_count="multiple", file_types=["audio"], label="Ref trung tính của nguồn (tùy chọn)"
                )
                method = gr.Dropdown(["ours", "world", "knnvc", "seedvc"], value="ours", label="Phương pháp")
                ckpt_path = gr.Textbox(value=default_ckpt, label="Checkpoint path (dùng cho 'ours')")
                semitone = gr.Slider(-12, 12, value=0, step=1, label="Dịch cao độ (semitones)")
                cfm_steps = gr.Slider(4, 32, value=16, step=2, label="Số bước Euler CFM")
                btn = gr.Button("Chuyển đổi giọng", variant="primary")
            with gr.Column():
                out_audio = gr.Audio(label="Kết quả chuyển đổi", type="filepath")
                out_plot = gr.Plot(label="Mel-spectrogram & F0 Overlay")
                out_metrics = gr.Markdown(label="Chỉ số nhanh")

        btn.click(
            _run,
            inputs=[src_audio, ref_files, src_ref_files, method, ckpt_path, semitone, cfm_steps],
            outputs=[out_audio, out_plot, out_metrics],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Gradio demo for FSVC.")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    demo = build_demo(default_ckpt=args.ckpt, device=args.device)
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
