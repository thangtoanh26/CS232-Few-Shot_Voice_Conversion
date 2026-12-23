"""VCDecoder supporting both Regression (L1) and OT-CFM (Flow Matching) modes."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from fsvc.features.content import CONTENT_DIMS
from fsvc.models.modules import AdaLN, AdaLNConformerBlock, SinusoidalTimeEmbedding


class VCDecoder(nn.Module):
    """Frame-synchronous AdaLN Conformer decoder mapping content + prosody + speaker to mel."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        mcfg = cfg["model"]
        acfg = cfg["audio"]
        ccfg = cfg.get("content", {"backend": "hubert_soft"})

        self.mode = str(mcfg.get("mode", "cfm")).lower()
        if self.mode not in ("regression", "cfm"):
            raise ValueError(f"Unsupported model.mode: {self.mode!r}")

        self.d_model = int(mcfg.get("d_model", 384))
        self.n_mels = int(acfg.get("n_mels", 80))
        self.content_dim = int(mcfg.get("content_dim", CONTENT_DIMS.get(ccfg.get("backend", "hubert_soft"), 256)))
        self.f0_bins = int(mcfg.get("f0_bins", 256))
        self.spk_dim = int(mcfg.get("spk_dim", 192))
        self.use_f0 = bool(mcfg.get("use_f0", True))
        self.use_energy = bool(mcfg.get("use_energy", True))
        self.sigma_min = float(mcfg.get("sigma_min", 1e-4))
        self.cfg_drop_prob = float(mcfg.get("cfg_drop_prob", 0.1))

        self.content_proj = nn.Linear(self.content_dim, self.d_model)
        if self.use_f0:
            self.f0_emb = nn.Embedding(self.f0_bins + 1, self.d_model)
            self.uv_emb = nn.Embedding(2, self.d_model)
        if self.use_energy:
            self.energy_proj = nn.Linear(1, self.d_model)

        self.spk_proj = nn.Sequential(
            nn.Linear(self.spk_dim, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        # Learnable null speaker embedding for Classifier-Free Guidance (CFG)
        self.null_spk = nn.Parameter(torch.zeros(self.spk_dim))

        if self.mode == "cfm":
            self.xt_proj = nn.Linear(self.n_mels, self.d_model)
            self.time_emb = SinusoidalTimeEmbedding(self.d_model)

        self.blocks = nn.ModuleList(
            [
                AdaLNConformerBlock(
                    d_model=self.d_model,
                    cond_dim=self.d_model,
                    n_heads=int(mcfg.get("n_heads", 4)),
                    ffn_mult=int(mcfg.get("ffn_mult", 4)),
                    conv_kernel=int(mcfg.get("conv_kernel", 31)),
                    dropout=float(mcfg.get("dropout", 0.1)),
                )
                for _ in range(int(mcfg.get("n_layers", 6)))
            ]
        )
        self.final_norm = AdaLN(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.n_mels)

    def _build_frame_cond(
        self,
        content: torch.Tensor,
        f0_coarse: torch.Tensor,
        uv: torch.Tensor,
        energy: torch.Tensor,
    ) -> torch.Tensor:
        h = self.content_proj(content)
        if self.use_f0:
            h = h + self.f0_emb(f0_coarse.clamp(0, self.f0_bins)) + self.uv_emb(uv.clamp(0, 1))
        if self.use_energy:
            h = h + self.energy_proj(energy.unsqueeze(-1))
        return h

    def forward(
        self,
        content: torch.Tensor,
        f0_coarse: torch.Tensor,
        uv: torch.Tensor,
        energy: torch.Tensor,
        spk_emb: torch.Tensor,
        mask: torch.Tensor | None = None,
        x_t: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict mel (regression) or velocity field (cfm) of shape ``[B, T, n_mels]``."""
        h = self._build_frame_cond(content, f0_coarse, uv, energy)
        cond = self.spk_proj(spk_emb)
        if self.mode == "cfm":
            if x_t is None or t is None:
                raise ValueError("CFM forward requires x_t and t tensors.")
            h = h + self.xt_proj(x_t)
            cond = cond + self.time_emb(t)

        for blk in self.blocks:
            h = blk(h, cond, mask=mask)
        h = self.final_norm(h, cond)
        out = self.out_proj(h)
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute masked L1 loss (regression) or masked OT-CFM velocity MSE loss (cfm)."""
        mel = batch["mel"]            # [B, T, 80]
        content = batch["content"]
        f0_coarse = batch["f0_coarse"]
        uv = batch["uv"]
        energy = batch["energy"]
        spk_emb = batch["spk_emb"]
        mask = batch["mask"]          # [B, T] bool

        if self.mode == "regression":
            pred = self.forward(content, f0_coarse, uv, energy, spk_emb, mask=mask)
            diff = torch.abs(pred - mel) * mask.unsqueeze(-1).to(pred.dtype)
            denom = mask.sum().clamp(min=1) * mel.shape[-1]
            return diff.sum() / denom

        bsz = mel.shape[0]
        device = mel.device
        # CFG speaker dropout
        if self.training and self.cfg_drop_prob > 0.0:
            drop_mask = torch.rand(bsz, device=device) < self.cfg_drop_prob
            spk_in = torch.where(drop_mask.unsqueeze(-1), self.null_spk.unsqueeze(0).expand_as(spk_emb), spk_emb)
        else:
            spk_in = spk_emb

        x0 = torch.randn_like(mel)
        t = torch.rand(bsz, device=device, dtype=mel.dtype)
        t_exp = t[:, None, None]
        x_t = (1.0 - (1.0 - self.sigma_min) * t_exp) * x0 + t_exp * mel
        target_v = mel - (1.0 - self.sigma_min) * x0

        pred_v = self.forward(content, f0_coarse, uv, energy, spk_in, mask=mask, x_t=x_t, t=t)
        sq = (pred_v - target_v).pow(2) * mask.unsqueeze(-1).to(pred_v.dtype)
        denom = mask.sum().clamp(min=1) * mel.shape[-1]
        return sq.sum() / denom

    @torch.inference_mode()
    def sample(
        self,
        content: torch.Tensor,
        f0_coarse: torch.Tensor,
        uv: torch.Tensor,
        energy: torch.Tensor,
        spk_emb: torch.Tensor,
        mask: torch.Tensor | None = None,
        n_steps: int = 16,
        cfg_scale: float = 0.7,
    ) -> torch.Tensor:
        """Generate normalized mel-spectrogram ``[B, T, n_mels]``."""
        if self.mode == "regression":
            return self.forward(content, f0_coarse, uv, energy, spk_emb, mask=mask)

        bsz, t_len, _ = content.shape
        device = content.device
        x = torch.randn(bsz, t_len, self.n_mels, device=device, dtype=content.dtype)
        dt = 1.0 / max(int(n_steps), 1)
        null_spk = self.null_spk.unsqueeze(0).expand_as(spk_emb)

        for i in range(int(n_steps)):
            t_val = torch.full((bsz,), float(i) * dt, device=device, dtype=content.dtype)
            v_cond = self.forward(content, f0_coarse, uv, energy, spk_emb, mask=mask, x_t=x, t=t_val)
            if cfg_scale > 0.0:
                v_uncond = self.forward(content, f0_coarse, uv, energy, null_spk, mask=mask, x_t=x, t=t_val)
                v = v_cond + float(cfg_scale) * (v_cond - v_uncond)
            else:
                v = v_cond
            x = x + dt * v
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        return x

    def adaptation_parameters(self) -> list[nn.Parameter]:
        """Return only AdaLN and speaker-projection parameters for few-shot adaptation."""
        params: list[nn.Parameter] = []
        for p in self.spk_proj.parameters():
            params.append(p)
        for m in self.modules():
            if isinstance(m, AdaLN):
                params.extend(list(m.proj.parameters()))
        return params


def _unused_check():
    _ = F
