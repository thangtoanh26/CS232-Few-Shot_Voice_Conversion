"""VCDecoder shape and tiny-overfit tests (skipped if torch is unavailable)."""

import pytest

torch = pytest.importorskip("torch")

from fsvc.config import load_config
from fsvc.models.decoder import VCDecoder


@pytest.mark.parametrize("mode", ["regression", "cfm"])
def test_decoder_shapes_and_sample(mode):
    cfg = load_config(f"configs/{mode}.yaml", overrides={"model": {"d_model": 64, "n_layers": 2, "n_heads": 4}})
    model = VCDecoder(cfg)
    bsz, t_len = 2, 16
    batch = {
        "mel": torch.randn(bsz, t_len, 80),
        "content": torch.randn(bsz, t_len, 256),
        "f0_coarse": torch.randint(0, 257, (bsz, t_len)),
        "uv": torch.randint(0, 2, (bsz, t_len)),
        "energy": torch.randn(bsz, t_len),
        "spk_emb": torch.randn(bsz, 192),
        "mask": torch.ones(bsz, t_len, dtype=torch.bool),
    }
    loss = model.compute_loss(batch)
    assert torch.isfinite(loss)
    out = model.sample(
        batch["content"], batch["f0_coarse"], batch["uv"], batch["energy"], batch["spk_emb"],
        mask=batch["mask"], n_steps=2, cfg_scale=0.5,
    )
    assert out.shape == (bsz, t_len, 80)


def test_decoder_regression_overfit():
    torch.manual_seed(0)
    cfg = load_config("configs/regression.yaml", overrides={"model": {"d_model": 64, "n_layers": 2, "n_heads": 4, "dropout": 0.0}})
    model = VCDecoder(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batch = {
        "mel": torch.randn(2, 12, 80),
        "content": torch.randn(2, 12, 256),
        "f0_coarse": torch.randint(1, 256, (2, 12)),
        "uv": torch.ones(2, 12, dtype=torch.long),
        "energy": torch.randn(2, 12),
        "spk_emb": torch.randn(2, 192),
        "mask": torch.ones(2, 12, dtype=torch.bool),
    }
    first = float(model.compute_loss(batch).item())
    for _ in range(50):
        opt.zero_grad()
        loss = model.compute_loss(batch)
        loss.backward()
        opt.step()
    last = float(model.compute_loss(batch).item())
    assert last <= 0.5 * first
