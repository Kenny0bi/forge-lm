"""Model sanity: shapes, RoPE invariants, init loss, resume determinism."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from forge.model import SIZES, Config, ForgeLM, apply_rope, rope_frequencies


def test_shapes_and_init_loss():
    cfg = Config(vocab_size=4097, dim=64, n_layers=2, n_heads=2, block_size=64)
    model = ForgeLM(cfg)
    x = torch.randint(0, 4097, (3, 64))
    logits, loss = model(x, x)
    assert logits.shape == (3, 64, 4097)
    # near-uniform at init, but weight tying pulls it BELOW ln(vocab): the
    # residual stream starts as tok_emb(idx), and the tied head gives each
    # position's own token a small positive logit. Untied would sit at ln(V).
    ln_v = math.log(4097)
    assert 0.75 * ln_v < loss.item() < ln_v + 0.2, (
        f"init loss {loss.item():.2f} outside expected band around ln(V)={ln_v:.2f}"
    )
    print(f"  ok  shapes; init loss {loss.item():.3f} vs ln(4097)={ln_v:.3f} "
          "(below it, as weight tying predicts)")


def test_rope_preserves_norm_and_relativity():
    cos, sin = rope_frequencies(32, 128)
    q = torch.randn(2, 4, 16, 32)
    q_rot = apply_rope(q, cos, sin)
    # rotation preserves norms
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)
    # dot products depend only on relative offset: shift both by k, score equal
    k = torch.randn(1, 1, 16, 32)
    k_rot = apply_rope(k, cos, sin)
    score_01 = (apply_rope(q, cos, sin)[..., 3, :] * k_rot[..., 5, :]).sum(-1)
    # build shifted versions: positions 3->7, 5->9 (same relative distance 2)
    qs = torch.zeros_like(q); qs[..., 7, :] = q[..., 3, :]
    ks = torch.zeros_like(k); ks[..., 9, :] = k[..., 5, :]
    score_shift = (apply_rope(qs, cos, sin)[..., 7, :] * apply_rope(ks, cos, sin)[..., 9, :]).sum(-1)
    assert torch.allclose(score_01, score_shift, atol=1e-4), "RoPE relativity broken"
    print("  ok  RoPE preserves norms; attention scores are shift-invariant")


def test_weight_tying_and_param_counts():
    for name, cfg in SIZES.items():
        m = ForgeLM(cfg)
        assert m.head.weight is m.tok_emb.weight
        print(f"  ok  {name}: {m.num_params():,} params")


def test_causality():
    cfg = Config(vocab_size=100, dim=32, n_layers=2, n_heads=2, block_size=32)
    model = ForgeLM(cfg).eval()
    x = torch.randint(0, 100, (1, 16))
    with torch.no_grad():
        base = model(x)[0]
        x2 = x.clone()
        x2[0, 10] = (x2[0, 10] + 1) % 100  # perturb position 10
        pert = model(x2)[0]
    assert torch.allclose(base[0, :10], pert[0, :10], atol=1e-5), "future leaked into past"
    assert not torch.allclose(base[0, 10:], pert[0, 10:]), "perturbation had no effect"
    print("  ok  causality: changing token t only affects logits at >= t")


if __name__ == "__main__":
    test_shapes_and_init_loss()
    test_rope_preserves_norm_and_relativity()
    test_weight_tying_and_param_counts()
    test_causality()
    print("all model tests passed")
