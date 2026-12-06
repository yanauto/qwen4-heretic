"""Pure-synthetic unit test for EXP-W2-03 (RCO manifold, MCKP DP, gguf_splice_rco, libggml dequant autograd).

Zero real model weights loaded; runs in <1 second on CPU.
"""

from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_splice_rco import splice_rco_gguf
from gguf_swap_ple import _align_up, parse_gguf_layout
from rco_gguf_qwen4 import (
    budget_normal,
    expected_budget,
    mckp_solve,
    project_gradient,
    retraction,
    vector_transport,
)


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _make_tiny_gguf(path: Path, t0_fill: int, t1_fill: int, ple_fill: int, t0_type: int = 0) -> None:
    align = 32
    kv = _pack_str("general.alignment") + struct.pack("<II", 4, align)
    # Two F32 [32] tensors (128 bytes each) + one Q1_0 PLE [128, 2] (36 bytes)
    p0 = bytes([t0_fill] * 128)
    p1 = bytes([t1_fill] * 128)
    pp = bytes([ple_fill] * 36)

    off0 = 0
    off1 = _align_up(len(p0), align)
    offp = _align_up(off1 + len(p1), align)

    hdr = bytearray(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, 3, 1))
    hdr.extend(kv)
    hdr.extend(_pack_str("blk.0.ffn_gate_exps.weight") + struct.pack("<IQIQ", 1, 32, t0_type, off0))
    hdr.extend(_pack_str("blk.0.ffn_down_exps.weight") + struct.pack("<IQIQ", 1, 32, 0, off1))
    hdr.extend(_pack_str("per_layer_token_embd.weight") + struct.pack("<IQQIQ", 2, 128, 2, 41, offp))
    hdr.extend(b"\x00" * (_align_up(len(hdr), align) - len(hdr)))

    with path.open("wb") as f:
        f.write(hdr)
        f.write(p0)
        f.write(b"\x00" * (off1 - len(p0)))
        f.write(p1)
        f.write(b"\x00" * (offp - (off1 + len(p1))))
        f.write(pp)


def test_manifold_and_mckp() -> None:
    torch.manual_seed(42)
    n_groups, n_opts = 120, 6
    # Realistic Qwen4 MoE tensor byte sizes (50 MiB .. 136 MiB per tensor)
    opt_mb = torch.tensor([50.0, 56.0, 66.0, 74.0, 98.0, 136.0])
    costs_gb = (opt_mb * (1024 * 1024) / 1e9).unsqueeze(0).expand(n_groups, n_opts).clone()
    costs_bytes = (costs_gb * 1e9).long()

    target_gb = 8.40
    alpha = torch.nn.Parameter(torch.randn(n_groups, n_opts))
    achieved = retraction(alpha, costs_gb, target_gb)
    assert abs(achieved - target_gb) < 1e-3, f"Retraction err: {achieved} vs {target_gb}"

    # Verify tangent projection makes grad orthogonal to budget normal
    opt = torch.optim.Adam([alpha], lr=0.2)
    loss = (torch.softmax(alpha, dim=-1) * torch.randn(n_groups, n_opts)).sum()
    loss.backward()
    project_gradient(alpha, costs_gb)
    n = budget_normal(alpha, costs_gb)
    dot = abs(float((alpha.grad.flatten() @ n.flatten()).item()))
    assert dot < 1e-4, f"Projected grad not orthogonal: dot={dot}"

    opt.step()
    cur = retraction(alpha, costs_gb, target_gb)
    assert abs(cur - target_gb) < 1e-3
    vector_transport(opt, alpha, costs_gb)
    m = opt.state[alpha]["exp_avg"]
    n2 = budget_normal(alpha, costs_gb)
    dot_m = abs(float((m.flatten() @ n2.flatten()).item()))
    assert dot_m < 1e-4, f"Transported moment not orthogonal: dot={dot_m}"

    # Verify exact MCKP feasibility & tight budget utilization
    budget_bytes = int(target_gb * 1e9)
    picks = mckp_solve(alpha.detach(), costs_bytes, budget_bytes)
    used = int(costs_bytes[torch.arange(n_groups), picks].sum().item())
    assert used <= budget_bytes, f"MCKP exceeded budget: {used} > {budget_bytes}"
    assert used >= budget_bytes - 100 * 1024 * 1024, f"MCKP underutilized budget: {used} vs {budget_bytes}"
    print(f"MANIFOLD_AND_MCKP_PASS (target={target_gb:.3f} GB, discrete={used/1e9:.3f} GB)")


def test_splice_rco() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        base = d / "base.gguf"
        ca = d / "cand_a.gguf"
        cb = d / "cand_b.gguf"
        ple = d / "ple.gguf"
        out = d / "out.gguf"

        _make_tiny_gguf(base, 0x11, 0x22, 0x33)
        _make_tiny_gguf(ca, 0xAA, 0xBB, 0xCC)
        _make_tiny_gguf(cb, 0xDD, 0xEE, 0xFF)
        _make_tiny_gguf(ple, 0x01, 0x02, 0x77)

        res = splice_rco_gguf(
            base_gguf=base,
            candidate_ggufs={"A": ca, "B": cb},
            tensor_assignment={"blk.0.ffn_gate_exps.weight": "A", "blk.0.ffn_down_exps.weight": "B"},
            out_gguf=out,
            ple_donor_gguf=ple,
        )
        assert res["n_tensors"] == 3
        lay = parse_gguf_layout(out)
        tmap = {t["name"]: t for t in lay["tensors"]}
        with out.open("rb") as f:
            f.seek(lay["data_start"] + tmap["blk.0.ffn_gate_exps.weight"]["offset"])
            assert f.read(128) == bytes([0xAA] * 128)
            f.seek(lay["data_start"] + tmap["blk.0.ffn_down_exps.weight"]["offset"])
            assert f.read(128) == bytes([0xEE] * 128)
            f.seek(lay["data_start"] + tmap["per_layer_token_embd.weight"]["offset"])
            assert f.read(36) == bytes([0x77] * 36)
    print("SPLICE_RCO_PASS")


def test_nonreentrant_checkpoint_multimb() -> None:
    """Regression test matching @verifier #113: use_reentrant=False checkpoint + try/finally wrapper + 3 micro-batches."""
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(7)

    class _FakeBank:
        labels = ["low", "high"]
        def __init__(self):
            self.w = {
                ("low", "g"): torch.randn(2, 4, 8, dtype=torch.bfloat16),
                ("high", "g"): torch.randn(2, 4, 8, dtype=torch.bfloat16),
                ("low", "u"): torch.randn(2, 4, 8, dtype=torch.bfloat16),
                ("high", "u"): torch.randn(2, 4, 8, dtype=torch.bfloat16),
                ("low", "d"): torch.randn(2, 8, 4, dtype=torch.bfloat16),
                ("high", "d"): torch.randn(2, 8, 4, dtype=torch.bfloat16),
            }
        def load_tensor_bf16(self, label, name, device):
            return self.w[(label, name)].to(device)

    class _FakeExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(2, 8, 8, dtype=torch.bfloat16), requires_grad=False)
            self.down_proj = nn.Parameter(torch.randn(2, 8, 4, dtype=torch.bfloat16), requires_grad=False)
        def forward(self, x):
            gu = torch.einsum("bh,eih->bei", x.bfloat16(), self.gate_up_proj)
            g, u = gu.chunk(2, dim=-1)
            h = F.silu(g) * u
            out = torch.einsum("bei,ehi->bh", h, self.down_proj)
            return out.float()

    from rco_gguf_qwen4 import _StreamedMoEWeightBlend

    bank = _FakeBank()
    exps = _FakeExperts()
    orig_g, orig_d = exps._parameters["gate_up_proj"], exps._parameters["down_proj"]
    alpha = nn.Parameter(torch.zeros(3, 2))
    state = {"probs": None}
    orig_fn = exps.forward

    def _wrapped(x):
        p = state["probs"]
        g_o, d_o = exps._parameters["gate_up_proj"], exps._parameters["down_proj"]
        wg = _StreamedMoEWeightBlend.apply(p[0], bank, "g", "cpu")
        wu = _StreamedMoEWeightBlend.apply(p[1], bank, "u", "cpu")
        wd = _StreamedMoEWeightBlend.apply(p[2], bank, "d", "cpu")
        del exps._parameters["gate_up_proj"]
        del exps._parameters["down_proj"]
        try:
            exps.gate_up_proj = torch.cat([wg, wu], dim=1)
            exps.down_proj = wd
            return orig_fn(x)
        finally:
            exps.__dict__.pop("gate_up_proj", None)
            exps.__dict__.pop("down_proj", None)
            exps._parameters["gate_up_proj"] = g_o
            exps._parameters["down_proj"] = d_o

    exps.forward = _wrapped
    exps.train()

    with torch.no_grad():
        gumbel = torch.randn_like(alpha)
        hard_p = F.one_hot(torch.tensor([0, 1, 0]), num_classes=2).float()

    for mb in range(3):
        soft_p = torch.softmax(alpha + 0.5 * gumbel, dim=-1)
        state["probs"] = hard_p.detach() - soft_p.detach() + soft_p
        x = torch.randn(4, 8)  # requires_grad=False just like input_ids!
        y = checkpoint(exps, x, use_reentrant=False)
        (y.pow(2).mean() / 3.0).backward()
        # Verify zero leaked attributes & exact original parameter restoration after every micro-batch
        assert "gate_up_proj" not in exps.__dict__ and exps._parameters["gate_up_proj"] is orig_g
        assert "down_proj" not in exps.__dict__ and exps._parameters["down_proj"] is orig_d

    assert alpha.grad is not None and float(alpha.grad.abs().sum().item()) > 0.0
    print(f"CHECKPOINT_MULTIMB_PASS (grad_norm={float(alpha.grad.norm().item()):.5f})")


def main() -> None:
    test_manifold_and_mckp()
    test_splice_rco()
    test_nonreentrant_checkpoint_multimb()
    print("ALL_RCO_LOCAL_TESTS_PASS")


if __name__ == "__main__":
    main()
