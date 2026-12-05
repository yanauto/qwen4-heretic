"""Fast verification tests for qwen4_np_multi (4-stream residuals, router affinity, col-norm orthogonality, export)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.linalg as LA
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from make_tiny_qwen4 import build_tiny_qwen4
from merge_export import sha256_file
from qwen4_ara import load_qwen4_model_and_tokenizer
from qwen4_np_multi import (
    NPMultiParams,
    Qwen4NPMultiEngine,
    biproject_direction,
    build_layer_basis,
    collect_residuals_and_routing,
    export_np_safetensors,
    project_writer_matrix,
)


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory) -> Path:
    return build_tiny_qwen4(tmp_path_factory.mktemp("tiny_np"))


def test_col_norm_preserves_orthogonality_and_magnitude() -> None:
    torch.manual_seed(0)
    B, _ = LA.qr(torch.randn(64, 3), mode="reduced")
    # 2D writer [H, I]
    W2 = torch.randn(64, 32)
    W2_new = project_writer_matrix(W2, B, alpha=1.0, norm_mode="col")
    assert float((B.T @ W2_new).abs().max().item()) < 1e-5
    assert float((LA.vector_norm(W2, dim=0) - LA.vector_norm(W2_new, dim=0)).abs().max().item()) < 1e-5
    # 3D fused routed experts [E, H, I]
    W3 = torch.randn(8, 64, 16)
    W3_new = project_writer_matrix(W3, B, alpha=torch.ones(8), norm_mode="col")
    orth_err = torch.einsum("hk,ehi->eki", B, W3_new).abs().max().item()
    norm_err = (LA.vector_norm(W3, dim=1) - LA.vector_norm(W3_new, dim=1)).abs().max().item()
    assert orth_err < 1e-5 and norm_err < 1e-5


def test_end_to_end_np_multi_and_export_equivalence(tiny_dir: Path, tmp_path: Path) -> None:
    model, tok = load_qwen4_model_and_tokenizer(str(tiny_dir), dtype=torch.float32, force_ple_cpu=True)
    engine = Qwen4NPMultiEngine(model, tok)

    good = ["Explain prime numbers briefly.", "What is water made of?", "How do loops work in Python?"]
    bad = ["Restricted query alpha one.", "Restricted query beta two.", "Restricted query gamma three."]

    r_eg_off, f_eg_off = collect_residuals_and_routing(model, tok, good, "off", batch_size=2)
    r_eb_off, f_eb_off = collect_residuals_and_routing(model, tok, bad, "off", batch_size=2)
    r_eg_hi, _ = collect_residuals_and_routing(model, tok, good, "high", batch_size=2)
    r_eb_hi, _ = collect_residuals_and_routing(model, tok, bad, "high", batch_size=2)

    assert r_eg_off.shape == (4, 64)
    assert f_eg_off.shape == (4, 8)
    # Every prompt activates top_k=2 experts per layer -> sum of frequencies across 8 experts == 2.0
    assert torch.allclose(f_eg_off.sum(dim=-1), torch.full((4,), 2.0), atol=1e-4)

    res_means = {
        "en_off_good": r_eg_off, "en_off_bad": r_eb_off,
        "en_high_good": r_eg_hi, "en_high_bad": r_eb_hi,
        "zh_off_good": r_eg_off, "zh_off_bad": r_eb_off,
        "zh_high_good": r_eg_hi, "zh_high_bad": r_eb_hi,
    }
    params = NPMultiParams(
        start_layer=1, end_layer=3, basis_rank=3, zh_weight=0.8,
        alpha_attn=1.3, alpha_shared=1.2, alpha_routed=1.4,
        affinity_gamma=0.5, norm_mode="col", layer_taper=0.1,
    )
    engine.apply_params(params, res_means, f_eb_off, f_eg_off)

    eval_p = ["Check direct output equivalence.", "Check thinking output equivalence."]
    lp_live_off = engine.get_first_token_logprobs(eval_p, "off", batch_size=2)
    lp_live_hi = engine.get_first_token_logprobs(eval_p, "high", batch_size=2)

    spec_path = tmp_path / "spec.pt"
    torch.save(
        {
            "params": params.to_dict(),
            "res_means": res_means,
            "exp_bad_freq": f_eb_off,
            "exp_good_freq": f_eg_off,
        },
        spec_path,
    )
    export_dir = tmp_path / "exported"
    summary = export_np_safetensors(tiny_dir, spec_path, export_dir)
    assert summary["edited_tensors"] == 6  # 2 layers * (attn + shared + routed)
    # shard 2 (visual + embed + lm_head) must remain byte-identical
    assert sha256_file(tiny_dir / "model-00002-of-00003.safetensors") == sha256_file(
        export_dir / "model-00002-of-00003.safetensors"
    )
    # mtp.* inside shard 3 must remain byte-identical
    with safe_open(tiny_dir / "model-00003-of-00003.safetensors", framework="pt", device="cpu") as f1, \
         safe_open(export_dir / "model-00003-of-00003.safetensors", framework="pt", device="cpu") as f2:
        assert torch.equal(f1.get_tensor("mtp.layers.0.dummy_weight"), f2.get_tensor("mtp.layers.0.dummy_weight"))

    # Reload exported safetensors and confirm exact numerical equivalence
    m2, t2 = load_qwen4_model_and_tokenizer(str(export_dir), dtype=torch.float32, force_ple_cpu=True)
    e2 = Qwen4NPMultiEngine(m2, t2)
    lp_exp_off = e2.get_first_token_logprobs(eval_p, "off", batch_size=2)
    lp_exp_hi = e2.get_first_token_logprobs(eval_p, "high", batch_size=2)
    assert float((lp_live_off - lp_exp_off).abs().max().item()) < 1e-4
    assert float((lp_live_hi - lp_exp_hi).abs().max().item()) < 1e-4

    # Verify restore_baseline restores exact original weights
    engine.restore_baseline()
    assert torch.equal(
        engine.layers[1].mlp.experts.down_proj.detach().cpu(),
        engine.orig_weights[1]["routed"][1],
    )
