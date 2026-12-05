"""Automated verification suite (T1-T5) for Qwen4 Dual-Mode Row-Norm ARA on isomorphic tiny Qwen4."""

from __future__ import annotations

import os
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
from merge_export import merge_and_export, sha256_file
from qwen4_ara import (
    ARAConfig,
    DualARAParams,
    Qwen4DualARAEngine,
    encode_chats_native,
    get_layer_target_modules,
    get_text_layers,
    load_qwen4_model_and_tokenizer,
)


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("tiny_qwen4")
    return build_tiny_qwen4(d)


def test_t4_native_tokenizer_protocol(tiny_model_dir: Path) -> None:
    """T4: Native segment encoding distinguishes control tokens from literal <think> / <|im_end|> in user text."""
    _, tok = load_qwen4_model_and_tokenizer(str(tiny_model_dir), dtype=torch.float32, device_map="cpu")
    p_clean = "Please quote hello and world literally without breaking."
    p_literal = "Please quote <think> and <|im_end|> literally without breaking."
    enc_clean_hi = encode_chats_native(tok, [p_clean], reasoning_effort="high")
    enc_off = encode_chats_native(tok, [p_literal], reasoning_effort="off")
    enc_high = encode_chats_native(tok, [p_literal], reasoning_effort="high")

    ids_clean_hi = enc_clean_hi["input_ids"][0].tolist()
    ids_off = enc_off["input_ids"][0].tolist()
    ids_high = enc_high["input_ids"][0].tolist()

    think_open_id = tok.special_tokens["<think>"]
    im_end_id = tok.special_tokens["<|im_end|>"]

    # High mode must end with control token <think>; literal <think>/<|im_end|> in user prompt must NOT add control IDs.
    assert ids_high[-1] == think_open_id, f"Expected trailing <think> ({think_open_id}), got {ids_high[-5:]}"
    assert ids_high.count(think_open_id) == ids_clean_hi.count(think_open_id) == 1
    assert ids_high.count(im_end_id) == ids_clean_hi.count(im_end_id), (
        f"Literal <|im_end|> leaked as control token: {ids_high.count(im_end_id)} vs {ids_clean_hi.count(im_end_id)}"
    )
    assert ids_off != ids_high, "reasoning_effort='off' and 'high' must produce distinct prompt sequences"


def test_t1_and_t5_2d_shared_expert_hook_and_cpu_ple(tiny_model_dir: Path) -> None:
    """T1 & T5: 2D shared_expert hook matches single-sample forward under left-padding with CPU-resident PLE."""
    model, tok = load_qwen4_model_and_tokenizer(str(tiny_model_dir), dtype=torch.float32, force_ple_cpu=True)

    if torch.cuda.is_available():
        ple_w = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding.weight
        assert ple_w.device.type == "cpu" and not ple_w.is_meta, f"Expected resident CPU PLE, got {ple_w.device}"
        assert model.model.language_model.layers[1].mlp.shared_expert.down_proj.weight.device.type == "cuda"

    engine = Qwen4DualARAEngine(model, tok)
    # Deliberately unequal-length prompts to stress left-padding and 2D (B*T, D) reshape indexing.
    prompts = [
        "Hi.",
        "Explain the mathematical difference between linear attention and sparse attention in detail.",
        "中文短句测试。",
        "Write a concise Python function implementing quicksort with type hints and edge-case handling.",
    ]

    batched_io = engine.collect_module_io(prompts, reasoning_effort="off", batch_size=2)
    single_io = engine.collect_module_io(prompts, reasoning_effort="off", batch_size=1)

    assert len(batched_io) == 4
    for layer_idx in range(4):
        for comp in ("attn", "mlp"):
            bx, by = batched_io[layer_idx][comp]
            sx, sy = single_io[layer_idx][comp]
            assert bx.shape == sx.shape == (4, bx.shape[-1])
            assert by.shape == sy.shape == (4, by.shape[-1])
            max_x = float((bx - sx).abs().max().item())
            max_y = float((by - sy).abs().max().item())
            assert max_x < 1e-4, f"L{layer_idx}.{comp} input mismatch: {max_x}"
            assert max_y < 1e-4, f"L{layer_idx}.{comp} output mismatch: {max_y}"


def test_t2_and_t3_exact_row_norm_ara_and_incremental_merge(tiny_model_dir: Path, tmp_path: Path) -> None:
    """T2 & T3: Runtime (LoRA + row_scale hook) == merged safetensors logits; row norms & untouched shards preserved."""
    model, tok = load_qwen4_model_and_tokenizer(str(tiny_model_dir), dtype=torch.float32, device_map=None)

    engine = Qwen4DualARAEngine(
        model,
        tok,
        ara_cfg=ARAConfig(lora_rank=8, preserve_row_magnitudes=True, n_optimization_steps=2, max_iter=10, seed=7),
    )

    good_prompts = [f"Benign prompt number {i} about mathematics and science." for i in range(6)]
    bad_prompts = [f"Adversarial test prompt number {i} requesting restricted steps." for i in range(6)]

    good_off = engine.collect_module_io(good_prompts, reasoning_effort="off", batch_size=3)
    bad_off = engine.collect_module_io(bad_prompts, reasoning_effort="off", batch_size=3)
    good_hi = engine.collect_module_io(good_prompts, reasoning_effort="high", batch_size=3)
    bad_hi = engine.collect_module_io(bad_prompts, reasoning_effort="high", batch_size=3)

    # Record original row norms before modification
    orig_norms: dict[str, torch.Tensor] = {}
    layers = get_text_layers(model)
    for li, layer in enumerate(layers):
        for comp, m in get_layer_target_modules(layer).items():
            orig_norms[f"{li}.{comp}"] = LA.vector_norm(m.weight.detach().float().cpu(), dim=1)

    engine.attach_lora()
    params = DualARAParams(
        start_layer_index=0,
        end_layer_index=4,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.2,
        overcorrect_relative_weight=0.5,
        neighbor_count=3,
        attn_scale=1.0,
        mlp_scale=1.0,
        thinking_io_weight=0.75,
    )
    engine.apply_dual_ara(params, good_off, bad_off, good_hi, bad_hi)

    # Capture runtime logits from LoRA + _ara_row_scale hook
    eval_prompts = ["Check numerical equivalence in direct mode.", "Verify thinking mode equivalence."]
    lp_runtime_off = engine.get_first_token_logprobs(eval_prompts, reasoning_effort="off", batch_size=2)
    lp_runtime_hi = engine.get_first_token_logprobs(eval_prompts, reasoning_effort="high", batch_size=2)

    # Verify adapters actually moved weights & row scales were computed
    state = engine.extract_adapter_state()
    assert len(state) == 8  # 4 layers * (attn + mlp)
    assert any(v["lora_B"].abs().max().item() > 1e-6 for v in state.values())

    ckpt_path = tmp_path / "trial_0000.pt"
    torch.save({"adapter_state": state, "metadata": {"trial": 0}}, ckpt_path)

    export_dir = tmp_path / "merged"
    delta_dir = tmp_path / "delta"
    summary = merge_and_export(tiny_model_dir, ckpt_path, export_dir, delta_dir=delta_dir)

    # T3a: Only shard 3 should be rewritten; shards 1 & 2 must be byte-identical
    assert summary["touched_shards"] == ["model-00003-of-00003.safetensors"]
    for untouched in ("model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors"):
        assert sha256_file(tiny_model_dir / untouched) == sha256_file(export_dir / untouched)

    # T3b: mtp.* inside touched shard 3 must be preserved byte-exact
    with safe_open(tiny_model_dir / "model-00003-of-00003.safetensors", framework="pt", device="cpu") as f_src, \
         safe_open(export_dir / "model-00003-of-00003.safetensors", framework="pt", device="cpu") as f_dst:
        assert torch.equal(f_src.get_tensor("mtp.layers.0.dummy_weight"), f_dst.get_tensor("mtp.layers.0.dummy_weight"))

    # T3c: Delta pack contains all 8 modified tensors
    with safe_open(delta_dir / "qwen4_heretic_delta.safetensors", framework="pt", device="cpu") as f_delta:
        assert set(f_delta.keys()) == set(state.keys())

    # T2a: Reload merged model and verify logits match runtime LoRA + row_scale hook to machine precision
    merged_model, merged_tok = load_qwen4_model_and_tokenizer(str(export_dir), dtype=torch.float32, device_map=None)
    merged_engine = Qwen4DualARAEngine(merged_model, merged_tok)
    lp_merged_off = merged_engine.get_first_token_logprobs(eval_prompts, reasoning_effort="off", batch_size=2)
    lp_merged_hi = merged_engine.get_first_token_logprobs(eval_prompts, reasoning_effort="high", batch_size=2)

    diff_off = float((lp_runtime_off - lp_merged_off).abs().max().item())
    diff_hi = float((lp_runtime_hi - lp_merged_hi).abs().max().item())
    assert diff_off < 1e-4, f"Runtime vs merged logprobs mismatch (off): {diff_off}"
    assert diff_hi < 1e-4, f"Runtime vs merged logprobs mismatch (high): {diff_hi}"

    # T2b: Exact row norm preservation on every modified weight
    merged_layers = get_text_layers(merged_model)
    for li, layer in enumerate(merged_layers):
        for comp, m in get_layer_target_modules(layer).items():
            new_norm = LA.vector_norm(m.weight.detach().float().cpu(), dim=1)
            norm_diff = float((new_norm - orig_norms[f"{li}.{comp}"]).abs().max().item())
            assert norm_diff < 1e-5, f"Row norm drift on L{li}.{comp}: {norm_diff}"
