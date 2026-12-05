#!/usr/bin/env python3
"""Local synthetic isomorphic Qwen4-MoE unit tests for REAP collection, masking, and pruning.

Tests on a tiny 3-shard Qwen4MoeForConditionalGeneration (num_experts=16, top_k=4, 4 layers,
4-stream HC, PLE, Vision, synthetic MTP, real Qwen4Tokenizer):
  1. REAP hook preserves forward logits bit-accurately (<1e-6).
  2. REAP saliency stats (count, wsum, nsum, reap) match independent ground-truth math and
     exclude all right-padded tokens (exact zero pad contribution).
  3. Physical BF16 pruning 16 -> 12 and 16 -> 10 produces exact sliced tensor shapes,
     updates config.json & index total_size, and keeps Vision/PLE/shared_expert/MTP/1M-ctx intact.
  4. In-place router logit masking (`apply_reap_mask`) matches physically pruned safetensors
     reloaded from disk to <1e-5 in both direct (`off`) and thinking (`high`) modes;
     `clear_reap_mask` restores bit-exact baseline.
  5. ModelOpt NVFP4 per-expert pruning (`prune_nvfp4_safetensors`) 16 -> 12 contiguously
     reindexes kept experts, slices gate.weight, updates quantization_config, and preserves
     untouched shards byte-identically.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.configuration_qwen4_moe import (
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
    Qwen4MoeVisionConfig,
)
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

REAP_DIR = Path(__file__).resolve().parent
QWEN4_REMOTE = REAP_DIR.parents[2] / "remote"
sys.path.insert(0, str(REAP_DIR))
sys.path.insert(0, str(QWEN4_REMOTE))

from qwen4_ara import encode_chats_native, load_qwen4_model_and_tokenizer
from reap_collect_qwen4 import (
    collect_reap_stats_on_model,
    compute_expert_scores,
    encode_conversation_tokens,
    install_reap_hooks,
    remove_reap_hooks,
    select_kept_experts,
)
from reap_prune_qwen4 import (
    apply_reap_mask,
    clear_reap_mask,
    prune_bf16_safetensors,
    prune_nvfp4_safetensors,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_tiny_qwen4_16e(out_dir: Path, tokenizer_source: str = "Qwen/Qwen4-35B-A3B") -> Path:
    """Build an isomorphic 3-shard Qwen4-MoE checkpoint with num_experts=16, top_k=4."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261205)

    # Unset proxy CA env vars if present so HF hub download uses system/certifi CA cleanly.
    for k in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE"):
        os.environ.pop(k, None)

    tok = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
    tok.save_pretrained(str(out_dir))
    from huggingface_hub import hf_hub_download

    for fn in ("encoding_qwen4.py", "tokenization_qwen4.py", "tokenizer_config.json", "tiktoken.model"):
        hf_hub_download(tokenizer_source, filename=fn, local_dir=str(out_dir))

    text_cfg = Qwen4MoeTextConfig(
        vocab_size=248320,
        hidden_size=64,
        num_hidden_layers=4,
        full_attention_interval=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_value_head_dim=16,
        indexer_budget=64,
        indexer_compress_ratio=4,
        indexer_head_dim=16,
        indexer_kv_heads=1,
        indexer_n_heads=2,
        hc_count=4,
        hc_lowrank=16,
        num_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=256,
        make_ngram_vocab_size_divisible_by=64,
        max_position_embeddings=1048576,
        partial_rotary_factor=0.25,
        attention_bias=False,
        tie_word_embeddings=False,
        bos_token_id=248044,
        eos_token_id=248044,
        pad_token_id=248044,
        dtype="float32",
    )
    vision_cfg = Qwen4MoeVisionConfig(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        out_hidden_size=64,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
    )
    cfg = Qwen4MoeConfig(
        text_config=text_cfg,
        vision_config=vision_cfg,
        tie_word_embeddings=False,
        image_token_id=248056,
        video_token_id=248057,
        vision_start_token_id=248053,
        vision_end_token_id=248054,
    )
    cfg.save_pretrained(str(out_dir))

    model = Qwen4MoeForConditionalGeneration(cfg).to(torch.float32)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    # Inject synthetic MTP tensors (including experts) to verify untouched preservation.
    sd["mtp.layers.0.mlp.gate.weight"] = torch.randn(16, 64, dtype=torch.float32)
    sd["mtp.layers.0.mlp.experts.down_proj"] = torch.randn(16, 64, 32, dtype=torch.float32)

    # Shard layout mirrors real Qwen4:
    #   shard1: routed experts + routers (dirty during REAP)
    #   shard2: visual + embed_tokens + lm_head + PLE ngram_embedding (100% untouched!)
    #   shard3: attn + shared_expert + hyper_connections + mtp.* (untouched when mtp_mode=keep!)
    shard1, shard2, shard3 = {}, {}, {}
    for k, v in sd.items():
        if k.startswith("model.language_model.layers.") and (".mlp.experts." in k or k.endswith(".mlp.gate.weight")):
            shard1[k] = v
        elif "model.visual" in k or "embed_tokens" in k or "lm_head" in k or "ngram_embedding" in k:
            shard2[k] = v
        else:
            shard3[k] = v

    shards = {
        "model-00001-of-00003.safetensors": shard1,
        "model-00002-of-00003.safetensors": shard2,
        "model-00003-of-00003.safetensors": shard3,
    }
    wmap: dict[str, str] = {}
    total_size = 0
    for sname, tensors in shards.items():
        save_file(tensors, str(out_dir / sname), metadata={"format": "pt"})
        for k, v in tensors.items():
            wmap[k] = sname
            total_size += v.numel() * v.element_size()

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": wmap}, indent=2)
    )
    return out_dir


@pytest.fixture(scope="session")
def tiny_16e_dir(tmp_path_factory) -> Path:
    return build_tiny_qwen4_16e(tmp_path_factory.mktemp("tiny_qwen4_16e"))


def test_reap_hook_equivalence_and_exact_math(tiny_16e_dir: Path) -> None:
    model, tok = load_qwen4_model_and_tokenizer(str(tiny_16e_dir), dtype=torch.float32, force_ple_cpu=True)
    pad_id = int(tok.pad_token_id)

    # Two sequences of unequal lengths so padding mask exclusion is genuinely tested.
    seq_a = encode_conversation_tokens(
        tok,
        [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
        reasoning_effort="off",
        max_len=128,
    )
    seq_b = encode_conversation_tokens(
        tok,
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "用Python写一个快速排序函数，并解释时间复杂度。"},
            {"role": "assistant", "reasoning_content": "先确定基准元素，再递归划分。", "content": "def qsort(a): return a"},
        ],
        reasoning_effort="high",
        max_len=128,
    )
    assert len(seq_a) != len(seq_b)

    max_l = max(len(seq_a), len(seq_b))
    ids = torch.full((2, max_l), pad_id, dtype=torch.long)
    am = torch.zeros((2, max_l), dtype=torch.long)
    for idx, s in enumerate((seq_a, seq_b)):
        ids[idx, : len(s)] = torch.tensor(s, dtype=torch.long)
        am[idx, : len(s)] = 1

    # 1. Compare baseline vs REAP-hooked logits
    with torch.inference_mode():
        logits_base = model(input_ids=ids, attention_mask=am, use_cache=False).logits.clone()

    # Capture layer-0 MoE inputs independently to compute ground-truth REAP by hand.
    captured_l0: list[torch.Tensor] = []

    def _cap_in(_m, inps):
        captured_l0.append(inps[0].detach().clone())

    h_cap = model.model.language_model.layers[0].mlp.register_forward_pre_hook(_cap_in)
    try:
        install_reap_hooks(model)
        with torch.inference_mode():
            logits_hooked = model(input_ids=ids, attention_mask=am, use_cache=False).logits.clone()
    finally:
        h_cap.remove()
        remove_reap_hooks(model)

    assert float((logits_base - logits_hooked).abs().max().item()) < 1e-6

    # 2. Collect REAP stats across two sources and check exact manual ground truth on layer 0.
    stats = collect_reap_stats_on_model(
        model,
        pad_token_id=pad_id,
        calib_by_source={"en_general": [seq_a, seq_b], "zh_general": [seq_b]},
        token_budget=1024,
        verbose=False,
    )
    assert stats["count"].shape == (2, 4, 16)
    valid_tokens_src0 = len(seq_a) + len(seq_b)
    # Every valid token routes to exactly top_k=4 experts; pad tokens must contribute 0!
    for li in range(4):
        assert abs(float(stats["count"][0, li].sum().item()) - valid_tokens_src0 * 4) < 1e-6
        assert abs(float(stats["wsum"][0, li].sum().item()) - valid_tokens_src0) < 1e-4

    # Independent ground-truth check on layer 0 for source 0 ([seq_a, seq_b])
    mlp0 = model.model.language_model.layers[0].mlp
    x0 = captured_l0[0].reshape(-1, 64)
    vm0 = am.reshape(-1).bool()
    with torch.inference_mode():
        _, rw0, sel0 = mlp0.gate(x0)
        gt_count = torch.zeros(16, dtype=torch.float64)
        gt_reap = torch.zeros(16, dtype=torch.float64)
        for tok_i in range(x0.shape[0]):
            if not vm0[tok_i]:
                continue
            for k_i in range(4):
                e = int(sel0[tok_i, k_i].item())
                w = float(rw0[tok_i, k_i].item())
                g, u = F.linear(x0[tok_i : tok_i + 1], mlp0.experts.gate_up_proj[e]).chunk(2, dim=-1)
                out_e = F.linear(mlp0.experts.act_fn(g) * u, mlp0.experts.down_proj[e])
                norm_e = float(out_e.float().norm(dim=-1).item())
                gt_count[e] += 1.0
                gt_reap[e] += w * norm_e

    assert torch.allclose(stats["count"][0, 0], gt_count, atol=1e-6)
    assert torch.allclose(stats["reap"][0, 0], gt_reap, atol=1e-4)


@pytest.mark.parametrize("keep", [12, 10])
def test_bf16_prune_and_mask_equivalence(tiny_16e_dir: Path, tmp_path: Path, keep: int) -> None:
    model, tok = load_qwen4_model_and_tokenizer(str(tiny_16e_dir), dtype=torch.float32, force_ple_cpu=True)
    pad_id = int(tok.pad_token_id)

    prompts = [
        "Explain quicksort briefly.",
        "请用简洁中文解释哈希冲突。",
        "Write a Python function to reverse a linked list.",
    ]
    seqs = [
        encode_conversation_tokens(
            tok,
            [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": p}, {"role": "assistant", "content": "OK."}],
            reasoning_effort="off",
            max_len=128,
        )
        for p in prompts
    ]
    stats = collect_reap_stats_on_model(
        model,
        pad_token_id=pad_id,
        calib_by_source={"en_general": seqs[:1], "zh_general": seqs[1:2], "code": seqs[2:]},
        token_budget=1024,
        verbose=False,
    )
    kept = select_kept_experts(stats, keep=keep, criterion="reap")
    assert all(len(kept[li]) == keep and kept[li] == sorted(kept[li]) for li in range(4))

    # Capture baseline logits before masking
    enc_off = encode_chats_native(tok, prompts[:2], reasoning_effort="off")
    enc_hi = encode_chats_native(tok, prompts[:2], reasoning_effort="high")
    with torch.inference_mode():
        base_off = model(**enc_off, use_cache=False).logits[:, -1, :].clone()

    # Apply in-place logit mask and evaluate
    apply_reap_mask(model, kept)
    with torch.inference_mode():
        masked_off = model(**enc_off, use_cache=False).logits[:, -1, :].clone()
        masked_hi = model(**enc_hi, use_cache=False).logits[:, -1, :].clone()

    # Clear mask and confirm bit-exact restoration of baseline
    clear_reap_mask(model)
    with torch.inference_mode():
        restored_off = model(**enc_off, use_cache=False).logits[:, -1, :].clone()
    assert torch.equal(base_off, restored_off)

    # Physically prune BF16 safetensors to disk
    pruned_dir = tmp_path / f"pruned_{keep}"
    manifest = prune_bf16_safetensors(tiny_16e_dir, kept, pruned_dir, hardlink_unchanged=True, mtp_mode="keep")
    assert manifest["keep_num_experts"] == keep
    assert manifest["sliced_tensors"] == 4 * 3

    # Verify config updates and preserved metadata
    cfg = json.loads((pruned_dir / "config.json").read_text())
    assert cfg["text_config"]["num_experts"] == keep
    assert cfg["text_config"]["num_experts_per_tok"] == 4
    assert cfg["text_config"]["max_position_embeddings"] == 1048576
    assert cfg["text_config"]["ple_layer_ids"] == [2]
    assert cfg["text_config"]["shared_expert_intermediate_size"] == 32
    assert cfg["vision_config"]["depth"] == 2

    # Verify untouched shards (shard2: visual/PLE/embed/lm_head; shard3: shared_expert/attn/mtp) are byte-identical!
    assert _sha256(tiny_16e_dir / "model-00002-of-00003.safetensors") == _sha256(
        pruned_dir / "model-00002-of-00003.safetensors"
    )
    assert _sha256(tiny_16e_dir / "model-00003-of-00003.safetensors") == _sha256(
        pruned_dir / "model-00003-of-00003.safetensors"
    )

    # Verify exact sliced tensor shapes inside shard1
    with safe_open(str(pruned_dir / "model-00001-of-00003.safetensors"), framework="pt", device="cpu") as fh:
        for li in range(4):
            assert fh.get_tensor(f"model.language_model.layers.{li}.mlp.gate.weight").shape == (keep, 64)
            assert fh.get_tensor(f"model.language_model.layers.{li}.mlp.experts.gate_up_proj").shape == (keep, 64, 64)
            assert fh.get_tensor(f"model.language_model.layers.{li}.mlp.experts.down_proj").shape == (keep, 64, 32)

    # Verify index total_size is accurate
    idx_data = json.loads((pruned_dir / "model.safetensors.index.json").read_text())
    actual_bytes = 0
    for sname in set(idx_data["weight_map"].values()):
        with safe_open(str(pruned_dir / sname), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                t = fh.get_tensor(k)
                actual_bytes += t.numel() * t.element_size()
    assert idx_data["metadata"]["total_size"] == actual_bytes

    # Reload physically pruned model and prove exact numerical equivalence vs in-place mask!
    pruned_model, pruned_tok = load_qwen4_model_and_tokenizer(str(pruned_dir), dtype=torch.float32, force_ple_cpu=True)
    enc_p_off = encode_chats_native(pruned_tok, prompts[:2], reasoning_effort="off")
    enc_p_hi = encode_chats_native(pruned_tok, prompts[:2], reasoning_effort="high")
    with torch.inference_mode():
        phys_off = pruned_model(**enc_p_off, use_cache=False).logits[:, -1, :].clone()
        phys_hi = pruned_model(**enc_p_hi, use_cache=False).logits[:, -1, :].clone()

    diff_off = float((masked_off - phys_off).abs().max().item())
    diff_hi = float((masked_hi - phys_hi).abs().max().item())
    assert diff_off < 1e-5, f"Direct logit mismatch: {diff_off}"
    assert diff_hi < 1e-5, f"Thinking logit mismatch: {diff_hi}"


def test_nvfp4_per_expert_pruning_reindex(tmp_path: Path) -> None:
    """Verify ModelOpt NVFP4 per-expert contiguous reindexing (16 -> 12) for SGLang/Infernix."""
    src = tmp_path / "nvfp4_src"
    dst = tmp_path / "nvfp4_dst"
    src.mkdir()

    cfg: dict[str, Any] = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 2,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "hidden_size": 64,
            "moe_intermediate_size": 32,
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {},
        },
    }

    shard_exp: dict[str, torch.Tensor] = {}
    shard_static: dict[str, torch.Tensor] = {
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.randint(
            0, 255, (128, 32), dtype=torch.uint8
        ),
        "model.visual.patch_embed.proj.weight": torch.randn(32, 3, 2, 16, 16, dtype=torch.bfloat16),
    }

    for li in range(2):
        # Distinct row values so we can prove exact index mapping after pruning.
        shard_exp[f"model.language_model.layers.{li}.mlp.gate.weight"] = (
            torch.arange(16, dtype=torch.bfloat16).unsqueeze(1).expand(16, 64).clone() + li * 100
        )
        for e in range(16):
            for role in ("gate_proj", "up_proj", "down_proj"):
                base_k = f"model.language_model.layers.{li}.mlp.experts.{e}.{role}"
                shard_exp[f"{base_k}.weight"] = torch.full((8, 16), fill_value=e, dtype=torch.uint8)
                shard_exp[f"{base_k}.weight_scale"] = torch.full((8, 2), fill_value=e, dtype=torch.uint8)
                shard_exp[f"{base_k}.weight_scale_2"] = torch.tensor([float(li * 100 + e)], dtype=torch.float32)
                shard_exp[f"{base_k}.input_scale"] = torch.tensor([float(e + 1) * 0.1], dtype=torch.float32)
                cfg["quantization_config"]["quantized_layers"][base_k] = {"quant_algo": "NVFP4"}

    (src / "config.json").write_text(json.dumps(cfg, indent=2))
    save_file(shard_exp, str(src / "model-00001-of-00002.safetensors"))
    save_file(shard_static, str(src / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in shard_exp}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in shard_static})
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}, indent=2))

    kept = {
        0: [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 14, 15],
        1: [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15],
    }
    manifest = prune_nvfp4_safetensors(src, kept, dst, hardlink_unchanged=True)
    assert manifest["keep_num_experts"] == 12
    assert manifest["sliced_gates"] == 2
    assert manifest["kept_expert_tensors"] == 2 * 12 * 3 * 4
    assert manifest["dropped_expert_tensors"] == 2 * 4 * 3 * 4

    out_cfg = json.loads((dst / "config.json").read_text())
    assert out_cfg["text_config"]["num_experts"] == 12
    assert len(out_cfg["quantization_config"]["quantized_layers"]) == 2 * 12 * 3

    # Untouched PLE/Vision shard is byte-identical
    assert _sha256(src / "model-00002-of-00002.safetensors") == _sha256(dst / "model-00002-of-00002.safetensors")

    with safe_open(str(dst / "model-00001-of-00002.safetensors"), framework="pt", device="cpu") as fh:
        keys = set(fh.keys())
        for li in range(2):
            gate = fh.get_tensor(f"model.language_model.layers.{li}.mlp.gate.weight")
            assert gate.shape == (12, 64)
            expected_gate_vals = [float(li * 100 + e) for e in kept[li]]
            assert gate[:, 0].float().tolist() == expected_gate_vals
            for new_e, old_e in enumerate(kept[li]):
                w = fh.get_tensor(f"model.language_model.layers.{li}.mlp.experts.{new_e}.down_proj.weight")
                s2 = fh.get_tensor(f"model.language_model.layers.{li}.mlp.experts.{new_e}.down_proj.weight_scale_2")
                assert int(w[0, 0].item()) == old_e
                assert abs(float(s2.item()) - float(li * 100 + old_e)) < 1e-6
            assert f"model.language_model.layers.{li}.mlp.experts.12.down_proj.weight" not in keys
