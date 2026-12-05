"""Build a tiny multi-shard isomorphic Qwen4MoeForConditionalGeneration model for fast verification on Colab."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.configuration_qwen4_moe import (
    Qwen4MoeConfig,
    Qwen4MoeTextConfig,
    Qwen4MoeVisionConfig,
)
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration


def build_tiny_qwen4(out_dir: str | Path, tokenizer_source: str = "Qwen/Qwen4-35B-A3B") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)

    # Fetch only the lightweight tokenizer files (~5 MB) from Qwen/Qwen4-35B-A3B so tests exercise the REAL Qwen4Tokenizer!
    tok = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
    tok.save_pretrained(str(out))
    # Also copy encoding_qwen4.py / tokenization_qwen4.py if present in HF cache
    from huggingface_hub import hf_hub_download

    for fn in ("encoding_qwen4.py", "tokenization_qwen4.py", "tokenizer_config.json", "tiktoken.model"):
        hf_hub_download(tokenizer_source, filename=fn, local_dir=str(out))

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
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=256,
        make_ngram_vocab_size_divisible_by=64,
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
    cfg.save_pretrained(str(out))

    model = Qwen4MoeForConditionalGeneration(cfg).to(torch.float32)
    sd: dict[str, torch.Tensor] = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    # Inject a synthetic mtp.* tensor to verify byte-exact preservation in touched shards (just like real Qwen4-35B-A3B).
    sd["mtp.layers.0.dummy_weight"] = torch.randn(16, 16, dtype=torch.float32)

    # Split into 3 shards mimicking real Qwen4 layout:
    # - shard 1: PLE n-gram + routed experts (100% untouched by attn+shared_expert ARA)
    # - shard 2: visual.* + embed/lm_head (untouched)
    # - shard 3: attn out_proj + shared_expert + hyper_connections + mtp.* (touched!)
    shard1, shard2, shard3 = {}, {}, {}
    for k, v in sd.items():
        if "ngram_embedding" in k or ".mlp.experts." in k:
            shard1[k] = v
        elif "model.visual" in k or "embed_tokens" in k or "lm_head" in k:
            shard2[k] = v
        else:
            shard3[k] = v

    shards = {
        "model-00001-of-00003.safetensors": shard1,
        "model-00002-of-00003.safetensors": shard2,
        "model-00003-of-00003.safetensors": shard3,
    }
    weight_map: dict[str, str] = {}
    total_size = 0
    for sname, tensors in shards.items():
        save_file(tensors, str(out / sname), metadata={"format": "pt"})
        for k, v in tensors.items():
            weight_map[k] = sname
            total_size += v.numel() * v.element_size()

    index: dict[str, Any] = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    print(f"[tiny-qwen4] Built isomorphic 3-shard model at {out} ({len(sd)} tensors, {total_size / 1e6:.2f} MB)")
    return out


if __name__ == "__main__":
    dest = sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny-qwen4"
    build_tiny_qwen4(dest)
