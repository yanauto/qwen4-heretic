#!/usr/bin/env python3
"""REAP expert pruner for Qwen4-35B-A3B-Heretic (in-place masking + physical BF16 & NVFP4 export).

Three modes:
1. In-memory logit-masking (`apply_reap_mask` / `clear_reap_mask`):
   Masks pruned expert router logits to -inf before softmax+top-k. Mathematically
   identical to physically slicing gate.weight / gate_up_proj / down_proj, allowing
   instant multi-ratio sweeps (k=192/160/128) on one loaded model with zero extra disk.
2. Physical BF16 safetensors export (`prune_bf16_safetensors`):
   Slices ONLY model.language_model.layers.{L}.mlp.{gate.weight, experts.gate_up_proj,
   experts.down_proj} along dim 0, hardlinks all untouched shards (PLE, Vision, etc.),
   preserves shared_expert, Vision, PLE, 1M context, and MTP byte-exact.
3. Physical ModelOpt NVFP4 safetensors export (`prune_nvfp4_safetensors`):
   Slices gate.weight and reindexes kept per-expert NVFP4 tensors
   (experts.{old_e}.* -> experts.{new_e}.*) directly from yanauto/Qwen4-35B-A3B-Heretic-NVFP4
   for SGLang/vLLM and Infernix (`qwen4_35b_a3b_nvfp4_dense8` + DFlash2) with zero re-quantization.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from reap_collect_qwen4 import select_kept_experts

BF16_EXPERT_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.(gate\.weight|experts\.gate_up_proj|experts\.down_proj)$"
)
NVFP4_GATE_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.gate\.weight$")
NVFP4_EXPERT_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)$"
)

DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def _get_text_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model.layers
    if hasattr(model, "language_model"):
        return model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError(f"Cannot locate decoder layers on {type(model).__name__}")


def _make_masked_router_forward(prune_mask_bool: torch.Tensor):
    def _forward(self: nn.Module, hidden_states: torch.Tensor):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        mask = prune_mask_bool.to(device=router_logits.device)
        # Masking pruned logits to -inf yields exact softmax renormalization over kept experts.
        masked_logits = router_logits.masked_fill(mask.unsqueeze(0), float("-inf"))
        router_probs = F.softmax(masked_logits, dtype=torch.float32, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        router_top_value = router_top_value.to(router_logits.dtype)
        return masked_logits, router_top_value, router_indices

    return _forward


def apply_reap_mask(model: nn.Module, kept_by_layer: dict[int, list[int]]) -> None:
    """Apply in-place router logit masking equivalent to physically pruning to kept_by_layer."""
    layers = _get_text_layers(model)
    for li, layer in enumerate(layers):
        gate = layer.mlp.gate
        if not hasattr(gate, "_reap_orig_forward"):
            gate._reap_orig_forward = gate.forward
        num_experts = int(gate.num_experts)
        kept = kept_by_layer[li]
        if len(kept) < int(gate.top_k):
            raise ValueError(f"Layer {li}: kept={len(kept)} < top_k={gate.top_k}")
        prune_mask = torch.ones(num_experts, dtype=torch.bool)
        prune_mask[kept] = False
        gate.forward = types.MethodType(_make_masked_router_forward(prune_mask), gate)


def clear_reap_mask(model: nn.Module) -> None:
    for layer in _get_text_layers(model):
        gate = layer.mlp.gate
        if hasattr(gate, "_reap_orig_forward"):
            gate.forward = gate._reap_orig_forward
            delattr(gate, "_reap_orig_forward")


def _link_or_copy(src: Path, dst: Path, hardlink: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _shard_byte_size(shard_path: Path) -> int:
    total = 0
    with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
        for k in fh.keys():
            sl = fh.get_slice(k)
            numel = 1
            for d in sl.get_shape():
                numel *= int(d)
            total += numel * DTYPE_BYTES.get(sl.get_dtype(), 2)
    return total


def _copy_non_weight_files(src: Path, dst: Path) -> None:
    for item in src.iterdir():
        if item.name.endswith(".safetensors") or item.name in ("model.safetensors.index.json", "edit_basis.safetensors"):
            continue
        if item.name.startswith(".cache"):
            continue
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def prune_bf16_safetensors(
    src_dir: str | Path,
    kept_by_layer: dict[int, list[int]],
    out_dir: str | Path,
    *,
    hardlink_unchanged: bool = True,
    mtp_mode: str = "keep",
    manifest_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Physically slice BF16 Qwen4 routed experts and router rows; hardlink untouched shards."""
    if mtp_mode not in ("keep", "drop"):
        raise ValueError(f"Unsupported mtp_mode={mtp_mode!r}; expected 'keep' or 'drop'")

    src = Path(src_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    orig_experts = int(tc["num_experts"])
    top_k = int(tc["num_experts_per_tok"])
    num_layers = int(tc["num_hidden_layers"])

    keep_counts = {len(kept_by_layer[li]) for li in range(num_layers)}
    if len(keep_counts) != 1:
        raise ValueError(f"Uniform keep count required across layers, got {sorted(keep_counts)}")
    keep = next(iter(keep_counts))
    if not (top_k <= keep < orig_experts):
        raise ValueError(f"keep={keep} must satisfy {top_k} <= keep < {orig_experts}")

    index_path = src / "model.safetensors.index.json"
    single_st = src / "model.safetensors"
    is_sharded = index_path.exists()
    if is_sharded:
        index = json.loads(index_path.read_text())
        wmap: dict[str, str] = dict(index["weight_map"])
    elif single_st.exists():
        with safe_open(str(single_st), framework="pt", device="cpu") as fh:
            wmap = {k: "model.safetensors" for k in fh.keys()}
        index = {"metadata": {}, "weight_map": wmap}
    else:
        raise FileNotFoundError(f"No safetensors found in {src}")

    _copy_non_weight_files(src, dst)

    dirty_shards = set()
    for k, shard in wmap.items():
        if BF16_EXPERT_RE.match(k) or (mtp_mode == "drop" and k.startswith("mtp.")):
            dirty_shards.add(shard)

    all_shards = sorted(set(wmap.values()))
    new_wmap: dict[str, str] = {}
    sliced_tensors = 0
    dropped_mtp = 0
    total_bytes = 0

    for shard in all_shards:
        src_s = src / shard
        dst_s = dst / shard
        if shard in dirty_shards:
            out_tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(src_s), framework="pt", device="cpu") as fh:
                meta = dict(fh.metadata() or {})
                for k in fh.keys():
                    if mtp_mode == "drop" and k.startswith("mtp."):
                        dropped_mtp += 1
                        continue
                    t = fh.get_tensor(k)
                    m = BF16_EXPERT_RE.match(k)
                    if m:
                        li = int(m.group(1))
                        if t.ndim < 1 or t.shape[0] != orig_experts:
                            raise ValueError(f"{k}: expected dim 0 == {orig_experts}, got {tuple(t.shape)}")
                        idx_t = torch.tensor(kept_by_layer[li], dtype=torch.long)
                        t = t.index_select(0, idx_t).contiguous()
                        sliced_tensors += 1
                    out_tensors[k] = t
                    new_wmap[k] = shard
            if dst_s.exists():
                dst_s.unlink()
            save_file(out_tensors, str(dst_s), metadata=meta or None)
            print(f"  [reap-prune] rewritten {shard} ({dst_s.stat().st_size / 1e9:.2f} GB)", flush=True)
        else:
            _link_or_copy(src_s, dst_s, hardlink=hardlink_unchanged)
            with safe_open(str(dst_s), framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    new_wmap[k] = shard
        total_bytes += _shard_byte_size(dst_s)

    if sliced_tensors != num_layers * 3:
        raise RuntimeError(f"Expected {num_layers * 3} sliced tensors (gate + gate_up + down), got {sliced_tensors}")

    tc["num_experts"] = keep
    if mtp_mode == "drop":
        tc.pop("mtp", None)
        tc["mtp_num_hidden_layers"] = 0
    (dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")

    if is_sharded:
        index["weight_map"] = new_wmap
        index.setdefault("metadata", {})["total_size"] = total_bytes
        (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

    manifest = {
        "format": "bf16",
        "source_dir": str(src),
        "orig_num_experts": orig_experts,
        "keep_num_experts": keep,
        "pruned_fraction": round(1.0 - keep / orig_experts, 4),
        "num_layers": num_layers,
        "sliced_tensors": sliced_tensors,
        "dropped_mtp_tensors": dropped_mtp,
        "mtp_mode": mtp_mode,
        "rewritten_shards": sorted(dirty_shards),
        "unchanged_shards_count": len(all_shards) - len(dirty_shards),
        "total_weight_bytes": total_bytes,
        "kept_experts": {str(li): kept_by_layer[li] for li in range(num_layers)},
        **(manifest_meta or {}),
    }
    (dst / "reap_pruning_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(
        f"[reap-prune] BF16 Done: {num_layers} layers x {keep}/{orig_experts} experts "
        f"({sliced_tensors} sliced, {len(dirty_shards)}/{len(all_shards)} shards rewritten, "
        f"{total_bytes / 1e9:.2f} GB) -> {dst}",
        flush=True,
    )
    return manifest


def prune_nvfp4_safetensors(
    src_dir: str | Path,
    kept_by_layer: dict[int, list[int]],
    out_dir: str | Path,
    *,
    hardlink_unchanged: bool = True,
    mtp_mode: str = "keep",
    manifest_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Slice and contiguously reindex ModelOpt NVFP4 Qwen4 per-expert weights for SGLang/Infernix."""
    src = Path(src_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    orig_experts = int(tc["num_experts"])
    top_k = int(tc["num_experts_per_tok"])
    num_layers = int(tc["num_hidden_layers"])
    keep = len(kept_by_layer[0])
    if not (top_k <= keep < orig_experts):
        raise ValueError(f"keep={keep} must satisfy {top_k} <= keep < {orig_experts}")

    old_to_new: list[dict[int, int]] = [
        {old_e: new_e for new_e, old_e in enumerate(kept_by_layer[li])} for li in range(num_layers)
    ]

    index = json.loads((src / "model.safetensors.index.json").read_text())
    wmap: dict[str, str] = dict(index["weight_map"])
    _copy_non_weight_files(src, dst)

    dirty_shards = {
        shard
        for k, shard in wmap.items()
        if NVFP4_GATE_RE.match(k) or NVFP4_EXPERT_RE.match(k) or (mtp_mode == "drop" and k.startswith("mtp."))
    }
    all_shards = sorted(set(wmap.values()))
    new_wmap: dict[str, str] = {}
    kept_expert_tensors = 0
    dropped_expert_tensors = 0
    dropped_mtp = 0
    sliced_gates = 0
    total_bytes = 0

    for shard in all_shards:
        src_s = src / shard
        dst_s = dst / shard
        if shard in dirty_shards:
            out_tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(src_s), framework="pt", device="cpu") as fh:
                meta = dict(fh.metadata() or {})
                for k in fh.keys():
                    if mtp_mode == "drop" and k.startswith("mtp."):
                        dropped_mtp += 1
                        continue
                    mg = NVFP4_GATE_RE.match(k)
                    if mg:
                        li = int(mg.group(1))
                        t = fh.get_tensor(k)
                        idx_t = torch.tensor(kept_by_layer[li], dtype=torch.long)
                        out_tensors[k] = t.index_select(0, idx_t).contiguous()
                        new_wmap[k] = shard
                        sliced_gates += 1
                        continue
                    me = NVFP4_EXPERT_RE.match(k)
                    if me:
                        li, old_e, suffix = int(me.group(1)), int(me.group(2)), me.group(3)
                        new_e = old_to_new[li].get(old_e)
                        if new_e is None:
                            dropped_expert_tensors += 1
                            continue
                        new_k = f"model.language_model.layers.{li}.mlp.experts.{new_e}.{suffix}"
                        out_tensors[new_k] = fh.get_tensor(k)
                        new_wmap[new_k] = shard
                        kept_expert_tensors += 1
                        continue
                    out_tensors[k] = fh.get_tensor(k)
                    new_wmap[k] = shard
            if dst_s.exists():
                dst_s.unlink()
            if out_tensors:
                save_file(out_tensors, str(dst_s), metadata=meta or None)
                total_bytes += _shard_byte_size(dst_s)
                print(f"  [reap-nvfp4] rewritten {shard} ({dst_s.stat().st_size / 1e9:.2f} GB)", flush=True)
        else:
            _link_or_copy(src_s, dst_s, hardlink=hardlink_unchanged)
            with safe_open(str(dst_s), framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    new_wmap[k] = shard
            total_bytes += _shard_byte_size(dst_s)

    if sliced_gates != num_layers:
        raise RuntimeError(f"Expected {num_layers} sliced gate weights, got {sliced_gates}")

    tc["num_experts"] = keep
    if mtp_mode == "drop":
        tc.pop("mtp", None)
        tc["mtp_num_hidden_layers"] = 0
    # Reindex per-expert entries in quantization_config.quantized_layers if present (ModelOpt metadata).
    qcfg = cfg.get("quantization_config")
    if isinstance(qcfg, dict) and isinstance(qcfg.get("quantized_layers"), dict):
        new_ql: dict[str, Any] = {}
        for qk, qv in qcfg["quantized_layers"].items():
            if mtp_mode == "drop" and qk.startswith("mtp."):
                continue
            me = NVFP4_EXPERT_RE.match(qk)
            if me:
                li, old_e, suffix = int(me.group(1)), int(me.group(2)), me.group(3)
                new_e = old_to_new[li].get(old_e)
                if new_e is not None:
                    new_ql[f"model.language_model.layers.{li}.mlp.experts.{new_e}.{suffix}"] = qv
            else:
                new_ql[qk] = qv
        qcfg["quantized_layers"] = new_ql

    (dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    index["weight_map"] = new_wmap
    index.setdefault("metadata", {})["total_size"] = total_bytes
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

    manifest = {
        "format": "modelopt_nvfp4",
        "source_dir": str(src),
        "orig_num_experts": orig_experts,
        "keep_num_experts": keep,
        "num_layers": num_layers,
        "sliced_gates": sliced_gates,
        "kept_expert_tensors": kept_expert_tensors,
        "dropped_expert_tensors": dropped_expert_tensors,
        "dropped_mtp_tensors": dropped_mtp,
        "mtp_mode": mtp_mode,
        "rewritten_shards": sorted(dirty_shards),
        "unchanged_shards_count": len(all_shards) - len(dirty_shards),
        "total_weight_bytes": total_bytes,
        "kept_experts": {str(li): kept_by_layer[li] for li in range(num_layers)},
        **(manifest_meta or {}),
    }
    (dst / "reap_pruning_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(
        f"[reap-nvfp4] Done: {num_layers} layers x {keep}/{orig_experts} experts "
        f"(kept={kept_expert_tensors}, dropped={dropped_expert_tensors}, dropped_mtp={dropped_mtp}, {total_bytes / 1e9:.2f} GB) -> {dst}",
        flush=True,
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Physically prune Qwen4-35B-A3B-Heretic experts from REAP stats.")
    ap.add_argument("--src", required=True, type=Path, help="Source HF checkpoint directory")
    ap.add_argument("--stats", required=True, type=Path, help="Path to reap_stats.pt")
    ap.add_argument("--keep", required=True, type=int, help="Number of routed experts to keep per layer (e.g. 192, 160, 128)")
    ap.add_argument("--out", required=True, type=Path, help="Output directory for pruned checkpoint")
    ap.add_argument("--criterion", default="reap", choices=["reap", "rsum", "freq", "wfreq"])
    ap.add_argument("--sources", default="", help="Comma-separated calibration sources (default: all)")
    ap.add_argument("--format", default="bf16", choices=["bf16", "nvfp4"])
    ap.add_argument("--mtp-mode", default="keep", choices=["keep", "drop"])
    ap.add_argument("--no-hardlink", action="store_true", help="Copy untouched shards instead of hardlinking")
    args = ap.parse_args()

    stats = torch.load(args.stats, map_location="cpu", weights_only=False)
    src_list = [s.strip() for s in args.sources.split(",") if s.strip()] or None
    kept = select_kept_experts(stats, keep=args.keep, criterion=args.criterion, sources=src_list)
    meta = {"criterion": args.criterion, "sources": src_list or list(stats["sources"])}

    if args.format == "bf16":
        prune_bf16_safetensors(
            args.src,
            kept,
            args.out,
            hardlink_unchanged=not args.no_hardlink,
            mtp_mode=args.mtp_mode,
            manifest_meta=meta,
        )
    else:
        prune_nvfp4_safetensors(
            args.src,
            kept,
            args.out,
            hardlink_unchanged=not args.no_hardlink,
            mtp_mode=args.mtp_mode,
            manifest_meta=meta,
        )


if __name__ == "__main__":
    main()
