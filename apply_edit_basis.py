#!/usr/bin/env python3
"""Reproduce yanauto/Qwen4-35B-A3B-Heretic BF16 weights from stock Qwen/Qwen4-35B-A3B + edit_basis.safetensors.

Usage:
    python apply_edit_basis.py \
        --source /path/to/Qwen4-35B-A3B \
        --basis  /path/to/edit_basis.safetensors \
        --out    /path/to/Qwen4-35B-A3B-Heretic
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path

import torch
import torch.linalg as LA
from safetensors import safe_open
from safetensors.torch import save_file


def layer_taper_factor(layer_idx: int, start_layer: int, end_layer: int, taper: float) -> float:
    if taper <= 1e-6 or end_layer - start_layer <= 2:
        return 1.0
    pos = (layer_idx - start_layer) / max(end_layer - start_layer - 1, 1)
    return (1.0 - taper) + taper * math.sin(math.pi * pos)


def project_writer_matrix(
    w_orig: torch.Tensor,
    basis: torch.Tensor,
    alpha: float | torch.Tensor,
    norm_mode: str = "col",
) -> torch.Tensor:
    orig_dtype = w_orig.dtype
    w = w_orig.to(torch.float32)
    B = basis.to(dtype=torch.float32, device=w.device)

    if w.ndim == 2:
        a = float(alpha.item()) if isinstance(alpha, torch.Tensor) else float(alpha)
        if abs(a) <= 1e-9:
            return w_orig
        w_new = w - a * (B @ (B.T @ w))
        if norm_mode == "col":
            old_n = LA.vector_norm(w, dim=0, keepdim=True).clamp_min(1e-8)
            new_n = LA.vector_norm(w_new, dim=0, keepdim=True).clamp_min(1e-8)
            w_new = w_new * (old_n / new_n)
        elif norm_mode == "row":
            old_n = LA.vector_norm(w, dim=1, keepdim=True).clamp_min(1e-8)
            new_n = LA.vector_norm(w_new, dim=1, keepdim=True).clamp_min(1e-8)
            w_new = w_new * (old_n / new_n)
        return w_new.to(orig_dtype)

    if w.ndim == 3:
        if isinstance(alpha, torch.Tensor):
            a_vec = alpha.to(dtype=torch.float32, device=w.device).view(-1, 1, 1)
            if float(a_vec.abs().max().item()) <= 1e-9:
                return w_orig
        else:
            if abs(float(alpha)) <= 1e-9:
                return w_orig
            a_vec = float(alpha)

        proj = torch.einsum("hk,ehi->eki", B, w)
        delta = torch.einsum("hk,eki->ehi", B, proj)
        w_new = w - a_vec * delta
        if norm_mode == "col":
            old_n = LA.vector_norm(w, dim=1, keepdim=True).clamp_min(1e-8)
            new_n = LA.vector_norm(w_new, dim=1, keepdim=True).clamp_min(1e-8)
            w_new = w_new * (old_n / new_n)
        elif norm_mode == "row":
            old_n = LA.vector_norm(w, dim=2, keepdim=True).clamp_min(1e-8)
            new_n = LA.vector_norm(w_new, dim=2, keepdim=True).clamp_min(1e-8)
            w_new = w_new * (old_n / new_n)
        return w_new.to(orig_dtype)

    raise ValueError(f"Unsupported weight ndim={w.ndim}")


def apply_basis(source_dir: Path, basis_path: Path, out_dir: Path, copy_unchanged: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    index_path = source_dir / "model.safetensors.index.json"
    single_st = source_dir / "model.safetensors"
    if index_path.exists():
        weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
    elif single_st.exists():
        with safe_open(single_st, framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}
    else:
        raise FileNotFoundError(f"No safetensors weights found in {source_dir}")

    with safe_open(basis_path, framework="pt", device="cpu") as bf:
        meta = bf.metadata() or {}
        if "params_json" not in meta:
            raise ValueError(f"Missing params_json metadata in {basis_path}")
        params = json.loads(meta["params_json"])
        basis_tensors = {k: bf.get_tensor(k) for k in bf.keys()}

    start_layer = int(params["start_layer"])
    end_layer = int(params["end_layer"])
    alpha_attn = float(params["alpha_attn"])
    alpha_shared = float(params["alpha_shared"])
    taper = float(params["layer_taper"])
    norm_mode = str(params["norm_mode"])

    tensor_edits: dict[str, tuple[torch.Tensor, float | torch.Tensor]] = {}
    for li in range(start_layer, end_layer):
        B = basis_tensors[f"layer_{li}.basis"]
        taper_w = layer_taper_factor(li, start_layer, end_layer, taper)
        prefix = f"model.language_model.layers.{li}"

        for attn_suffix in (".linear_attn.out_proj.weight", ".self_attn.o_proj.weight"):
            k = prefix + attn_suffix
            if k in weight_map and abs(alpha_attn * taper_w) > 1e-9:
                tensor_edits[k] = (B, alpha_attn * taper_w)

        k_sh = prefix + ".mlp.shared_expert.down_proj.weight"
        if k_sh in weight_map and abs(alpha_shared * taper_w) > 1e-9:
            tensor_edits[k_sh] = (B, alpha_shared * taper_w)

        k_rt = prefix + ".mlp.experts.down_proj"
        if k_rt in weight_map and f"layer_{li}.routed_alpha" in basis_tensors:
            tensor_edits[k_rt] = (B, basis_tensors[f"layer_{li}.routed_alpha"])

    touched_shards = sorted({weight_map[k] for k in tensor_edits})
    all_shards = sorted(set(weight_map.values()))
    untouched_shards = sorted(set(all_shards) - set(touched_shards))

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Applying {len(tensor_edits)} tensor edits across {len(touched_shards)}/{len(all_shards)} shards on {dev}...")

    for shard_name in touched_shards:
        src_s, dst_s = source_dir / shard_name, out_dir / shard_name
        out_tensors = {}
        with safe_open(src_s, framework="pt", device="cpu") as f:
            smeta = dict(f.metadata() or {})
            for k in f.keys():
                t = f.get_tensor(k)
                if k in tensor_edits:
                    B, a_val = tensor_edits[k]
                    out_tensors[k] = project_writer_matrix(t.to(dev), B, a_val, norm_mode).cpu().contiguous()
                else:
                    out_tensors[k] = t
        if dst_s.exists():
            dst_s.unlink()
        save_file(out_tensors, str(dst_s), metadata=smeta or None)
        print(f"  [rewritten] {shard_name}")

    for shard_name in untouched_shards:
        src_s, dst_s = source_dir / shard_name, out_dir / shard_name
        if dst_s.exists():
            dst_s.unlink()
        if copy_unchanged:
            shutil.copy2(src_s, dst_s)
        else:
            os.link(src_s, dst_s)

    for item in source_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name.startswith(".cache"):
            continue
        dst = out_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    print(f"Done. Rewrote {len(touched_shards)} shards, linked/copied {len(untouched_shards)} untouched shards -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply edit_basis.safetensors to stock Qwen/Qwen4-35B-A3B")
    ap.add_argument("--source", required=True, type=Path, help="Local directory of stock Qwen/Qwen4-35B-A3B BF16")
    ap.add_argument("--basis", required=True, type=Path, help="Path to edit_basis.safetensors (654 KB)")
    ap.add_argument("--out", required=True, type=Path, help="Output directory for reconstructed BF16 model")
    ap.add_argument("--copy-unchanged", action="store_true", help="Copy untouched shards instead of hard-linking")
    args = ap.parse_args()
    apply_basis(args.source, args.basis, args.out, copy_unchanged=args.copy_unchanged)


if __name__ == "__main__":
    main()
