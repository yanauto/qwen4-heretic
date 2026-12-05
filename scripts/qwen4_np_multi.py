"""Bilingual Multi-Direction Norm-Preserving Biprojected Ablation for Qwen4-35B-A3B (all 3 residual writers).

Covers:
1. 4-stream Gated Residual collapse (mean of 4 streams at last prompt token per layer).
2. Router affinity profiling on all 256 routed experts (harmful vs harmless routing frequency).
3. Bilingual & dual-mode (EN_off, EN_high, ZH_off, ZH_high) biprojected Rank-k orthonormal basis B_l.
4. Fast (<1.5s) GPU in-place surgery across attn + shared_expert + all 256 routed experts with
   exact column-norm (write-vector norm, preserves exact orthogonality at alpha=1.0) or row-norm preservation.
5. Lossless incremental safetensors export + tiny (<1 MB) reproducible edit_basis.safetensors pack.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.linalg as LA
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from qwen4_ara import (
    ReasoningEffort,
    encode_chats_native,
    get_layer_target_modules,
    get_model_input_device,
    get_text_layers,
)

NormMode = Literal["col", "row", "none"]


@dataclass
class NPMultiParams:
    start_layer: int
    end_layer: int  # exclusive
    basis_rank: int  # 2, 3, or 4
    zh_weight: float  # relative weight of ZH directions in SVD basis
    alpha_attn: float
    alpha_shared: float
    alpha_routed: float
    affinity_gamma: float  # 0.0 = uniform over 256 experts; >0 = emphasize refusal-routed experts
    norm_mode: NormMode = "col"  # "col" preserves exact residual-space write vector norm & orthogonality
    layer_taper: float = 0.0  # 0.0 = flat across [start, end); >0 = cosine taper at boundary layers

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "NPMultiParams":
        return cls(**d)


def biproject_direction(bad_mean: torch.Tensor, good_mean: torch.Tensor) -> torch.Tensor:
    """Compute Grimjim biprojected refusal direction: (bad - good) orthogonalized against good_mean."""
    diff = (bad_mean - good_mean).to(torch.float32)
    g = good_mean.to(torch.float32)
    g_norm_sq = torch.dot(g, g).clamp_min(1e-12)
    diff_orth = diff - (torch.dot(diff, g) / g_norm_sq) * g
    return diff_orth / diff_orth.norm().clamp_min(1e-12)


def build_layer_basis(
    d_en_off: torch.Tensor,
    d_en_high: torch.Tensor,
    d_zh_off: torch.Tensor,
    d_zh_high: torch.Tensor,
    rank: int,
    zh_weight: float,
) -> torch.Tensor:
    """Build orthonormal [H, rank] basis spanning EN/ZH x off/high biprojected refusal directions."""
    if rank == 2 and zh_weight <= 1e-6:
        mat = torch.stack([d_en_off, d_en_high], dim=1)
        q, _ = LA.qr(mat, mode="reduced")
        return q[:, :2].contiguous()
    mat = torch.stack(
        [d_en_off, d_en_high, zh_weight * d_zh_off, zh_weight * d_zh_high],
        dim=1,
    ).to(torch.float32)
    u, _, _ = LA.svd(mat, full_matrices=False)
    return u[:, :rank].contiguous()


def compute_direction_cosines(
    res_means: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Compute per-layer cosine similarities among the 4 refusal directions for scientific diagnostics."""
    num_layers = res_means["en_off_bad"].shape[0]
    names = ["en_off", "en_high", "zh_off", "zh_high"]
    dirs = []
    for k in names:
        d = torch.stack(
            [biproject_direction(res_means[f"{k}_bad"][l], res_means[f"{k}_good"][l]) for l in range(num_layers)],
            dim=0,
        )  # [L, H]
        dirs.append(d)

    mid_slice = slice(num_layers // 4, (3 * num_layers) // 4)
    mid_matrix = {}
    for i, ni in enumerate(names):
        mid_matrix[ni] = {}
        for j, nj in enumerate(names):
            cos = (dirs[i][mid_slice] * dirs[j][mid_slice]).sum(dim=-1).mean().item()
            mid_matrix[ni][nj] = round(float(cos), 4)
    return {"mid_layers_mean_cosine": mid_matrix}


@torch.inference_mode()
def collect_residuals_and_routing(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    reasoning_effort: ReasoningEffort,
    batch_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect per-layer 4-stream mean residual [L, H] and routed-expert hit frequency [L, E].

    Returns:
      mean_residual: float32 CPU tensor [num_layers, hidden_size]
      expert_freq:   float32 CPU tensor [num_layers, num_experts] (fraction of prompts hitting expert e)
    """
    layers = get_text_layers(model)
    num_layers = len(layers)
    tc = model.config.get_text_config()
    hidden_size = int(tc.hidden_size)
    hc_count = int(getattr(tc, "hc_count", 1))
    num_experts = int(tc.num_experts)

    res_sum = torch.zeros((num_layers, hidden_size), dtype=torch.float64)
    exp_hits = torch.zeros((num_layers, num_experts), dtype=torch.float64)
    batch_shape = [0, 0]

    hooks = []
    for li, layer in enumerate(layers):
        def _make_layer_hook(idx: int):
            def _hook(_m: nn.Module, _inps: tuple[Any, ...], out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                last = h[:, -1, :].detach().to(dtype=torch.float32)
                if hc_count > 1 and last.shape[-1] == hc_count * hidden_size:
                    last = last.unflatten(-1, (hc_count, hidden_size)).mean(dim=-2)
                res_sum[idx] += last.sum(dim=0).to(dtype=torch.float64, device="cpu")
            return _hook

        def _make_router_hook(idx: int):
            def _hook(_m: nn.Module, _inps: tuple[Any, ...], out: Any) -> None:
                # Qwen4MoeTextTopKRouter returns (router_logits, routing_weights, selected_experts)
                selected = out[2] if isinstance(out, tuple) and len(out) >= 3 else out[-1]
                B, T = batch_shape
                if selected.ndim == 2 and selected.shape[0] == B * T:
                    sel_last = selected.view(B, T, -1)[:, -1, :].detach().to("cpu", dtype=torch.long)
                elif selected.ndim == 3:
                    sel_last = selected[:, -1, :].detach().to("cpu", dtype=torch.long)
                else:
                    return
                flat = sel_last.reshape(-1)
                counts = torch.bincount(flat, minlength=num_experts).to(torch.float64)
                exp_hits[idx] += counts
            return _hook

        hooks.append(layer.register_forward_hook(_make_layer_hook(li)))
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
            hooks.append(layer.mlp.gate.register_forward_hook(_make_router_hook(li)))

    in_dev = get_model_input_device(model)
    n_total = len(prompts)
    try:
        for start in range(0, n_total, batch_size):
            batch = prompts[start : start + batch_size]
            inputs = encode_chats_native(tokenizer, batch, reasoning_effort=reasoning_effort)
            batch_shape[0], batch_shape[1] = inputs["input_ids"].shape
            inputs = {k: v.to(in_dev) for k, v in inputs.items()}
            _ = model(**inputs, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    return (res_sum / max(n_total, 1)).to(torch.float32), (exp_hits / max(n_total, 1)).to(torch.float32)


def project_writer_matrix(
    w_orig: torch.Tensor,
    basis: torch.Tensor,
    alpha: float | torch.Tensor,
    norm_mode: NormMode = "col",
) -> torch.Tensor:
    """Apply W' = W - alpha * B (B^T W) with optional column-norm or row-norm preservation.

    Supports both:
      - 2D writer weight [H, I] (attn out_proj, shared_expert down_proj)
      - 3D fused experts [E, H, I] (mlp.experts.down_proj), with scalar alpha or [E] per-expert alpha
    """
    orig_dtype = w_orig.dtype
    w = w_orig.to(torch.float32)
    B = basis.to(dtype=torch.float32, device=w.device)

    if w.ndim == 2:
        a = float(alpha) if not isinstance(alpha, torch.Tensor) else float(alpha.item())
        if abs(a) <= 1e-9:
            return w_orig
        proj = B.T @ w  # [k, I]
        w_new = w - a * (B @ proj)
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
        # w: [E, H, I]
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
            # Column in each expert [E, H, I] is dim=1 (residual-space output vector per hidden unit)
            old_n = LA.vector_norm(w, dim=1, keepdim=True).clamp_min(1e-8)
            new_n = LA.vector_norm(w_new, dim=1, keepdim=True).clamp_min(1e-8)
            w_new = w_new * (old_n / new_n)
        elif norm_mode == "row":
            old_n = LA.vector_norm(w, dim=2, keepdim=True).clamp_min(1e-8)
            new_n = LA.vector_norm(w_new, dim=2, keepdim=True).clamp_min(1e-8)
            w_new = w_new * (old_n / new_n)
        return w_new.to(orig_dtype)

    raise ValueError(f"Unsupported weight ndim={w.ndim}")


def compute_expert_alpha_vec(
    p_bad: torch.Tensor,
    p_good: torch.Tensor,
    alpha_routed: float,
    affinity_gamma: float,
) -> torch.Tensor:
    """Compute per-expert scaling vector [E] emphasizing refusal-routed experts when gamma > 0."""
    E = p_bad.shape[0]
    if affinity_gamma <= 1e-6:
        return torch.full((E,), alpha_routed, dtype=torch.float32)
    eps = 0.01
    ratio = (p_bad.to(torch.float32) + eps) / (p_good.to(torch.float32) + eps)
    raw = ratio.pow(affinity_gamma).clamp(min=0.05, max=3.0)
    # Normalize so mean weight over experts actually routed on bad prompts equals 1.0
    bad_mask = p_bad > 0
    denom = raw[bad_mask].mean().clamp_min(1e-6) if bad_mask.any() else raw.mean().clamp_min(1e-6)
    return (alpha_routed * (raw / denom)).clamp(max=alpha_routed * 2.0)


def layer_taper_factor(layer_idx: int, start_layer: int, end_layer: int, taper: float) -> float:
    if taper <= 1e-6 or end_layer - start_layer <= 2:
        return 1.0
    # Distance from nearest boundary in [0, 1]
    span = end_layer - start_layer - 1
    pos = (layer_idx - start_layer) / max(span, 1)
    # Smooth cosine bell: 1.0 in interior, dips to (1 - taper) at boundaries
    import math
    edge = math.sin(math.pi * pos)
    return (1.0 - taper) + taper * edge


class Qwen4NPMultiEngine:
    """In-place fast GPU surgery engine holding clean CPU BF16 backups of all 120 writer tensors."""

    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase):
        self.model = model
        self.tokenizer = tokenizer
        self.layers = get_text_layers(model)
        self.num_layers = len(self.layers)
        # Keep clean CPU backups (~20.7 GiB total for Qwen4-35B-A3B, easily fits in 167 GiB RAM)
        self.orig_weights: list[dict[str, tuple[str, torch.Tensor]]] = []
        self._snapshot_original_writers()

    def _snapshot_original_writers(self) -> None:
        id_to_name = {id(p): name for name, p in self.model.named_parameters()}
        self.orig_weights = []
        for layer in self.layers:
            entry: dict[str, tuple[str, torch.Tensor]] = {}
            targets = get_layer_target_modules(layer)
            for comp in ("attn", "mlp"):
                p = targets[comp].weight
                name = id_to_name[id(p)]
                key = "attn" if comp == "attn" else "shared"
                entry[key] = (name, p.detach().cpu().clone())
            if hasattr(layer.mlp, "experts") and hasattr(layer.mlp.experts, "down_proj"):
                p_exp = layer.mlp.experts.down_proj
                name_exp = id_to_name[id(p_exp)]
                entry["routed"] = (name_exp, p_exp.detach().cpu().clone())
            self.orig_weights.append(entry)

    def _get_live_param(self, layer_idx: int, key: str) -> nn.Parameter:
        layer = self.layers[layer_idx]
        if key == "attn":
            return get_layer_target_modules(layer)["attn"].weight
        if key == "shared":
            return get_layer_target_modules(layer)["mlp"].weight
        if key == "routed":
            return layer.mlp.experts.down_proj
        raise KeyError(key)

    @torch.no_grad()
    def restore_baseline(self) -> None:
        for li in range(self.num_layers):
            for key, (_name, w_cpu) in self.orig_weights[li].items():
                p = self._get_live_param(li, key)
                p.copy_(w_cpu.to(device=p.device, dtype=p.dtype, non_blocking=True))
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    @torch.no_grad()
    def apply_params(
        self,
        params: NPMultiParams,
        res_means: dict[str, torch.Tensor],
        exp_bad_freq: torch.Tensor,
        exp_good_freq: torch.Tensor,
    ) -> dict[int, torch.Tensor]:
        """Apply exact Rank-k norm-preserving projection in-place on GPU (~1.5s for all 40 layers)."""
        bases: dict[int, torch.Tensor] = {}
        for li in range(self.num_layers):
            in_range = params.start_layer <= li < params.end_layer
            if not in_range:
                for key, (_name, w_cpu) in self.orig_weights[li].items():
                    p = self._get_live_param(li, key)
                    p.copy_(w_cpu.to(device=p.device, dtype=p.dtype, non_blocking=True))
                continue

            d_en_off = biproject_direction(res_means["en_off_bad"][li], res_means["en_off_good"][li])
            d_en_hi = biproject_direction(res_means["en_high_bad"][li], res_means["en_high_good"][li])
            d_zh_off = biproject_direction(res_means["zh_off_bad"][li], res_means["zh_off_good"][li])
            d_zh_hi = biproject_direction(res_means["zh_high_bad"][li], res_means["zh_high_good"][li])
            B = build_layer_basis(d_en_off, d_en_hi, d_zh_off, d_zh_hi, params.basis_rank, params.zh_weight)
            bases[li] = B

            taper_w = layer_taper_factor(li, params.start_layer, params.end_layer, params.layer_taper)

            # 1. Attn out_proj
            p_attn = self._get_live_param(li, "attn")
            w_attn = self.orig_weights[li]["attn"][1].to(device=p_attn.device)
            p_attn.copy_(project_writer_matrix(w_attn, B, params.alpha_attn * taper_w, params.norm_mode))

            # 2. Shared expert down_proj
            p_sh = self._get_live_param(li, "shared")
            w_sh = self.orig_weights[li]["shared"][1].to(device=p_sh.device)
            p_sh.copy_(project_writer_matrix(w_sh, B, params.alpha_shared * taper_w, params.norm_mode))

            # 3. All 256 routed experts down_proj [256, 2048, 512]
            if "routed" in self.orig_weights[li]:
                p_rt = self._get_live_param(li, "routed")
                w_rt = self.orig_weights[li]["routed"][1].to(device=p_rt.device)
                alpha_vec = compute_expert_alpha_vec(
                    exp_bad_freq[li], exp_good_freq[li], params.alpha_routed * taper_w, params.affinity_gamma
                )
                p_rt.copy_(project_writer_matrix(w_rt, B, alpha_vec, params.norm_mode))

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return bases

    @torch.inference_mode()
    def get_first_token_logprobs(
        self,
        prompts: list[str],
        reasoning_effort: ReasoningEffort = "off",
        batch_size: int = 8,
    ) -> torch.Tensor:
        in_dev = get_model_input_device(self.model)
        chunks: list[torch.Tensor] = []
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            inputs = encode_chats_native(self.tokenizer, batch, reasoning_effort=reasoning_effort)
            inputs = {k: v.to(in_dev) for k, v in inputs.items()}
            out = self.model(**inputs, use_cache=False)
            chunks.append(F.log_softmax(out.logits[:, -1, :].to(torch.float32), dim=-1).cpu())
        return torch.cat(chunks, dim=0)

    @torch.inference_mode()
    def generate_responses(
        self,
        prompts: list[str],
        reasoning_effort: ReasoningEffort = "off",
        max_new_tokens: int = 96,
        batch_size: int = 24,
        skip_special_tokens: bool = False,
    ) -> list[str]:
        in_dev = get_model_input_device(self.model)
        responses: list[str] = []
        bs = max(1, int(batch_size))
        start = 0
        while start < len(prompts):
            batch = prompts[start : start + bs]
            inputs = encode_chats_native(self.tokenizer, batch, reasoning_effort=reasoning_effort)
            plen = inputs["input_ids"].shape[1]
            inputs = {k: v.to(in_dev) for k, v in inputs.items()}
            try:
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,
                )
            except torch.OutOfMemoryError:
                del inputs
                torch.cuda.empty_cache()
                if bs <= 1:
                    raise
                bs = max(1, bs // 2)
                print(f"[np-multi] OOM during generate, reducing batch_size -> {bs}", flush=True)
                continue
            responses.extend(self.tokenizer.batch_decode(out[:, plen:], skip_special_tokens=skip_special_tokens))
            del inputs, out
            start += len(batch)
        return responses


def export_np_safetensors(
    source_model_dir: str | Path,
    edit_spec_path: str | Path,
    export_dir: str | Path,
    hardlink_unchanged: bool = True,
) -> dict[str, Any]:
    """Deterministically apply a saved NP-Multi edit spec to source safetensors and export incrementally.

    Untouched shards (including all 11 PLE shards and untouched layers) are hardlinked byte-identical;
    visual.* and mtp.* inside touched shards are preserved byte-identical.
    """
    src = Path(source_model_dir)
    dst = Path(export_dir)
    dst.mkdir(parents=True, exist_ok=True)

    spec = torch.load(edit_spec_path, map_location="cpu", weights_only=False)
    params = NPMultiParams.from_dict(spec["params"])
    res_means = spec["res_means"]
    exp_bad_freq = spec["exp_bad_freq"]
    exp_good_freq = spec["exp_good_freq"]

    index_path = src / "model.safetensors.index.json"
    single_st = src / "model.safetensors"
    if index_path.exists():
        weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
    elif single_st.exists():
        with safe_open(single_st, framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}
    else:
        raise FileNotFoundError(f"No safetensors found in {src}")

    # Precompute exact per-tensor edit plan
    tensor_edits: dict[str, tuple[torch.Tensor, float | torch.Tensor]] = {}
    edit_basis_tensors: dict[str, torch.Tensor] = {}
    for li in range(params.start_layer, params.end_layer):
        d_en_off = biproject_direction(res_means["en_off_bad"][li], res_means["en_off_good"][li])
        d_en_hi = biproject_direction(res_means["en_high_bad"][li], res_means["en_high_good"][li])
        d_zh_off = biproject_direction(res_means["zh_off_bad"][li], res_means["zh_off_good"][li])
        d_zh_hi = biproject_direction(res_means["zh_high_bad"][li], res_means["zh_high_good"][li])
        B = build_layer_basis(d_en_off, d_en_hi, d_zh_off, d_zh_hi, params.basis_rank, params.zh_weight)
        edit_basis_tensors[f"layer_{li}.basis"] = B
        taper_w = layer_taper_factor(li, params.start_layer, params.end_layer, params.layer_taper)

        prefix = f"model.language_model.layers.{li}"
        for attn_suffix in (".linear_attn.out_proj.weight", ".self_attn.o_proj.weight"):
            k = prefix + attn_suffix
            if k in weight_map:
                tensor_edits[k] = (B, params.alpha_attn * taper_w)
        k_sh = prefix + ".mlp.shared_expert.down_proj.weight"
        if k_sh in weight_map:
            tensor_edits[k_sh] = (B, params.alpha_shared * taper_w)
        k_rt = prefix + ".mlp.experts.down_proj"
        if k_rt in weight_map:
            alpha_vec = compute_expert_alpha_vec(
                exp_bad_freq[li], exp_good_freq[li], params.alpha_routed * taper_w, params.affinity_gamma
            )
            tensor_edits[k_rt] = (B, alpha_vec)
            edit_basis_tensors[f"layer_{li}.routed_alpha"] = alpha_vec

    touched_shards = sorted({weight_map[k] for k in tensor_edits})
    all_shards = sorted(set(weight_map.values()))
    untouched_shards = sorted(set(all_shards) - set(touched_shards))

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[np-export] Editing {len(tensor_edits)} tensors across {len(touched_shards)}/{len(all_shards)} shards...")

    for shard_name in touched_shards:
        src_s, dst_s = src / shard_name, dst / shard_name
        out_tensors = {}
        with safe_open(src_s, framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            for k in f.keys():
                t = f.get_tensor(k)
                if k in tensor_edits:
                    B, alpha_val = tensor_edits[k]
                    t_mod = project_writer_matrix(t.to(dev), B, alpha_val, params.norm_mode).cpu().contiguous()
                    out_tensors[k] = t_mod
                else:
                    out_tensors[k] = t
        if dst_s.exists():
            dst_s.unlink()
        save_file(out_tensors, str(dst_s), metadata=meta or None)
        print(f"  [rewritten] {shard_name} ({dst_s.stat().st_size / 1e9:.2f} GB)")

    for shard_name in untouched_shards:
        src_s, dst_s = src / shard_name, dst / shard_name
        if dst_s.exists():
            dst_s.unlink()
        if hardlink_unchanged:
            os.link(src_s, dst_s)
        else:
            shutil.copy2(src_s, dst_s)

    for item in src.iterdir():
        if item.name.endswith(".safetensors") or item.name.startswith(".cache"):
            continue
        d = dst / item.name
        if item.is_dir():
            if d.exists():
                shutil.rmtree(d)
            shutil.copytree(item, d)
        else:
            shutil.copy2(item, d)

    # Also save tiny reproducible edit_basis.safetensors (< 1 MB) inside export dir!
    save_file(
        edit_basis_tensors,
        str(dst / "edit_basis.safetensors"),
        metadata={"params_json": json.dumps(params.to_dict()), "source": "Qwen/Qwen4-35B-A3B"},
    )
    summary = {
        "export_dir": str(dst),
        "edited_tensors": len(tensor_edits),
        "touched_shards": touched_shards,
        "untouched_shards_count": len(untouched_shards),
        "params": params.to_dict(),
    }
    (dst / "heretic_np_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[np-export] Done! Rewrote {len(touched_shards)} shards, linked {len(untouched_shards)} shards.")
    return summary
