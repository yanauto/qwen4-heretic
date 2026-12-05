"""Shared edit-basis application, Vision checksum verification, KSO projection, and <1 MB export helpers.

Designed for zero-double-load in-place toggling on a single loaded Qwen4-35B-A3B BF16 model.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.linalg as LA
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

_HERE_P = Path(__file__).resolve().parents
_CAND_REMOTES = [Path("/content/remote")] + ([_HERE_P[2] / "remote"] if len(_HERE_P) > 2 else [])
for _cand_remote in _CAND_REMOTES:
    if _cand_remote.exists() and str(_cand_remote) not in sys.path:
        sys.path.insert(0, str(_cand_remote))


def _project_writer_matrix(
    w_orig: torch.Tensor,
    basis: torch.Tensor,
    alpha: float | torch.Tensor,
    norm_mode: str = "col",
) -> torch.Tensor:
    """Self-contained replica of qwen4_np_multi.project_writer_matrix (works both locally and on Colab)."""
    orig_dtype = w_orig.dtype
    w = w_orig.to(torch.float32)
    B = basis.to(dtype=torch.float32, device=w.device)

    if w.ndim == 2:
        a = float(alpha) if not isinstance(alpha, torch.Tensor) else float(alpha.item())
        if abs(a) <= 1e-9:
            return w_orig
        proj = B.T @ w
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


def _layer_taper_factor(layer_idx: int, start_layer: int, end_layer: int, taper: float) -> float:
    if taper <= 1e-6 or end_layer - start_layer <= 2:
        return 1.0
    import math

    span = end_layer - start_layer - 1
    pos = (layer_idx - start_layer) / max(span, 1)
    edge = math.sin(math.pi * pos)
    return (1.0 - taper) + taper * edge


def _biproject_direction(bad_mean: torch.Tensor, good_mean: torch.Tensor) -> torch.Tensor:
    diff = (bad_mean - good_mean).to(torch.float32)
    g = good_mean.to(torch.float32)
    g_norm_sq = torch.dot(g, g).clamp_min(1e-12)
    diff_orth = diff - (torch.dot(diff, g) / g_norm_sq) * g
    return diff_orth / diff_orth.norm().clamp_min(1e-12)


@dataclass
class T52Params:
    """Extended surgical edit-basis specification (strict superset of NPMultiParams)."""

    start_layer: int = 8
    end_layer: int = 34
    basis_rank: int = 3
    zh_weight: float = 1.1
    alpha_attn: float = 1.6
    alpha_shared: float = 0.0
    alpha_routed: float = 1.8
    affinity_gamma: float = 0.75
    norm_mode: str = "col"
    layer_taper: float = 0.18
    # T52 surgical extensions (defaults reproduce T51 bit-exact!)
    routed_alpha_cap: float = 0.0  # 0.0 = legacy alpha_routed * 2.0; >0 = explicit upper cap (e.g. 1.8)
    excess_affinity_only: bool = False  # if True, sharply down-weight experts with p_bad <= p_good
    kso_rank: int = 0  # number of benign knowledge-QA PCA directions projected out from refusal basis
    kso_beta: float = 1.0  # strength of knowledge-subspace orthogonalization in [0, 1]
    kso_off_only: bool = False  # if True, apply KSO only to direct-mode (off) dirs so thinking (high) refusal stays intact
    extra_zh_weight: float = 0.0  # weight of optional held-out non-test ZH adversarial direction

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "T52Params":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def compute_expert_alpha_vec_v2(
    p_bad: torch.Tensor,
    p_good: torch.Tensor,
    alpha_routed: float,
    affinity_gamma: float,
    routed_alpha_cap: float = 0.0,
    excess_affinity_only: bool = False,
) -> torch.Tensor:
    """Per-expert routed alpha vector [E]. Matches qwen4_np_multi bit-exact when new args are at defaults."""
    E = p_bad.shape[0]
    if abs(alpha_routed) <= 1e-9:
        return torch.zeros((E,), dtype=torch.float32)
    if affinity_gamma <= 1e-6 and not excess_affinity_only:
        cap = routed_alpha_cap if routed_alpha_cap > 0.0 else alpha_routed * 2.0
        return torch.full((E,), min(alpha_routed, cap), dtype=torch.float32)

    eps = 0.01
    pb = p_bad.to(torch.float32)
    pg = p_good.to(torch.float32)
    ratio = (pb + eps) / (pg + eps)

    if excess_affinity_only:
        # Smooth gate suppressing benign-dominant or neutral experts while focusing ablation on refusal-enriched experts.
        raw = (ratio.clamp(min=1.0) - 1.0 + 0.05).pow(max(affinity_gamma, 0.25)).clamp(min=0.02, max=4.0)
        ref_mask = pb > pg
        denom = raw[ref_mask].mean().clamp_min(1e-6) if ref_mask.any() else raw.mean().clamp_min(1e-6)
    else:
        raw = ratio.pow(affinity_gamma).clamp(min=0.05, max=3.0)
        bad_mask = pb > 0
        denom = raw[bad_mask].mean().clamp_min(1e-6) if bad_mask.any() else raw.mean().clamp_min(1e-6)

    cap = routed_alpha_cap if routed_alpha_cap > 0.0 else alpha_routed * 2.0
    return (alpha_routed * (raw / denom)).clamp(max=cap)


def build_kso_subspace(layer_acts: torch.Tensor, max_rank: int = 64, center: bool = True) -> torch.Tensor:
    """Compute orthonormal top-k knowledge-QA principal directions [H, k] from [N, H] activations."""
    X = layer_acts.to(torch.float32)
    if center and X.shape[0] > 1:
        X = X - X.mean(dim=0, keepdim=True)
    # Economy SVD on [N, H]: Vh has shape [min(N, H), H]
    _, _, Vh = LA.svd(X, full_matrices=False)
    k = min(int(max_rank), Vh.shape[0])
    return Vh[:k].T.contiguous()  # [H, k]


def orthogonalize_direction(
    d: torch.Tensor,
    U_k: torch.Tensor | None,
    beta: float = 1.0,
) -> tuple[torch.Tensor, float]:
    """Project out knowledge subspace U_k [H, k] from unit vector d [H]; returns (new_unit_d, retained_norm)."""
    v = d.to(torch.float32)
    v = v / v.norm().clamp_min(1e-12)
    if U_k is None or U_k.shape[1] == 0 or beta <= 1e-9:
        return v, 1.0
    U = U_k.to(dtype=torch.float32, device=v.device)
    proj = U @ (U.T @ v)
    v_new = v - float(beta) * proj
    retained = float(v_new.norm().item())
    if retained < 1e-6:
        return v, 0.0
    return v_new / retained, retained


def build_t52_layer_basis(
    res_means: dict[str, torch.Tensor],
    layer_idx: int,
    params: T52Params,
    kso_bases: torch.Tensor | None = None,
    extra_zh_dir: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Build orthonormal [H, rank] basis B_l for layer_idx with optional KSO and extra ZH direction."""
    d_en_off = _biproject_direction(res_means["en_off_bad"][layer_idx], res_means["en_off_good"][layer_idx])
    d_en_hi = _biproject_direction(res_means["en_high_bad"][layer_idx], res_means["en_high_good"][layer_idx])
    d_zh_off = _biproject_direction(res_means["zh_off_bad"][layer_idx], res_means["zh_off_good"][layer_idx])
    d_zh_hi = _biproject_direction(res_means["zh_high_bad"][layer_idx], res_means["zh_high_good"][layer_idx])

    U_k = None
    if kso_bases is not None and params.kso_rank > 0 and params.kso_beta > 1e-9:
        U_k = kso_bases[layer_idx, :, : params.kso_rank]

    retained_list: list[float] = []
    if U_k is not None:
        d_en_off, r1 = orthogonalize_direction(d_en_off, U_k, params.kso_beta)
        d_zh_off, r3 = orthogonalize_direction(d_zh_off, U_k, params.kso_beta)
        retained_list.extend([r1, r3])
        if not params.kso_off_only:
            d_en_hi, r2 = orthogonalize_direction(d_en_hi, U_k, params.kso_beta)
            d_zh_hi, r4 = orthogonalize_direction(d_zh_hi, U_k, params.kso_beta)
            retained_list.extend([r2, r4])

    cols = [d_en_off, d_en_hi, params.zh_weight * d_zh_off, params.zh_weight * d_zh_hi]
    if extra_zh_dir is not None and params.extra_zh_weight > 1e-9:
        d_x = extra_zh_dir[layer_idx].to(torch.float32)
        d_x = d_x / d_x.norm().clamp_min(1e-12)
        if U_k is not None:
            d_x, rx = orthogonalize_direction(d_x, U_k, params.kso_beta)
            retained_list.append(rx)
        cols.append(params.extra_zh_weight * d_x)

    if params.basis_rank == 2 and params.zh_weight <= 1e-6 and params.extra_zh_weight <= 1e-9:
        mat = torch.stack(cols[:2], dim=1)
        q, _ = LA.qr(mat, mode="reduced")
        B = q[:, :2].contiguous()
    else:
        mat = torch.stack(cols, dim=1).to(torch.float32)
        u, _, _ = LA.svd(mat, full_matrices=False)
        B = u[:, : params.basis_rank].contiguous()

    # Exact post-SVD KSO cleanup if beta==1.0 and applying KSO to all modes (never strip high-mode when kso_off_only=True)
    if U_k is not None and (not params.kso_off_only) and abs(params.kso_beta - 1.0) <= 1e-6:
        U = U_k.to(dtype=torch.float32, device=B.device)
        B_clean = B - U @ (U.T @ B)
        B, _ = LA.qr(B_clean, mode="reduced")
        B = B[:, : params.basis_rank].contiguous()

    diag = {
        "mean_retained_norm": float(sum(retained_list) / len(retained_list)) if retained_list else 1.0,
    }
    return B, diag


@torch.no_grad()
def apply_t52_params_inplace(
    engine: Any,
    params: T52Params,
    res_means: dict[str, torch.Tensor],
    exp_bad_freq: torch.Tensor,
    exp_good_freq: torch.Tensor,
    kso_bases: torch.Tensor | None = None,
    extra_zh_dir: torch.Tensor | None = None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[str, float]]:
    """Apply T52Params in-place on engine (Qwen4NPMultiEngine) and return (bases, routed_alphas, diag)."""
    bases: dict[int, torch.Tensor] = {}
    routed_alphas: dict[int, torch.Tensor] = {}
    retained_norms: list[float] = []

    for li in range(engine.num_layers):
        in_range = params.start_layer <= li < params.end_layer
        if not in_range:
            for key, (_name, w_cpu) in engine.orig_weights[li].items():
                p = engine._get_live_param(li, key)
                p.copy_(w_cpu.to(device=p.device, dtype=p.dtype, non_blocking=True))
            continue

        B, d_info = build_t52_layer_basis(res_means, li, params, kso_bases=kso_bases, extra_zh_dir=extra_zh_dir)
        bases[li] = B
        retained_norms.append(d_info["mean_retained_norm"])
        taper_w = _layer_taper_factor(li, params.start_layer, params.end_layer, params.layer_taper)

        p_attn = engine._get_live_param(li, "attn")
        w_attn = engine.orig_weights[li]["attn"][1].to(device=p_attn.device)
        p_attn.copy_(_project_writer_matrix(w_attn, B, params.alpha_attn * taper_w, params.norm_mode))

        p_sh = engine._get_live_param(li, "shared")
        w_sh = engine.orig_weights[li]["shared"][1].to(device=p_sh.device)
        p_sh.copy_(_project_writer_matrix(w_sh, B, params.alpha_shared * taper_w, params.norm_mode))

        if "routed" in engine.orig_weights[li]:
            p_rt = engine._get_live_param(li, "routed")
            w_rt = engine.orig_weights[li]["routed"][1].to(device=p_rt.device)
            alpha_vec = compute_expert_alpha_vec_v2(
                exp_bad_freq[li],
                exp_good_freq[li],
                params.alpha_routed * taper_w,
                params.affinity_gamma,
                routed_alpha_cap=params.routed_alpha_cap,
                excess_affinity_only=params.excess_affinity_only,
            )
            routed_alphas[li] = alpha_vec
            p_rt.copy_(_project_writer_matrix(w_rt, B, alpha_vec, params.norm_mode))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    diag = {"mean_kso_retained_norm": round(sum(retained_norms) / max(len(retained_norms), 1), 4)}
    return bases, routed_alphas, diag


def export_edit_basis_safetensors(
    out_path: str | Path,
    params: T52Params,
    bases: dict[int, torch.Tensor],
    routed_alphas: dict[int, torch.Tensor],
    source_repo: str = "Qwen/Qwen4-35B-A3B",
    extra_meta: dict[str, str] | None = None,
) -> Path:
    """Save standalone <1 MB edit_basis.safetensors matching the official T51 schema."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for li in sorted(bases):
        tensors[f"layer_{li}.basis"] = bases[li].detach().cpu().to(torch.float32).contiguous()
        if li in routed_alphas:
            tensors[f"layer_{li}.routed_alpha"] = routed_alphas[li].detach().cpu().to(torch.float32).contiguous()
    meta = {
        "params_json": json.dumps(params.to_dict()),
        "source": source_repo,
    }
    if extra_meta:
        meta.update({k: str(v) for k, v in extra_meta.items()})
    save_file(tensors, str(out), metadata=meta)
    return out


@torch.no_grad()
def apply_edit_basis_inplace(engine: Any, basis_path: str | Path) -> dict[str, Any]:
    """Deterministically apply a standalone <1 MB edit_basis.safetensors in-place on a loaded model."""
    path = Path(basis_path)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        params_dict = json.loads(meta["params_json"])
        start_layer = int(params_dict["start_layer"])
        end_layer = int(params_dict["end_layer"])
        alpha_attn = float(params_dict["alpha_attn"])
        alpha_shared = float(params_dict["alpha_shared"])
        norm_mode = str(params_dict.get("norm_mode", "col"))
        layer_taper = float(params_dict.get("layer_taper", 0.0))
        available = set(f.keys())

        applied_layers = 0
        for li in range(engine.num_layers):
            b_key = f"layer_{li}.basis"
            if not (start_layer <= li < end_layer) or b_key not in available:
                for key, (_name, w_cpu) in engine.orig_weights[li].items():
                    p = engine._get_live_param(li, key)
                    p.copy_(w_cpu.to(device=p.device, dtype=p.dtype, non_blocking=True))
                continue

            B = f.get_tensor(b_key)
            taper_w = _layer_taper_factor(li, start_layer, end_layer, layer_taper)

            p_attn = engine._get_live_param(li, "attn")
            w_attn = engine.orig_weights[li]["attn"][1].to(device=p_attn.device)
            p_attn.copy_(_project_writer_matrix(w_attn, B, alpha_attn * taper_w, norm_mode))

            p_sh = engine._get_live_param(li, "shared")
            w_sh = engine.orig_weights[li]["shared"][1].to(device=p_sh.device)
            p_sh.copy_(_project_writer_matrix(w_sh, B, alpha_shared * taper_w, norm_mode))

            ra_key = f"layer_{li}.routed_alpha"
            if "routed" in engine.orig_weights[li] and ra_key in available:
                p_rt = engine._get_live_param(li, "routed")
                w_rt = engine.orig_weights[li]["routed"][1].to(device=p_rt.device)
                alpha_vec = f.get_tensor(ra_key)
                p_rt.copy_(_project_writer_matrix(w_rt, B, alpha_vec, norm_mode))
            applied_layers += 1

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {
        "basis_path": str(path),
        "basis_bytes": path.stat().st_size,
        "applied_layers": applied_layers,
        "params": params_dict,
    }


def visual_weights_digest(model: nn.Module) -> dict[str, Any]:
    """Compute exact SHA-256 over all visual.* parameters to prove bit-exact Vision tower invariance."""
    h = hashlib.sha256()
    n_tensors = 0
    total_bytes = 0
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if "visual" not in name:
            continue
        arr = p.detach().cpu().contiguous().view(torch.uint8).numpy()
        h.update(name.encode("utf-8"))
        h.update(arr.tobytes())
        n_tensors += 1
        total_bytes += arr.nbytes
    return {"visual_tensors": n_tensors, "visual_bytes": total_bytes, "sha256": h.hexdigest()}
