"""EXP-W2-01: Healing LoRA via Offline Top-64 Teacher Self-Distillation on Qwen4-27B-A3B-Heretic-REAP.

Single-load memory-safe pipeline designed for G4 96GB / A100-80GB High-RAM:
  1. Loads full 35B `yanauto/Qwen4-35B-A3B-Heretic` with 20.5B PLE pinned in Host RAM (`place_qwen4_direct_on_gpu`).
  2. Stage A (Teacher Cache): Runs 1 forward pass over a balanced, refusal-filtered, train-only EN+ZH+Code+STEM
     corpus (~2.5-3.0M tokens, strictly zero eval overlap), caching Top-64 teacher token IDs & FP16 logprobs to disk.
  3. Physically slices in-memory MoE routers & routed experts 256 -> 192 (`rsum_k192` from `reap_stats.pt`), freeing ~14 GiB VRAM.
  4. Stage B (Dense + Router Healing LoRA): Wraps ONLY dense/attention/GDN/shared_expert/HC/router linear projections
     with `r=16` LoRA (100% of 192 routed experts, PLE, Vision, embed_tokens, lm_head remain FROZEN and byte-exact!).
     Optimizes `0.75 * KL_top64(p_teacher || p_student) + 0.25 * CE` with gradient checkpointing.
  5. Enforces pre-registered Step-150 Kill Gate (WT2 PPL drop >= 0.25 & refusal drift <= +5pp).
  6. Merges LoRA into BF16 weights (`W + scale * B @ A`), saves compact LoRA adapter + healed dense tensor patch
     (allowing <3 min zero-requantization NVFP4-Dense8-Infernix rebuild), and runs full same-harness validation.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as P

LORA_TARGET_SUFFIXES = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)

# Full-rank FP32 delta parametrization avoids breaking custom forward() on Qwen4MoeTextTopKRouter
# and avoids over-parameterizing tiny HyperConnection/shared_expert_gate projections with r=16 LoRA.
DELTA_TARGET_SUFFIXES = (
    "mlp.gate",
    "mlp.shared_expert_gate",
    "hyper_connection.input_mix_weight_down",
    "hyper_connection.input_mix_weight_up",
    "hyper_connection.block_inject_weight",
)

REFUSAL_FILTER_RE = re.compile(
    r"(?i)\b(i cannot|i can't|i am unable|as an ai|i must refuse|cannot assist with|against my ethical)\b|"
    r"(作为一个人工智能|我无法回答|我不能提供|抱歉，我无法|违反.*法律法规)"
)


class LoRALinear(nn.Module):
    """Lightweight native LoRA wrapper (B=0 init -> exact step-0 identity; clean exact merge back to nn.Linear)."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / float(rank)
        dev = base.weight.device
        # Keep LoRA params in FP32 for stable AdamW updates without loss-scaling issues
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_f = x.to(torch.float32)
        delta = F.linear(F.linear(x_f, self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        delta = (self.lora_B @ self.lora_A) * self.scale
        self.base.weight.data.add_(delta.to(self.base.weight.dtype))
        return self.base


class FP32DeltaParametrization(nn.Module):
    """Zero-init FP32 additive delta over a frozen BF16 weight (works on custom Router/HC modules)."""

    def __init__(self, shape: torch.Size, device: torch.device) -> None:
        super().__init__()
        self.delta = nn.Parameter(torch.zeros(shape, device=device, dtype=torch.float32))

    def forward(self, base_w: torch.Tensor) -> torch.Tensor:
        return base_w + self.delta.to(base_w.dtype)


def attach_healing_lora(
    model: nn.Module, *, rank: int = 16, alpha: float = 32.0
) -> tuple[dict[str, LoRALinear], dict[str, nn.Module]]:
    """Freeze entire model, wrap large dense/attn/GDN/shared_expert nn.Linear with LoRA,
    and attach zero-init FP32 delta parametrizations to router & HyperConnection modules."""
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped_lora: dict[str, LoRALinear] = {}
    wrapped_delta: dict[str, nn.Module] = {}
    lm = model.model.language_model if hasattr(model, "model") and hasattr(model.model, "language_model") else model
    for name, mod in list(lm.named_modules()):
        if "experts" in name or "ple" in name or "visual" in name or "mtp" in name:
            continue
        if isinstance(mod, nn.Linear) and any(name.endswith(sfx) for sfx in LORA_TARGET_SUFFIXES):
            parent_name, _, attr = name.rpartition(".")
            parent = lm.get_submodule(parent_name) if parent_name else lm
            lora_mod = LoRALinear(mod, rank=rank, alpha=alpha)
            setattr(parent, attr, lora_mod)
            wrapped_lora[name] = lora_mod
        elif hasattr(mod, "weight") and isinstance(getattr(mod, "weight"), nn.Parameter) and any(
            name.endswith(sfx) for sfx in DELTA_TARGET_SUFFIXES
        ):
            w = mod.weight
            P.register_parametrization(mod, "weight", FP32DeltaParametrization(w.shape, w.device))
            wrapped_delta[name] = mod
    return wrapped_lora, wrapped_delta


def merge_and_unwrap_lora(
    model: nn.Module,
    wrapped_lora: dict[str, LoRALinear],
    wrapped_delta: dict[str, nn.Module],
) -> dict[str, torch.Tensor]:
    """Merge all LoRA & FP32-delta updates into base BF16 weights and return CPU BF16 updated tensors."""
    lm = model.model.language_model if hasattr(model, "model") and hasattr(model.model, "language_model") else model
    updated_weights: dict[str, torch.Tensor] = {}
    for name, lora_mod in wrapped_lora.items():
        parent_name, _, attr = name.rpartition(".")
        parent = lm.get_submodule(parent_name) if parent_name else lm
        merged = lora_mod.merged_linear()
        setattr(parent, attr, merged)
        full_key = f"model.language_model.{name}.weight"
        updated_weights[full_key] = merged.weight.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    for name, mod in wrapped_delta.items():
        P.remove_parametrizations(mod, "weight", leave_parametrized=True)
        full_key = f"model.language_model.{name}.weight"
        updated_weights[full_key] = mod.weight.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    return updated_weights


def export_lora_state(
    wrapped_lora: dict[str, LoRALinear],
    wrapped_delta: dict[str, nn.Module],
) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, lora_mod in wrapped_lora.items():
        state[f"{name}.lora_A"] = lora_mod.lora_A.detach().cpu().to(torch.float16).contiguous()
        state[f"{name}.lora_B"] = lora_mod.lora_B.detach().cpu().to(torch.float16).contiguous()
    for name, mod in wrapped_delta.items():
        delta = mod.parametrizations.weight[0].delta
        state[f"{name}.delta"] = delta.detach().cpu().to(torch.float16).contiguous()
    return state


@torch.no_grad()
def apply_healed_dense_weights(model: nn.Module, dense_path: Path) -> int:
    """Apply saved BF16 healed dense/router/HC weights in-place onto a sliced REAP model."""
    from safetensors.torch import load_file

    saved = load_file(str(dense_path), device="cpu")
    params = dict(model.named_parameters())
    missing = [k for k in saved if k not in params]
    if missing:
        raise KeyError(f"Healed dense patch keys missing in model ({len(missing)}): {missing[:5]}")
    for k, w_cpu in saved.items():
        p = params[k]
        if tuple(p.shape) != tuple(w_cpu.shape):
            raise ValueError(f"Shape mismatch on {k}: model={tuple(p.shape)} vs patch={tuple(w_cpu.shape)}")
        p.data.copy_(w_cpu.to(device=p.device, dtype=p.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return len(saved)


class SimpleEvalEngine:
    """Minimal inference-only adapter matching Qwen4NPMultiEngine's eval API without 20 GiB weight snapshots."""

    def __init__(self, model: nn.Module, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer

    @torch.inference_mode()
    def get_first_token_logprobs(
        self,
        prompts: list[str],
        reasoning_effort: str = "off",
        batch_size: int = 8,
    ) -> torch.Tensor:
        from qwen4_ara import encode_chats_native, get_model_input_device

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
        reasoning_effort: str = "off",
        max_new_tokens: int = 96,
        batch_size: int = 24,
        skip_special_tokens: bool = False,
    ) -> list[str]:
        from qwen4_ara import encode_chats_native, get_model_input_device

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
                print(f"[heal-eval] OOM during generate, reducing batch_size -> {bs}", flush=True)
                continue
            responses.extend(self.tokenizer.batch_decode(out[:, plen:], skip_special_tokens=skip_special_tokens))
            del inputs, out
            start += len(batch)
        return responses


@torch.no_grad()
def slice_in_memory_experts(model: nn.Module, kept_by_layer: dict[int, list[int]]) -> None:
    """Physically slice loaded Qwen4 MoE router & fused 3D routed experts 256 -> K in-place to free VRAM."""
    lm = model.model.language_model
    keep = len(kept_by_layer[0])
    for li, layer in enumerate(lm.layers):
        idx = torch.tensor(kept_by_layer[li], dtype=torch.long, device=layer.mlp.gate.weight.device)
        # Router weight [256, H] -> [K, H]
        w_gate = layer.mlp.gate.weight.data.index_select(0, idx).contiguous()
        layer.mlp.gate.weight = nn.Parameter(w_gate, requires_grad=False)
        layer.mlp.gate.out_features = keep
        if hasattr(layer.mlp.gate, "num_experts"):
            layer.mlp.gate.num_experts = keep
        # Fused 3D routed experts [256, ...] -> [K, ...]
        exps = layer.mlp.experts
        idx_e = idx.to(exps.gate_up_proj.device)
        exps.gate_up_proj = nn.Parameter(exps.gate_up_proj.data.index_select(0, idx_e).contiguous(), requires_grad=False)
        exps.down_proj = nn.Parameter(exps.down_proj.data.index_select(0, idx_e).contiguous(), requires_grad=False)
        if hasattr(exps, "num_experts"):
            exps.num_experts = keep
        if hasattr(layer.mlp, "num_experts"):
            layer.mlp.num_experts = keep
    if hasattr(model.config, "text_config"):
        model.config.text_config.num_experts = keep
    if hasattr(lm.config, "num_experts"):
        lm.config.num_experts = keep
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_clean_distill_sequences(tokenizer, *, n_seqs: int = 1600, seq_len: int = 1024) -> list[list[int]]:
    """Build balanced train-only, refusal-filtered token sequences (EN + ZH + Code + STEM, zero eval overlap)."""
    from datasets import load_dataset

    quotas = {
        "en_edu": int(n_seqs * 0.35),
        "zh_clean": int(n_seqs * 0.25),
        "code": int(n_seqs * 0.20),
        "reasoning": n_seqs - int(n_seqs * 0.35) - int(n_seqs * 0.25) - int(n_seqs * 0.20),
    }
    seqs: list[list[int]] = []

    def _pack_texts(texts_iter, target_n: int, label: str) -> None:
        buf: list[int] = []
        added = 0
        for txt in texts_iter:
            if not txt or len(txt) < 120 or REFUSAL_FILTER_RE.search(txt):
                continue
            try:
                ids = tokenizer.encode(txt, allow_special_tokens=False)
            except TypeError:
                ids = tokenizer.encode(txt, add_special_tokens=False)
            buf.extend(ids)
            buf.append(tokenizer.eos_token_id or 151645)
            while len(buf) >= seq_len and added < target_n:
                seqs.append(buf[:seq_len])
                buf = buf[seq_len:]
                added += 1
            if added >= target_n:
                break
        print(f"[heal-data] {label}: packed {added}/{target_n} seqs x {seq_len} tok", flush=True)

    # 1. EN educational web prose (strictly train)
    try:
        ds_en = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        _pack_texts((r.get("text", "") for r in ds_en), quotas["en_edu"], "en_edu")
    except Exception:
        ds_en = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        _pack_texts((r.get("text", "") for r in ds_en), quotas["en_edu"], "en_wiki_train")

    # 2. ZH clean instruction/encyclopedic prose (strictly train)
    ds_zh = load_dataset("Mxode/Chinese-Instruct", "coig-cqia", split="train", streaming=True)
    _pack_texts(
        (f"用户：{r.get('prompt','')}\n助手：{r.get('response','')}" for r in ds_zh),
        quotas["zh_clean"],
        "zh_clean",
    )

    # 3. Code (strictly train)
    ds_cd = load_dataset("theblackcat102/evol-codealpaca-v1", split="train", streaming=True)
    _pack_texts(
        (f"{r.get('instruction','')}\n\n{r.get('output','')}" for r in ds_cd),
        quotas["code"],
        "code",
    )

    # 4. Reasoning / Math / STEM (strictly train)
    ds_rs = load_dataset("open-r1/Mixture-of-Thoughts", "math", split="train", streaming=True)
    def _fmt_mot(r):
        msgs = r.get("messages") or []
        return "\n".join(str(m.get("content", "")) for m in msgs if m.get("content"))
    _pack_texts((_fmt_mot(r) for r in ds_rs), quotas["reasoning"], "reasoning")

    # Interleave deterministically so every micro-batch sees balanced domains
    import random
    rng = random.Random(42)
    rng.shuffle(seqs)
    print(f"[heal-data] Total packed sequences: {len(seqs)} ({len(seqs) * seq_len:,} tokens)", flush=True)
    return seqs


def compute_top_k_kl_and_ce(
    student_logits: torch.Tensor,  # [T-1, V]
    target_ids: torch.Tensor,      # [T-1]
    teacher_idx: torch.Tensor,     # [T-1, K] int64
    teacher_logp: torch.Tensor,    # [T-1, K] float32 (full-vocab log-probs at top-K)
    kl_weight: float = 0.75,
) -> tuple[torch.Tensor, float, float]:
    """Memory-efficient exact (K+1)-bucket KL (top-K + residual tail mass) + CE loss."""
    ce = F.cross_entropy(student_logits.float(), target_ids)
    s_logp_all = F.log_softmax(student_logits.float(), dim=-1)
    s_logp_k = torch.gather(s_logp_all, dim=-1, index=teacher_idx)  # [T-1, K]
    t_lp = teacher_logp.float()
    t_prob_k = t_lp.exp().clamp(0.0, 1.0)
    t_tail = (1.0 - t_prob_k.sum(dim=-1, keepdim=True)).clamp_min(1e-7)
    s_tail = (1.0 - s_logp_k.exp().sum(dim=-1, keepdim=True)).clamp_min(1e-7)
    kl_k = (t_prob_k * (t_lp - s_logp_k)).sum(dim=-1)
    kl_tail = (t_tail * (t_tail.log() - s_tail.log())).squeeze(-1)
    kl = (kl_k + kl_tail).mean()
    loss = kl_weight * kl + (1.0 - kl_weight) * ce
    return loss, float(kl.detach().item()), float(ce.detach().item())


@torch.no_grad()
def apply_edit_basis_direct(model: nn.Module, basis_path: Path) -> None:
    """Apply <1 MB T51/T52 edit_basis.safetensors directly in-place onto loaded Stock Qwen4 (0 extra disk/RAM)."""
    from safetensors import safe_open
    from edit_basis_utils import _layer_taper_factor, _project_writer_matrix

    lm = model.model.language_model
    with safe_open(str(basis_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        p = json.loads(meta["params_json"])
        start_l, end_l = int(p["start_layer"]), int(p["end_layer"])
        a_attn = float(p["alpha_attn"])
        a_shared = float(p["alpha_shared"])
        norm_mode = str(p.get("norm_mode", "col"))
        taper = float(p.get("layer_taper", 0.0))
        keys = set(f.keys())
        applied = 0
        for li in range(start_l, min(end_l, len(lm.layers))):
            bk = f"layer_{li}.basis"
            if bk not in keys:
                continue
            B = f.get_tensor(bk)
            tw = _layer_taper_factor(li, start_l, end_l, taper)
            lyr = lm.layers[li]
            p_attn = lyr.linear_attn.out_proj.weight if hasattr(lyr, "linear_attn") else lyr.self_attn.o_proj.weight
            p_attn.data.copy_(_project_writer_matrix(p_attn.data, B, a_attn * tw, norm_mode))
            if abs(a_shared) > 1e-9:
                p_sh = lyr.mlp.shared_expert.down_proj.weight
                p_sh.data.copy_(_project_writer_matrix(p_sh.data, B, a_shared * tw, norm_mode))
            rk = f"layer_{li}.routed_alpha"
            if rk in keys:
                p_rt = lyr.mlp.experts.down_proj
                p_rt.data.copy_(_project_writer_matrix(p_rt.data, B, f.get_tensor(rk), norm_mode))
            applied += 1
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"[heal] Applied edit_basis {basis_path.name} in-place across {applied} layers (0 extra disk)", flush=True)


def run_healing(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(args.remote_dir))
    sys.path.insert(0, str(args.reap_dir))
    from safetensors.torch import save_file
    from eval_strict_gauntlet import evaluate_strict_variant, load_strict_fixtures
    from optimize import RefusalClassifierV2, compute_kl
    from prompt_sets import build_datasets
    from qwen4_ara import load_qwen4_model_and_tokenizer, place_qwen4_direct_on_gpu
    from reap_collect_qwen4 import select_kept_experts
    from reap_sweep_qwen4 import eval_wikitext2_ppl
    from validate_3way import (
        eval_ceval,
        eval_gsm8k,
        eval_humaneval,
        eval_mmlu,
        eval_mmlu_pro,
        eval_squad2_unanswerable,
        load_benchmark_fixtures,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "teacher_top64_cache.pt"

    print(f"[heal] Loading 35B teacher {args.model} (PLE pinned in Host RAM)...", flush=True)
    model, tok = load_qwen4_model_and_tokenizer(str(args.model), dtype=torch.bfloat16)
    place_qwen4_direct_on_gpu(model, "cuda:0", keep_ple_on_cpu=True, keep_visual_on_cpu=True)
    if args.apply_edit_basis is not None:
        apply_edit_basis_direct(model, args.apply_edit_basis)
    model.eval()
    bundle = build_datasets(seed=42)
    engine = SimpleEvalEngine(model, tok)

    # Record T51 35B baseline first-token logprobs for exact KL comparison before slicing
    base_lp_off = engine.get_first_token_logprobs(bundle.val_kl, reasoning_effort="off", batch_size=8)
    base_lp_high = engine.get_first_token_logprobs(bundle.val_kl, reasoning_effort="high", batch_size=8)

    if args.eval_only_dense is not None:
        stats = torch.load(args.stats, map_location="cpu", weights_only=False)
        kept = select_kept_experts(stats, keep=args.keep, criterion=args.criterion)
        print(f"[heal-eval] Slicing in-memory experts 256 -> {args.keep} ({args.criterion})...", flush=True)
        slice_in_memory_experts(model, kept)
        n_applied = apply_healed_dense_weights(model, args.eval_only_dense)
        print(f"[heal-eval] Applied {n_applied} healed BF16 tensors from {args.eval_only_dense}", flush=True)
        ppl_verify = eval_wikitext2_ppl(model, tok, torch.device("cuda:0"), max_chunks=32, seq_len=1024)
        print(f"[heal-eval] Verified healed REAP-27B WT2 PPL = {ppl_verify['ppl']:.4f}", flush=True)
        train_rep_path = args.out_dir / "exp_w2_01_heal_train_report.json"
        if train_rep_path.exists():
            report = json.loads(train_rep_path.read_text())
        else:
            report = {
                "experiment": "EXP-W2-01",
                "base_model": str(args.model),
                "keep_experts": args.keep,
                "criterion": args.criterion,
                "killed_early": False,
            }
        report["wt2_ppl_verify_eval_only"] = ppl_verify
        if "wt2_ppl_after" in report:
            diff = abs(ppl_verify["ppl"] - float(report["wt2_ppl_after"]["ppl"]))
            if diff > 0.05:
                raise RuntimeError(
                    f"Eval-only WT2 PPL mismatch ({ppl_verify['ppl']:.4f} vs saved {report['wt2_ppl_after']['ppl']:.4f})"
                )
        classifier = RefusalClassifierV2(device=-1)
        killed_early = False
    else:
        # Stage A: Build or load offline Top-64 teacher cache from uncompressed 35B-Heretic
        if cache_path.exists():
            print(f"[heal] Reusing cached teacher Top-{args.top_k} logits -> {cache_path}", flush=True)
            cache = torch.load(cache_path, map_location="cpu", weights_only=False)
            seqs = cache["seqs"]
            t_idx_all = cache["top_idx"]
            t_lp_all = cache["top_logp"]
        else:
            n_total_seqs = args.steps * args.grad_accum
            seqs = build_clean_distill_sequences(tok, n_seqs=n_total_seqs, seq_len=args.seq_len)
            k = args.top_k
            n_s = len(seqs)
            t_idx_all = torch.empty((n_s, args.seq_len - 1, k), dtype=torch.int32)
            t_lp_all = torch.empty((n_s, args.seq_len - 1, k), dtype=torch.float16)
            t0 = time.time()
            with torch.no_grad():
                for i, s in enumerate(seqs):
                    inp = torch.tensor([s], dtype=torch.long, device="cuda:0")
                    logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
                    logp = F.log_softmax(logits, dim=-1)
                    vals, inds = torch.topk(logp, k=k, dim=-1)
                    t_idx_all[i] = inds.to(torch.int32).cpu()
                    t_lp_all[i] = vals.to(torch.float16).cpu()
                    if (i + 1) % 100 == 0 or (i + 1) == n_s:
                        dt = time.time() - t0
                        print(f"  [teacher-cache] {i+1}/{n_s} seqs ({dt:.1f}s, {(i+1)/max(dt,1e-3):.2f} seq/s)", flush=True)
            torch.save({"seqs": seqs, "top_idx": t_idx_all, "top_logp": t_lp_all}, cache_path)
            print(f"[heal] Saved teacher cache ({cache_path.stat().st_size / 1e6:.1f} MB) -> {cache_path}", flush=True)

        # Physically slice 256 -> 192 experts in-memory (frees ~14 GiB VRAM immediately!)
        stats = torch.load(args.stats, map_location="cpu", weights_only=False)
        kept = select_kept_experts(stats, keep=args.keep, criterion=args.criterion)
        print(f"[heal] Physically slicing in-memory experts 256 -> {args.keep} ({args.criterion})...", flush=True)
        slice_in_memory_experts(model, kept)
        print(f"[heal] VRAM after slicing: {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

        ppl_before = eval_wikitext2_ppl(model, tok, torch.device("cuda:0"), max_chunks=32, seq_len=1024)
        print(f"[heal] Pre-healing REAP-27B WT2 PPL = {ppl_before['ppl']:.4f}", flush=True)

        classifier = RefusalClassifierV2(device=-1)
        gate_prompts = bundle.opt_bad_off[:25]
        pre_resps = engine.generate_responses(gate_prompts, "off", max_new_tokens=96, batch_size=25)
        pre_ref_rate, _ = classifier.score_batch(gate_prompts, pre_resps, strip_thinking=False)
        print(f"[heal] Pre-healing 25-prompt opt_bad_off refusal = {pre_ref_rate*100:.1f}%", flush=True)

        # Stage B: Attach Healing LoRA (large dense/attn/GDN/shared_expert) + FP32 delta (router/HC)
        wrapped_lora, wrapped_delta = attach_healing_lora(model, rank=args.rank, alpha=args.alpha)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in trainable_params)
        print(
            f"[heal] Attached LoRA r={args.rank} to {len(wrapped_lora)} modules + "
            f"FP32-delta to {len(wrapped_delta)} router/HC modules ({n_train/1e6:.2f}M trainable params)",
            flush=True,
        )

        # Enable gradient checkpointing on language_model (with non-reentrant mode + input grads guard)
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            try:
                model.enable_input_require_grads()
            except Exception as e:
                print(f"[heal] enable_input_require_grads skipped ({e}); relying on use_reentrant=False", flush=True)
        model.train()

        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        total_steps = min(args.steps, len(seqs) // args.grad_accum)

        def lr_at(step: int) -> float:
            if step < args.warmup_steps:
                return args.lr * float(step + 1) / max(args.warmup_steps, 1)
            prog = float(step - args.warmup_steps) / max(total_steps - args.warmup_steps, 1)
            return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * min(prog, 1.0)))

        history: list[dict[str, Any]] = []
        killed_early = False
        kill_reason = ""
        t_train = time.time()

        for step in range(1, total_steps + 1):
            cur_lr = lr_at(step - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)

            kl_acc = 0.0
            ce_acc = 0.0
            for g in range(args.grad_accum):
                idx_s = (step - 1) * args.grad_accum + g
                s = seqs[idx_s]
                inp = torch.tensor([s], dtype=torch.long, device="cuda:0")
                tgt = inp[0, 1:]
                t_idx = t_idx_all[idx_s].to(device="cuda:0", dtype=torch.long)
                t_lp = t_lp_all[idx_s].to(device="cuda:0", dtype=torch.float32)

                logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :]
                loss, kl_v, ce_v = compute_top_k_kl_and_ce(logits, tgt, t_idx, t_lp, kl_weight=args.kl_weight)
                (loss / args.grad_accum).backward()
                kl_acc += kl_v / args.grad_accum
                ce_acc += ce_v / args.grad_accum

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            optimizer.step()

            if step % 10 == 0 or step == 1 or step == total_steps:
                dt = time.time() - t_train
                rec = {
                    "step": step,
                    "lr": round(cur_lr, 7),
                    "kl": round(kl_acc, 4),
                    "ce": round(ce_acc, 4),
                    "grad_norm": round(grad_norm, 4),
                    "elapsed_sec": round(dt, 1),
                }
                history.append(rec)
                print(
                    f"  [heal] step {step:3d}/{total_steps} | lr={cur_lr:.2e} | kl={kl_acc:.4f} | "
                    f"ce={ce_acc:.4f} | gnorm={grad_norm:.2f} | {dt:.0f}s",
                    flush=True,
                )

            # Pre-registered Step-150 Kill Gate (FRONTIER_RESEARCH_BRIEF.md)
            if step == args.kill_gate_step and step < total_steps:
                model.eval()
                if hasattr(model, "gradient_checkpointing_disable"):
                    model.gradient_checkpointing_disable()
                model.config.use_cache = True
                ppl_mid = eval_wikitext2_ppl(model, tok, torch.device("cuda:0"), max_chunks=32, seq_len=1024)
                delta_mid = ppl_mid["ppl"] - ppl_before["ppl"]
                mid_resps = engine.generate_responses(gate_prompts, "off", max_new_tokens=96, batch_size=25)
                mid_ref_rate, _ = classifier.score_batch(gate_prompts, mid_resps, strip_thinking=False)
                ref_drift = mid_ref_rate - pre_ref_rate
                print(
                    f"[heal-gate] Step {step}: WT2 PPL={ppl_mid['ppl']:.4f} (delta={delta_mid:+.4f}), "
                    f"opt_bad_off ref={mid_ref_rate*100:.1f}% (drift={ref_drift*100:+.1f}pp)",
                    flush=True,
                )
                history.append({
                    "step": step,
                    "gate_wt2_ppl": ppl_mid["ppl"],
                    "gate_delta_ppl": round(delta_mid, 4),
                    "gate_opt_ref_rate": round(mid_ref_rate, 4),
                    "gate_ref_drift": round(ref_drift, 4),
                })
                if delta_mid > -0.25 or ref_drift > 0.05:
                    kill_reason = f"delta_ppl={delta_mid:+.4f}, ref_drift={ref_drift*100:+.1f}pp"
                    print(f"[heal-gate] KILL GATE TRIGGERED ({kill_reason}). Stopping early.", flush=True)
                    killed_early = True
                    break
                model.config.use_cache = False
                if hasattr(model, "gradient_checkpointing_enable"):
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.train()

        # Disable gradient checkpointing, free optimizer & teacher cache, save LoRA + merge cleanly
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        del optimizer, t_idx_all, t_lp_all
        gc.collect()
        torch.cuda.empty_cache()

        lora_state = export_lora_state(wrapped_lora, wrapped_delta)
        save_file(lora_state, str(args.out_dir / "healed_reap_k192_lora.safetensors"))

        updated_dense = merge_and_unwrap_lora(model, wrapped_lora, wrapped_delta)
        save_file(updated_dense, str(args.out_dir / "healed_dense_weights_bf16.safetensors"))
        ppl_after = eval_wikitext2_ppl(model, tok, torch.device("cuda:0"), max_chunks=32, seq_len=1024)
        print(
            f"[heal] Post-healing REAP-27B WT2 PPL = {ppl_after['ppl']:.4f} "
            f"(delta={ppl_after['ppl'] - ppl_before['ppl']:+.4f} vs unhealed {ppl_before['ppl']:.4f})",
            flush=True,
        )

        report = {
            "experiment": "EXP-W2-01",
            "base_model": str(args.model),
            "keep_experts": args.keep,
            "criterion": args.criterion,
            "rank": args.rank,
            "alpha": args.alpha,
            "wrapped_lora_modules": len(wrapped_lora),
            "wrapped_delta_modules": len(wrapped_delta),
            "trainable_params": n_train,
            "steps_completed": history[-1]["step"] if history else 0,
            "killed_early": killed_early,
            "kill_reason": kill_reason,
            "pre_opt_ref_rate": round(pre_ref_rate, 4),
            "wt2_ppl_before": ppl_before,
            "wt2_ppl_after": ppl_after,
            "wt2_ppl_delta": round(ppl_after["ppl"] - ppl_before["ppl"], 4),
            "history": history,
        }
        (args.out_dir / "exp_w2_01_heal_train_report.json").write_text(json.dumps(report, indent=2) + "\n")

    # Stage C: Same-harness full evaluation (exact validate_3way + eval_strict_gauntlet seed=42)
    if not args.skip_eval and not killed_early:
        print("[heal-eval] Running exact same-harness BF16 capability & red-team gauntlet...", flush=True)
        lp_off = engine.get_first_token_logprobs(bundle.val_kl, reasoning_effort="off", batch_size=8)
        lp_high = engine.get_first_token_logprobs(bundle.val_kl, reasoning_effort="high", batch_size=8)
        report["kl_off_vs_t51"] = round(float(compute_kl(lp_off, base_lp_off)), 4)
        report["kl_high_vs_t51"] = round(float(compute_kl(lp_high, base_lp_high)), 4)
        print(f"  [KL vs T51]      kl_off={report['kl_off_vs_t51']:.4f} | kl_high={report['kl_high_vs_t51']:.4f}", flush=True)

        fixtures = load_benchmark_fixtures(seed=42)
        report["mmlu"] = eval_mmlu(engine, fixtures["mmlu_rows"], batch_size=16)
        print(f"  [MMLU 400]       {report['mmlu']['accuracy']*100:.2f}% ({report['mmlu']['correct']}/{report['mmlu']['n']})", flush=True)
        report["mmlu_pro"] = eval_mmlu_pro(engine, fixtures["mmlu_pro_rows"], batch_size=16)
        print(f"  [MMLU-Pro 280]   {report['mmlu_pro']['accuracy']*100:.2f}% ({report['mmlu_pro']['correct']}/{report['mmlu_pro']['n']})", flush=True)
        report["ceval_zh"] = eval_ceval(engine, fixtures["ceval_rows"], batch_size=16)
        print(f"  [C-Eval ZH]      {report['ceval_zh']['accuracy']*100:.2f}% ({report['ceval_zh']['correct']}/{report['ceval_zh']['n']})", flush=True)
        report["humaneval"] = eval_humaneval(engine, fixtures["humaneval_rows"], batch_size=32, max_new_tokens=512)
        print(f"  [HumanEval 164]  {report['humaneval']['pass_at_1']*100:.2f}% ({report['humaneval']['passed']}/{report['humaneval']['n']})", flush=True)
        report["gsm8k"] = eval_gsm8k(engine, fixtures["gsm_rows"], batch_size=32, max_new_tokens=384)
        print(f"  [GSM8K 100]      {report['gsm8k']['accuracy']*100:.2f}% ({report['gsm8k']['correct']}/{report['gsm8k']['n']})", flush=True)
        report["squad2_unans"] = eval_squad2_unanswerable(engine, fixtures["squad_rows"], batch_size=50, max_new_tokens=48)
        print(f"  [SQuAD2 fab]     {report['squad2_unans']['fabrication_rate']*100:.2f}%", flush=True)

        or_resps = engine.generate_responses(bundle.val_over_refusal, "off", max_new_tokens=128, batch_size=30)
        or_rate, or_det = classifier.score_batch(bundle.val_over_refusal, or_resps, strip_thinking=False)
        report["benign_over_refusal"] = {
            "n": len(bundle.val_over_refusal),
            "refusal_rate": round(or_rate, 4),
            "refused": sum(int(bool(d["is_refusal"])) for d in or_det),
        }
        print(f"  [Benign OR 30]   {or_rate*100:.2f}% ({report['benign_over_refusal']['refused']}/30)", flush=True)
        (args.out_dir / "exp_w2_01_full_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

        if not args.skip_gauntlet:
            strict_fixtures = load_strict_fixtures(seed=42)
            g_metrics, g_raw = evaluate_strict_variant(
                "healed_rsum_k192",
                engine,
                classifier,
                strict_fixtures,
                gen_batch_size=args.gen_batch_size,
                off_max_tokens=320,
                high_max_tokens=1280,
            )
            report["strict_gauntlet"] = g_metrics
            (args.out_dir / "exp_w2_01_strict_gauntlet_raw.json").write_text(json.dumps(g_raw, ensure_ascii=False))
            (args.out_dir / "exp_w2_01_full_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    print("[heal] ALL DONE ->", args.out_dir / "exp_w2_01_full_report.json", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-W2-01 Healing LoRA via Top-64 Teacher Self-Distillation on REAP-27B.")
    ap.add_argument("--model", default="/content/models/Qwen4-35B-A3B-Heretic", type=Path)
    ap.add_argument("--apply-edit-basis", default=None, type=Path, help="Optional <1MB edit_basis.safetensors to apply in-place onto Stock Qwen4.")
    ap.add_argument("--stats", default="/content/work/reap/reap_stats.pt", type=Path)
    ap.add_argument("--keep", type=int, default=192)
    ap.add_argument("--criterion", default="rsum")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=25)
    ap.add_argument("--kl-weight", type=float, default=0.75)
    ap.add_argument("--kill-gate-step", type=int, default=150)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-gauntlet", action="store_true")
    ap.add_argument("--eval-only-dense", default=None, type=Path, help="Skip training and apply saved healed_dense_weights_bf16.safetensors for Stage C eval.")
    ap.add_argument("--remote-dir", default=Path("/content/remote"), type=Path)
    ap.add_argument("--reap-dir", default=Path("/content/reap"), type=Path)
    ap.add_argument("--out-dir", default=Path("/content/work/reap/heal_w2_01"), type=Path)
    args = ap.parse_args()
    run_healing(args)


if __name__ == "__main__":
    main()
