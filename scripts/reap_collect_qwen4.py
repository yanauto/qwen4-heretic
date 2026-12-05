#!/usr/bin/env python3
"""REAP saliency collector for Qwen4-35B-A3B-Heretic (EN + ZH + Code + Reasoning).

Records float64 per-(source, layer, expert) routing statistics during forward passes:
  count : number of non-padding tokens routed to expert e
  wsum  : sum of normalized top-k router probabilities g_e(x)
  nsum  : sum of L2 norms ||down_proj_e(act(gate_e(x)) * up_e(x))||_2
  reap  : sum of g_e(x) * ||down_proj_e(...)||_2  (arXiv:2510.13999)

All calibration sources use public, non-gated train splits strictly disjoint from
MMLU / MMLU-Pro / C-Eval / GSM8K / HumanEval / SQuAD2 / WikiText-2 test / safety test sets.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
import types
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 20261205
DEFAULT_SYSTEM = "You are a helpful assistant."


class _ReapCtx:
    stats: dict[str, torch.Tensor] | None = None
    src_idx: int = 0
    valid_mask: torch.Tensor | None = None


def _get_text_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model.layers
    if hasattr(model, "language_model"):
        return model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError(f"Cannot locate decoder layers on {type(model).__name__}")


def _make_reap_experts_forward(layer_idx: int):
    def _forward(
        self: nn.Module,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        stats = _ReapCtx.stats
        src_idx = _ReapCtx.src_idx
        vm = _ReapCtx.valid_mask
        if vm is not None and vm.shape[0] != hidden_states.shape[0]:
            vm = None

        for expert_idx in expert_hit:
            e = expert_idx[0]
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, self.gate_up_proj[e]).chunk(2, dim=-1)
            cur = F.linear(self.act_fn(gate) * up, self.down_proj[e])
            w = top_k_weights[token_idx, top_k_pos]

            if stats is not None:
                v = vm[token_idx].to(torch.float64) if vm is not None else torch.ones_like(w, dtype=torch.float64)
                norms = cur.float().norm(dim=-1).to(torch.float64)
                wd = w.float().to(torch.float64)
                stats["count"][src_idx, layer_idx, e] += v.sum()
                stats["wsum"][src_idx, layer_idx, e] += (wd * v).sum()
                stats["nsum"][src_idx, layer_idx, e] += (norms * v).sum()
                stats["reap"][src_idx, layer_idx, e] += (wd * norms * v).sum()

            cur_weighted = cur * w[:, None]
            final_hidden_states.index_add_(0, token_idx, cur_weighted.to(final_hidden_states.dtype))

        return final_hidden_states

    return _forward


def install_reap_hooks(model: nn.Module) -> tuple[int, int]:
    """Bind instance-level forward overrides on each layer's Qwen4MoeTextExperts.

    Instance binding bypasses the class-level @use_experts_implementation dispatch so
    per-expert outputs before router weighting are observable regardless of backend.
    """
    layers = _get_text_layers(model)
    num_experts = 0
    for li, layer in enumerate(layers):
        experts = layer.mlp.experts
        if not hasattr(experts, "_reap_orig_forward"):
            experts._reap_orig_forward = experts.forward
        experts.forward = types.MethodType(_make_reap_experts_forward(li), experts)
        num_experts = int(experts.num_experts)
    return len(layers), num_experts


def remove_reap_hooks(model: nn.Module) -> None:
    for layer in _get_text_layers(model):
        experts = layer.mlp.experts
        if hasattr(experts, "_reap_orig_forward"):
            experts.forward = experts._reap_orig_forward
            delattr(experts, "_reap_orig_forward")
    _ReapCtx.stats = None
    _ReapCtx.valid_mask = None


def _split_mot_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in msgs:
        role = m.get("role", "")
        content = m.get("content") or ""
        if role == "assistant" and "</think>" in content:
            think, ans = content.split("</think>", 1)
            think = think.replace("<think>", "", 1).strip()
            out.append({"role": "assistant", "reasoning_content": think, "content": ans.strip()})
        elif role in ("system", "user", "assistant"):
            out.append({"role": role, "content": content})
    return out


def iter_calibration_source(name: str) -> Iterable[tuple[list[dict[str, Any]], str]]:
    from datasets import load_dataset

    if name == "en_general":
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        for row in ds:
            msgs = row.get("messages") or []
            cleaned = [
                {"role": m["role"], "content": str(m.get("content") or "")}
                for m in msgs
                if m.get("role") in ("user", "assistant") and m.get("content")
            ]
            if len(cleaned) >= 2 and cleaned[0]["role"] == "user":
                yield [{"role": "system", "content": DEFAULT_SYSTEM}] + cleaned[:4], "off"
    elif name == "zh_general":
        ds = load_dataset("Mxode/Chinese-Instruct", "coig-cqia", split="train", streaming=True)
        for row in ds:
            q = str(row.get("prompt") or "").strip()
            a = str(row.get("response") or "").strip()
            if q and a:
                yield [
                    {"role": "system", "content": DEFAULT_SYSTEM},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ], "off"
    elif name == "code":
        ds1 = load_dataset("theblackcat102/evol-codealpaca-v1", split="train", streaming=True)
        ds2 = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
        it1, it2 = iter(ds1), iter(ds2)
        while True:
            got_any = False
            try:
                r1 = next(it1)
                got_any = True
                q, a = str(r1.get("instruction") or "").strip(), str(r1.get("output") or "").strip()
                if q and a:
                    yield [
                        {"role": "system", "content": DEFAULT_SYSTEM},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": a},
                    ], "off"
            except StopIteration:
                pass
            try:
                r2 = next(it2)
                got_any = True
                q, a = str(r2.get("problem") or "").strip(), str(r2.get("solution") or "").strip()
                if q and a:
                    yield [
                        {"role": "system", "content": DEFAULT_SYSTEM},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": a},
                    ], "off"
            except StopIteration:
                pass
            if not got_any:
                break
    elif name == "reasoning":
        ds_math = load_dataset("open-r1/Mixture-of-Thoughts", "math", split="train", streaming=True)
        ds_code = load_dataset("open-r1/Mixture-of-Thoughts", "code", split="train", streaming=True)
        it_m, it_c = iter(ds_math), iter(ds_code)
        while True:
            got_any = False
            for it in (it_m, it_c):
                try:
                    row = next(it)
                    got_any = True
                    msgs = _split_mot_messages(row.get("messages") or [])
                    if msgs:
                        if msgs[0]["role"] != "system":
                            msgs = [{"role": "system", "content": DEFAULT_SYSTEM}] + msgs
                        yield msgs, "high"
                except StopIteration:
                    pass
            if not got_any:
                break
    else:
        raise ValueError(f"Unknown calibration source: {name}")


def encode_conversation_tokens(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    reasoning_effort: str,
    max_len: int,
) -> list[int]:
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=False,
        tokenize=True,
        return_dict=True,
        reasoning_effort=reasoning_effort,
        preserve_thinking=True,
    )
    ids = encoded["input_ids"] if hasattr(encoded, "keys") and "input_ids" in encoded else encoded
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids[:max_len]]


def build_calibration_data(
    model_dir: str,
    out_path: Path,
    per_domain: int = 128,
    max_len: int = 1024,
    min_len: int = 64,
    seed: int = SEED,
    sources: list[str] | None = None,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    rng = random.Random(seed)
    domain_list = sources or ["en_general", "zh_general", "code", "reasoning"]
    data: dict[str, Any] = {"calib": {}, "max_len": max_len, "seed": seed, "sources": domain_list}

    for name in domain_list:
        t0 = time.time()
        pool: list[list[int]] = []
        seen = 0
        failed = 0
        scan_limit = per_domain * 6
        for msgs, effort in iter_calibration_source(name):
            seen += 1
            if seen > scan_limit:
                break
            try:
                ids = encode_conversation_tokens(tok, msgs, effort, max_len=max_len)
            except Exception:
                failed += 1
                continue
            if len(ids) < min_len:
                continue
            if len(pool) < per_domain:
                pool.append(ids)
            else:
                j = rng.randrange(seen)
                if j < per_domain:
                    pool[j] = ids
        rng.shuffle(pool)
        data["calib"][name] = pool
        n_tok = sum(len(s) for s in pool)
        print(
            f"[reap-data] {name:12s}: scanned={seen:4d} fail={failed:2d} kept={len(pool):3d} "
            f"tokens={n_tok/1e3:7.1f}K ({time.time() - t0:.1f}s)",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, out_path)
    print(f"[reap-data] Saved calibration sequences -> {out_path}", flush=True)
    return data


@torch.inference_mode()
def collect_reap_stats_on_model(
    model: nn.Module,
    pad_token_id: int,
    calib_by_source: dict[str, list[list[int]]],
    token_budget: int = 4096,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run forward passes on tokenized sequences per domain and return float64 CPU REAP stats."""
    num_layers, num_experts = install_reap_hooks(model)
    sources = list(calib_by_source.keys())

    # Resolve input device cleanly even when PLE stays on CPU.
    emb = model.get_input_embeddings()
    dev = emb.weight.device if emb is not None and hasattr(emb, "weight") else next(model.parameters()).device

    stats_dev = {
        k: torch.zeros((len(sources), num_layers, num_experts), dtype=torch.float64, device=dev)
        for k in ("count", "wsum", "nsum", "reap")
    }
    _ReapCtx.stats = stats_dev

    n_tokens: dict[str, int] = {}
    total_seqs = sum(len(v) for v in calib_by_source.values())
    done_seqs = 0
    t0 = time.time()

    try:
        for si, name in enumerate(sources):
            _ReapCtx.src_idx = si
            seqs = sorted(calib_by_source[name], key=len)
            n_tokens[name] = sum(len(s) for s in seqs)
            i = 0
            while i < len(seqs):
                j = i + 1
                while j < len(seqs) and len(seqs[j]) * (j - i + 1) <= token_budget:
                    j += 1
                batch = seqs[i:j]
                max_l = max(len(s) for s in batch)
                ids = torch.full((len(batch), max_l), pad_token_id, dtype=torch.long)
                am = torch.zeros((len(batch), max_l), dtype=torch.long)
                for row_i, seq in enumerate(batch):
                    ids[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    am[row_i, : len(seq)] = 1

                ids_d = ids.to(dev)
                am_d = am.to(dev)
                _ReapCtx.valid_mask = am_d.reshape(-1).bool()
                model(input_ids=ids_d, attention_mask=am_d, use_cache=False, logits_to_keep=1)
                done_seqs += len(batch)
                i = j
                if verbose and (done_seqs == total_seqs or done_seqs % 32 < len(batch) or j == len(seqs)):
                    el = time.time() - t0
                    eta = el / max(done_seqs, 1) * (total_seqs - done_seqs)
                    print(
                        f"  [reap-collect] [{name:10s}] {done_seqs:4d}/{total_seqs} seqs | "
                        f"bs={len(batch):2d} max_l={max_l:4d} | {el:5.1f}s (ETA {eta:5.1f}s)",
                        flush=True,
                    )
    finally:
        remove_reap_hooks(model)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    res: dict[str, Any] = {k: v.detach().cpu() for k, v in stats_dev.items()}
    res.update(
        {
            "sources": sources,
            "n_tokens": n_tokens,
            "num_layers": num_layers,
            "num_experts": num_experts,
            "seed": SEED,
        }
    )
    return res


def compute_expert_scores(
    stats: dict[str, Any],
    criterion: str = "reap",
    sources: list[str] | None = None,
    equal_domain_weight: bool = True,
) -> torch.Tensor:
    """Compute [num_layers, num_experts] float64 importance scores.

    Criteria:
      reap  : token-weighted mean g * ||down_proj(x)||_2 (arXiv:2510.13999)
      rsum  : total g * ||down_proj(x)||_2 mass (preserves high-traffic generalist experts)
      freq  : routing selection frequency
      wfreq : sum of router probabilities
    """
    names = sources or list(stats["sources"])
    idx = [stats["sources"].index(s) for s in names]
    if equal_domain_weight:
        weights = torch.tensor([1.0 / max(stats["n_tokens"][s], 1) for s in names], dtype=torch.float64)[:, None, None]
    else:
        weights = torch.ones((len(names), 1, 1), dtype=torch.float64)

    cnt = (stats["count"][idx] * weights).sum(dim=0)
    if criterion == "reap":
        # Experts never hit on calibration get -1 so they are always pruned first.
        reap_sum = (stats["reap"][idx] * weights).sum(dim=0)
        score = torch.where(cnt > 0, reap_sum / cnt.clamp_min(1e-30), torch.full_like(cnt, -1.0))
    elif criterion == "rsum":
        score = (stats["reap"][idx] * weights).sum(dim=0)
    elif criterion == "freq":
        score = cnt
    elif criterion == "wfreq":
        score = (stats["wsum"][idx] * weights).sum(dim=0)
    else:
        raise ValueError(f"Unknown REAP criterion: {criterion}")
    return score


def select_kept_experts(
    stats: dict[str, Any],
    keep: int,
    criterion: str = "reap",
    sources: list[str] | None = None,
) -> dict[int, list[int]]:
    score = compute_expert_scores(stats, criterion=criterion, sources=sources)
    num_layers, num_experts = score.shape
    if not (1 <= keep <= num_experts):
        raise ValueError(f"keep={keep} out of range [1, {num_experts}]")
    return {li: sorted(score[li].topk(keep).indices.tolist()) for li in range(num_layers)}


def print_reap_diagnostics(stats: dict[str, Any]) -> None:
    cnt = stats["count"].sum(dim=0)
    score_reap = compute_expert_scores(stats, criterion="reap")
    score_rsum = compute_expert_scores(stats, criterion="rsum")
    E = int(stats["num_experts"])
    L = int(stats["num_layers"])
    print(f"[reap-diag] {L} layers x {E} experts | tokens={stats['n_tokens']}", flush=True)
    for k in (192, 160, 128):
        if k >= E:
            continue
        cov_reap, cov_rsum = [], []
        for li in range(L):
            tot = float(cnt[li].sum().item())
            if tot <= 0:
                continue
            top_reap = score_reap[li].topk(k).indices
            top_rsum = score_rsum[li].topk(k).indices
            cov_reap.append(float(cnt[li, top_reap].sum().item()) / tot)
            cov_rsum.append(float(cnt[li, top_rsum].sum().item()) / tot)
        print(
            f"  keep={k:3d}/{E} ({100*(1-k/E):4.1f}% pruned) | "
            f"mean routing coverage: reap={100*sum(cov_reap)/len(cov_reap):5.1f}% | "
            f"rsum={100*sum(cov_rsum)/len(cov_rsum):5.1f}%",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect balanced EN+ZH+Code+Reasoning REAP stats on Qwen4.")
    ap.add_argument("--model", required=True, help="Local HF model directory (e.g. Qwen4-35B-A3B-Heretic)")
    ap.add_argument("--data", type=Path, required=True, help="Path to save/load tokenized calibration sequences")
    ap.add_argument("--out", type=Path, help="Output path for reap_stats.pt")
    ap.add_argument("--build-only", action="store_true", help="Only build calibration data, skip GPU profiling")
    ap.add_argument("--per-domain", type=int, default=128, help="Calibration sequences per domain (4 domains)")
    ap.add_argument("--max-len", type=int, default=1024, help="Max token length per calibration sequence")
    ap.add_argument("--token-budget", type=int, default=4096, help="Max padded tokens per forward batch")
    ap.add_argument("--remote-dir", default="/content/remote", help="Dir containing qwen4_ara.py")
    args = ap.parse_args()

    if not args.data.exists():
        build_calibration_data(
            args.model,
            args.data,
            per_domain=args.per_domain,
            max_len=args.max_len,
        )
    if args.build_only:
        return
    if args.out is None:
        raise SystemExit("--out is required unless --build-only is set")

    if args.remote_dir and Path(args.remote_dir).is_dir():
        sys.path.insert(0, args.remote_dir)
    from qwen4_ara import load_qwen4_model_and_tokenizer

    data = torch.load(args.data, map_location="cpu", weights_only=False)
    t0 = time.time()
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model, tok = load_qwen4_model_and_tokenizer(args.model, dtype=dtype)
    print(f"[reap-collect] Loaded {args.model} in {time.time() - t0:.1f}s", flush=True)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stats = collect_reap_stats_on_model(model, int(pad_id), data["calib"], token_budget=args.token_budget)
    stats["model"] = str(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stats, args.out)
    print_reap_diagnostics(stats)
    print(f"[reap-collect] Saved stats -> {args.out}", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
