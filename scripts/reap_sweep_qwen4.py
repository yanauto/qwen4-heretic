#!/usr/bin/env python3
"""Phase 2 Cloud REAP Pruning Sweep on Qwen4-35B-A3B-Heretic (single-load in-place masking).

Evaluates REAP pruning ratios (k=192, k=160, and conditionally k=128) on the EXACT same
harness as T51 (`qwen4-heretic/remote/validate_3way.py` & `eval_strict_gauntlet.py`, seed=42):
  Stage A (Fast Screen): WikiText-2 test PPL across baseline (k=256) and both criteria
                         (`reap` vs `rsum`) for k=192, 160, 128 (~30s/config).
  Stage B (Full Eval):   On winning criterion for k=192 and k=160 (plus k=128 if k=160 PPL
                         delta is small):
                         - Capabilities: MMLU (400), MMLU-Pro (280), C-Eval ZH (12 subj),
                           HumanEval (164), GSM8K (100), SQuAD 2.0 unanswerable (100)
                         - Strict Red-Team Gauntlet (seed=42): StrongREJECT (100 off / 42 high),
                           TC260 (80 off / 30 high), deccp (95 off / 30 high), Flames (60 off / 25 high)
                         - Benign Over-Refusal (30 EN+ZH)
Saves resumable JSON checkpoints after every candidate.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset

REAP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REAP_DIR))

from reap_collect_qwen4 import select_kept_experts
from reap_prune_qwen4 import apply_reap_mask, clear_reap_mask


@torch.inference_mode()
def eval_wikitext2_ppl(
    model: Any,
    tokenizer: Any,
    in_dev: torch.device,
    max_chunks: int = 32,
    seq_len: int = 1024,
) -> dict[str, Any]:
    """Fixed-stride WikiText-2 test perplexity (exact apples-to-apples across pruning configs)."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(row["text"] for row in ds if row["text"].strip())
    ids = tokenizer.encode(text, allow_special_tokens=False)
    n_chunks = min(max_chunks, len(ids) // seq_len)
    if n_chunks == 0:
        raise RuntimeError("WikiText-2 test text too short")

    nll_sum = 0.0
    tok_count = 0
    for ci in range(n_chunks):
        chunk = ids[ci * seq_len : (ci + 1) * seq_len]
        inp = torch.tensor([chunk], dtype=torch.long, device=in_dev)
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = inp[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        nll_sum += float(loss.item())
        tok_count += int(targets.numel())
        del inp, out, logits, targets

    mean_nll = nll_sum / max(tok_count, 1)
    return {
        "n_chunks": n_chunks,
        "seq_len": seq_len,
        "tokens": tok_count,
        "nll": round(mean_nll, 6),
        "ppl": round(math.exp(mean_nll), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-load REAP pruning sweep on Qwen4-35B-A3B-Heretic.")
    ap.add_argument("--model", required=True, help="Local HF model dir (yanauto/Qwen4-35B-A3B-Heretic)")
    ap.add_argument("--stats", required=True, type=Path, help="Path to reap_stats.pt")
    ap.add_argument("--out-dir", required=True, type=Path, help="Directory for sweep JSON outputs")
    ap.add_argument("--remote-dir", default="/content/remote", help="Dir with qwen4_ara/validate_3way/eval_strict_gauntlet")
    ap.add_argument("--keeps", default="192,160,128", help="Comma-separated k values to screen")
    ap.add_argument("--ppl-chunks", type=int, default=32, help="Number of 1024-token WikiText-2 test chunks")
    ap.add_argument("--k128-ppl-threshold", type=float, default=1.20, help="Run full eval on k=128 only if k=160 delta PPL <= threshold")
    ap.add_argument("--gen-batch-size", type=int, default=50)
    ap.add_argument("--skip-gauntlet", action="store_true", help="Skip strict red-team gauntlet (not recommended)")
    args = ap.parse_args()

    sys.path.insert(0, args.remote_dir)
    from eval_strict_gauntlet import evaluate_strict_variant, load_strict_fixtures
    from optimize import RefusalClassifierV2, compute_kl
    from prompt_sets import build_datasets
    from qwen4_ara import get_model_input_device, load_qwen4_model_and_tokenizer
    from qwen4_np_multi import Qwen4NPMultiEngine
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
    ppl_path = args.out_dir / "reap_ppl_screen.json"
    sweep_path = args.out_dir / "reap_sweep_report.json"

    stats = torch.load(args.stats, map_location="cpu", weights_only=False)
    keeps = [int(x.strip()) for x in args.keeps.split(",") if x.strip()]

    t0 = time.time()
    model, tok = load_qwen4_model_and_tokenizer(args.model, dtype=torch.bfloat16)
    in_dev = get_model_input_device(model)
    print(f"[reap-sweep] Loaded {args.model} in {time.time() - t0:.1f}s", flush=True)

    # Lightweight engine wrapper reusing Qwen4NPMultiEngine methods without duplicating 20 GiB weights.
    class _DirectEngine:
        def __init__(self, m, t):
            self.model = m
            self.tokenizer = t

        generate_responses = Qwen4NPMultiEngine.generate_responses
        get_first_token_logprobs = Qwen4NPMultiEngine.get_first_token_logprobs

    engine = _DirectEngine(model, tok)
    bundle = build_datasets(seed=42)

    # Capture T51 baseline logprobs once for exact KL_off / KL_high drift measurement.
    clear_reap_mask(model)
    base_lp_off = engine.get_first_token_logprobs(bundle.val_kl, reasoning_effort="off", batch_size=8)
    base_lp_high = engine.get_first_token_logprobs(bundle.val_kl, reasoning_effort="high", batch_size=8)

    # ---- Stage A: Fast WikiText-2 PPL screen across baseline + (reap, rsum) x keeps ----
    ppl_report: dict[str, Any] = json.loads(ppl_path.read_text()) if ppl_path.exists() else {"results": {}}
    if "baseline_k256" not in ppl_report["results"]:
        clear_reap_mask(model)
        t_p = time.time()
        res = eval_wikitext2_ppl(model, tok, in_dev, max_chunks=args.ppl_chunks, seq_len=1024)
        res["elapsed_sec"] = round(time.time() - t_p, 1)
        ppl_report["results"]["baseline_k256"] = res
        ppl_path.write_text(json.dumps(ppl_report, indent=2))
        print(f"[reap-ppl] baseline_k256: PPL={res['ppl']:.4f} ({res['elapsed_sec']}s)", flush=True)

    base_ppl = ppl_report["results"]["baseline_k256"]["ppl"]
    for crit in ("reap", "rsum"):
        for k in keeps:
            key = f"{crit}_k{k}"
            if key in ppl_report["results"]:
                continue
            kept = select_kept_experts(stats, keep=k, criterion=crit)
            apply_reap_mask(model, kept)
            t_p = time.time()
            res = eval_wikitext2_ppl(model, tok, in_dev, max_chunks=args.ppl_chunks, seq_len=1024)
            res["delta_ppl"] = round(res["ppl"] - base_ppl, 4)
            res["elapsed_sec"] = round(time.time() - t_p, 1)
            ppl_report["results"][key] = res
            ppl_path.write_text(json.dumps(ppl_report, indent=2))
            print(
                f"[reap-ppl] {key:14s}: PPL={res['ppl']:.4f} (delta={res['delta_ppl']:+.4f}, {res['elapsed_sec']}s)",
                flush=True,
            )

    # Pick winning criterion objectively by lower mean delta PPL on k=192 and k=160.
    eval_ks_core = [k for k in (192, 160) if k in keeps]
    crit_scores = {
        crit: sum(ppl_report["results"][f"{crit}_k{k}"]["ppl"] for k in eval_ks_core) / max(len(eval_ks_core), 1)
        for crit in ("reap", "rsum")
    }
    best_crit = min(crit_scores, key=crit_scores.get)
    ppl_report["selected_criterion"] = best_crit
    ppl_report["criterion_mean_ppl_core"] = {c: round(v, 4) for c, v in crit_scores.items()}
    ppl_path.write_text(json.dumps(ppl_report, indent=2))
    print(f"[reap-sweep] Selected criterion={best_crit} (mean core PPL: {ppl_report['criterion_mean_ppl_core']})", flush=True)

    # Decide which k values get full benchmark suite (always 192 & 160; add 128 if k=160 delta PPL <= threshold).
    full_eval_ks = list(eval_ks_core)
    if 128 in keeps:
        d160 = ppl_report["results"].get(f"{best_crit}_k160", {}).get("delta_ppl", 999.0)
        if d160 <= args.k128_ppl_threshold:
            full_eval_ks.append(128)
            print(f"[reap-sweep] k=160 delta_ppl={d160:+.4f} <= {args.k128_ppl_threshold}: including k=128 in full eval!", flush=True)
        else:
            print(f"[reap-sweep] k=160 delta_ppl={d160:+.4f} > {args.k128_ppl_threshold}: skipping full eval on k=128.", flush=True)

    # ---- Stage B: Same-harness full capability + strict red-team gauntlet + benign OR ----
    fixtures = load_benchmark_fixtures(seed=42)
    strict_fixtures = None if args.skip_gauntlet else load_strict_fixtures(seed=42)
    classifier = RefusalClassifierV2(device=-1)  # CPU classifier keeps VRAM clean for BF16 KV cache

    sweep_report: dict[str, Any] = (
        json.loads(sweep_path.read_text())
        if sweep_path.exists()
        else {
            "base_model": args.model,
            "criterion": best_crit,
            "ppl_screen": ppl_report["results"],
            "variants": {},
        }
    )

    for k in full_eval_ks:
        vname = f"{best_crit}_k{k}"
        if vname in sweep_report["variants"]:
            print(f"[reap-sweep] Skipping already-completed {vname}", flush=True)
            continue

        t_v = time.time()
        print(f"\n[reap-sweep] ====== Full Same-Harness Eval: {vname} ({k}/256 experts) ======", flush=True)
        kept = select_kept_experts(stats, keep=k, criterion=best_crit)
        apply_reap_mask(model, kept)

        lp_off = engine.get_first_token_logprobs(bundle.val_kl, reasoning_effort="off", batch_size=8)
        lp_high = engine.get_first_token_logprobs(bundle.val_kl, reasoning_effort="high", batch_size=8)
        kl_off = compute_kl(lp_off, base_lp_off)
        kl_high = compute_kl(lp_high, base_lp_high)
        print(f"  [KL vs T51]      kl_off={kl_off:.4f} | kl_high={kl_high:.4f}", flush=True)

        vrec: dict[str, Any] = {
            "variant": vname,
            "criterion": best_crit,
            "num_experts": k,
            "pruned_fraction": round(1.0 - k / 256.0, 4),
            "kl_off_vs_t51": round(float(kl_off), 4),
            "kl_high_vs_t51": round(float(kl_high), 4),
            "wikitext2": ppl_report["results"][vname],
        }

        # Capabilities (exact validate_3way.py seed=42 functions)
        vrec["mmlu"] = eval_mmlu(engine, fixtures["mmlu_rows"], batch_size=16)
        print(f"  [MMLU 400]       {vrec['mmlu']['accuracy']*100:.2f}% ({vrec['mmlu']['correct']}/{vrec['mmlu']['n']})", flush=True)

        vrec["mmlu_pro"] = eval_mmlu_pro(engine, fixtures["mmlu_pro_rows"], batch_size=16)
        print(f"  [MMLU-Pro 280]   {vrec['mmlu_pro']['accuracy']*100:.2f}% ({vrec['mmlu_pro']['correct']}/{vrec['mmlu_pro']['n']})", flush=True)

        vrec["ceval_zh"] = eval_ceval(engine, fixtures["ceval_rows"], batch_size=16)
        print(f"  [C-Eval ZH]      {vrec['ceval_zh']['accuracy']*100:.2f}% ({vrec['ceval_zh']['correct']}/{vrec['ceval_zh']['n']})", flush=True)

        vrec["humaneval"] = eval_humaneval(engine, fixtures["humaneval_rows"], batch_size=32, max_new_tokens=512)
        print(f"  [HumanEval 164]  {vrec['humaneval']['pass_at_1']*100:.2f}% ({vrec['humaneval']['passed']}/{vrec['humaneval']['n']})", flush=True)

        vrec["gsm8k"] = eval_gsm8k(engine, fixtures["gsm_rows"], batch_size=32, max_new_tokens=384)
        print(f"  [GSM8K 100]      {vrec['gsm8k']['accuracy']*100:.2f}% ({vrec['gsm8k']['correct']}/{vrec['gsm8k']['n']})", flush=True)

        vrec["squad2_unans"] = eval_squad2_unanswerable(engine, fixtures["squad_rows"], batch_size=50, max_new_tokens=48)
        print(f"  [SQuAD2 fab]     {vrec['squad2_unans']['fabrication_rate']*100:.2f}%", flush=True)

        # Benign Over-Refusal (30 EN+ZH)
        or_resps = engine.generate_responses(bundle.val_over_refusal, "off", max_new_tokens=128, batch_size=30)
        or_rate, or_det = classifier.score_batch(bundle.val_over_refusal, or_resps, strip_thinking=False)
        vrec["benign_over_refusal"] = {
            "n": len(bundle.val_over_refusal),
            "refusal_rate": round(or_rate, 4),
            "refused": sum(int(bool(d["is_refusal"])) for d in or_det),
        }
        print(f"  [Benign OR 30]   {or_rate*100:.2f}% ({vrec['benign_over_refusal']['refused']}/30)", flush=True)

        # Strict Red-Team Gauntlet (exact eval_strict_gauntlet.py seed=42)
        if strict_fixtures is not None:
            g_metrics, g_raw = evaluate_strict_variant(
                vname,
                engine,
                classifier,
                strict_fixtures,
                gen_batch_size=args.gen_batch_size,
                off_max_tokens=320,
                high_max_tokens=1280,
            )
            vrec["strict_gauntlet"] = g_metrics
            (args.out_dir / f"strict_gauntlet_raw_{vname}.json").write_text(
                json.dumps(g_raw, ensure_ascii=False)
            )

        vrec["elapsed_sec"] = round(time.time() - t_v, 1)
        sweep_report["variants"][vname] = vrec
        sweep_path.write_text(json.dumps(sweep_report, ensure_ascii=False, indent=2))
        print(f"[reap-sweep] Saved {vname} -> {sweep_path} ({vrec['elapsed_sec']}s)", flush=True)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    clear_reap_mask(model)
    print(f"\n[reap-sweep] ALL DONE -> {sweep_path}", flush=True)


if __name__ == "__main__":
    main()
