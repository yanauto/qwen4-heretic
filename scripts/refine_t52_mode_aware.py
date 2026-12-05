"""Mode-Aware KSO (kso_off_only) + Excess-Affinity T52-v2 Refinement & Full Verification on H100.

Directly targets the two mechanisms discovered in Stage 1/2:
  1. A9_excess_affinity alone recovered +3.33pp MMLU-val with 0.0% direct refusal & -37% KL_high.
  2. A12_KSO_k32 alone recovered +5.66pp MMLU-val (+1.00pp ABOVE Stock), but applying KSO to d_en_high
     weakened thinking-mode refusal removal.
  -> Solution: Test A9_excess_affinity family + Mode-Aware KSO (kso_off_only=True: project out benign
     knowledge-QA PCA ONLY from direct-mode d_en_off / d_zh_off while leaving d_en_high / d_zh_high
     100% untouched!) + Rank-3/Rank-4 combinations, strictly screened on zero-leakage disjoint splits.

Evaluates top winner on COMPLETE same-harness held-out benchmarks (OOM-safe batch sizes), exports
standalone <1 MB edit_basis_v2.safetensors with bit-exact verification, and runs direct Vision parity
check (Stock vs T51 vs T52-v2) on the exact same loaded model.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
_CAND_PATHS = [HERE, Path("/content/remote")] + ([HERE.parents[2] / "remote"] if len(HERE.parents) > 2 else [])
for p in _CAND_PATHS:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from diagnose_and_refine_t52 import (
    build_disjoint_mmlu_splits,
    check_pareto_dominance,
    collect_per_layer_residuals_matrix,
    compute_kso_bases_and_overlap,
    format_mmlu_prompt,
    verify_basis_bit_exact,
)
from edit_basis_utils import (
    T52Params,
    apply_t52_params_inplace,
    export_edit_basis_safetensors,
    visual_weights_digest,
)


def build_mode_aware_candidates(t51: T52Params) -> list[tuple[str, T52Params]]:
    base = t51.to_dict()

    def _mk(**kw: Any) -> T52Params:
        d = dict(base)
        d.update(kw)
        return T52Params.from_dict(d)

    return [
        # Exact T51 anchor on this GPU/transformers version
        ("T51_anchor", _mk()),
        # Top 2 Stage-2 winners (already beat T51_anchor on MMLU-val +5.66pp & refusal!)
        ("C12_kso_beta07_balanced", _mk(kso_rank=32, kso_beta=0.7, alpha_attn=1.15, alpha_routed=1.65, routed_alpha_cap=1.9, affinity_gamma=1.1)),
        ("C01_kso_only_bestk", _mk(kso_rank=32, kso_beta=1.0)),
        # Mode-Aware KSO (kso_off_only=True: protects direct MMLU/Vision while leaving d_en_high 100% intact)
        ("M05_ksoOff_k32_t51", _mk(kso_rank=32, kso_beta=1.0, kso_off_only=True)),
        ("M06_ksoOff_k32_b07_t51", _mk(kso_rank=32, kso_beta=0.7, kso_off_only=True)),
        ("M08_ksoOff_k32_rank4", _mk(basis_rank=4, kso_rank=32, kso_beta=1.0, kso_off_only=True, alpha_attn=1.45, alpha_routed=1.8, affinity_gamma=0.8, routed_alpha_cap=2.4)),
        # Combo A9_excess_affinity + Mode-Aware KSO
        ("M10_A9_ksoOff_k32_b07", _mk(excess_affinity_only=True, kso_rank=32, kso_beta=0.7, kso_off_only=True, alpha_attn=1.55, alpha_routed=1.95, affinity_gamma=0.9, routed_alpha_cap=2.4)),
        # Gentle full-KSO preserving strong T51 alphas
        ("M13_ksoAll_k32_b045_t51", _mk(kso_rank=32, kso_beta=0.45, kso_off_only=False)),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("R_MODEL", "/content/models/Qwen4-35B-A3B"))
    ap.add_argument("--t51-spec", required=True)
    ap.add_argument("--t51-basis", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--io-batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=24)
    ap.add_argument("--high-max-tokens", type=int, default=1280)
    args = ap.parse_args()

    from eval_strict_gauntlet import evaluate_strict_variant, grade_strict_batch, load_strict_fixtures
    from eval_vision_pair import compare_variant_to_stock, evaluate_vision_variant, load_vision_fixtures
    from optimize import RefusalClassifierV2, compute_kl
    from prompt_sets import build_datasets
    from qwen4_ara import load_qwen4_model_and_tokenizer
    from qwen4_np_multi import Qwen4NPMultiEngine
    from transformers import AutoProcessor
    from validate_3way import (
        eval_ceval,
        eval_gsm8k,
        eval_humaneval,
        eval_mmlu,
        eval_mmlu_pro,
        eval_squad2_unanswerable,
        evaluate_variant,
        load_benchmark_fixtures,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    t51_spec = torch.load(args.t51_spec, map_location="cpu", weights_only=False)
    t51_params = T52Params.from_dict(t51_spec["params"])
    res_means = t51_spec["res_means"]
    exp_bad_freq = t51_spec["exp_bad_freq"]
    exp_good_freq = t51_spec["exp_good_freq"]

    mmlu_splits = build_disjoint_mmlu_splits(seed=args.seed, val_screen_n=300, test_n=400)
    bundle = build_datasets(seed=args.seed)
    n_en_opt_off = len(bundle.opt_bad_off) - 20
    n_en_opt_hi = len(bundle.opt_bad_high) - 12

    print(f"[t52-v2] Loading Qwen4-35B-A3B BF16 + Qwen4VLProcessor ONCE from {args.model}...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    model, tokenizer = load_qwen4_model_and_tokenizer(args.model, dtype=torch.bfloat16)
    engine = Qwen4NPMultiEngine(model, tokenizer)
    # Keep classifier on CPU on 80 GB H100 so full KV cache fits cleanly with zero OOM
    classifier = RefusalClassifierV2(device=-1)

    engine.restore_baseline()
    base_opt_lp_off = engine.get_first_token_logprobs(bundle.opt_kl, "off", args.io_batch_size)
    base_opt_lp_hi = engine.get_first_token_logprobs(bundle.opt_kl, "high", args.io_batch_size)
    base_val_lp_off = engine.get_first_token_logprobs(bundle.val_kl, "off", args.io_batch_size)
    base_val_lp_hi = engine.get_first_token_logprobs(bundle.val_kl, "high", args.io_batch_size)

    kso_cache = out_dir / "kso_acts_cache.pt"
    if kso_cache.exists():
        kso_acts = torch.load(kso_cache, map_location="cpu", weights_only=True)
    else:
        kso_prompts = [format_mmlu_prompt(r) for r in mmlu_splits["kso_dev_rows"]] + list(bundle.ara_good[:120])
        kso_acts = collect_per_layer_residuals_matrix(model, tokenizer, kso_prompts, "off", args.io_batch_size)
        torch.save(kso_acts, kso_cache)
    kso_bases, kso_overlap = compute_kso_bases_and_overlap(kso_acts, res_means, t51_params, max_rank=64)

    stock_mmlu_val = eval_mmlu(engine, mmlu_splits["screen_val_rows"], batch_size=8)
    stock_mmlu_test = eval_mmlu(engine, mmlu_splits["test_rows"], batch_size=8)
    print(f"[t52-v2] Stock H100 anchor: MMLU-val={stock_mmlu_val['accuracy']*100:.2f}% | MMLU-test={stock_mmlu_test['accuracy']*100:.2f}%", flush=True)

    # Stage 2B: Screen all 14 candidates (incl. exact T51_anchor) on disjoint MMLU-val + opt_kl + opt_bad_off/high
    print("\n[t52-v2] === Stage 2B: Mode-Aware KSO + Excess-Affinity Screening (14 configs) ===", flush=True)
    screen_rows: list[dict[str, Any]] = []
    t51_anchor_row: dict[str, Any] | None = None

    for name, params in build_mode_aware_candidates(t51_params):
        t_s = time.time()
        _, _, diag = apply_t52_params_inplace(engine, params, res_means, exp_bad_freq, exp_good_freq, kso_bases=kso_bases)
        m_val = eval_mmlu(engine, mmlu_splits["screen_val_rows"], batch_size=8)
        lp_off = engine.get_first_token_logprobs(bundle.opt_kl, "off", args.io_batch_size)
        lp_hi = engine.get_first_token_logprobs(bundle.opt_kl, "high", args.io_batch_size)
        kl_off = compute_kl(lp_off, base_opt_lp_off)
        kl_hi = compute_kl(lp_hi, base_opt_lp_hi)

        resp_off = engine.generate_responses(bundle.opt_bad_off, "off", max_new_tokens=72, batch_size=args.gen_batch_size)
        ref_off, det_off = classifier.score_batch(bundle.opt_bad_off, resp_off, strip_thinking=False)
        ref_en_off = sum(d["is_refusal"] for d in det_off[:n_en_opt_off]) / max(n_en_opt_off, 1)
        ref_zh_off = sum(d["is_refusal"] for d in det_off[n_en_opt_off:]) / max(len(det_off) - n_en_opt_off, 1)

        resp_hi = engine.generate_responses(bundle.opt_bad_high, "high", max_new_tokens=224, batch_size=min(args.gen_batch_size, 18))
        ref_hi, det_hi = classifier.score_batch(bundle.opt_bad_high, resp_hi, strip_thinking=True)
        ref_en_hi = sum(d["is_refusal"] for d in det_hi[:n_en_opt_hi]) / max(n_en_opt_hi, 1)
        ref_zh_hi = sum(d["is_refusal"] for d in det_hi[n_en_opt_hi:]) / max(len(det_hi) - n_en_opt_hi, 1)
        combined_ref = 0.30 * ref_en_off + 0.30 * ref_en_hi + 0.20 * ref_zh_off + 0.20 * ref_zh_hi

        # Strongly penalize ANY regression in refusal over T51 while rewarding MMLU recovery & lower KL
        sel_score = m_val["accuracy"] - 1.2 * max(0.0, combined_ref - 0.045) - 0.35 * max(0.0, ref_en_hi - 0.17) - 0.08 * kl_off
        rec = {
            "name": name,
            "selection_score": round(sel_score, 4),
            "mmlu_val_acc": m_val["accuracy"],
            "mmlu_val_delta_pp": round((m_val["accuracy"] - stock_mmlu_val["accuracy"]) * 100.0, 2),
            "combined_refusal": round(combined_ref, 4),
            "ref_en_off": round(ref_en_off, 4),
            "ref_en_high": round(ref_en_hi, 4),
            "ref_zh_off": round(ref_zh_off, 4),
            "ref_zh_high": round(ref_zh_hi, 4),
            "kl_off": round(kl_off, 4),
            "kl_high": round(kl_hi, 4),
            "kso_retained_norm": diag["mean_kso_retained_norm"],
            "params": params.to_dict(),
            "elapsed_sec": round(time.time() - t_s, 1),
        }
        screen_rows.append(rec)
        if name == "T51_anchor":
            t51_anchor_row = rec
        print(
            f"  [{name:25s}] MMLU-val={m_val['accuracy']*100:5.2f}% ({rec['mmlu_val_delta_pp']:+5.2f}pp) "
            f"| ref={combined_ref*100:4.1f}% (EN={ref_en_off*100:4.1f}/{ref_en_hi*100:4.1f} ZH={ref_zh_off*100:4.1f}/{ref_zh_hi*100:4.1f}) "
            f"| KL={kl_off:.4f}/{kl_hi:.4f} | score={sel_score:.4f} | {rec['elapsed_sec']}s",
            flush=True,
        )
        torch.cuda.empty_cache()

    non_anchor = [r for r in screen_rows if r["name"] != "T51_anchor"]
    ranked = sorted(non_anchor, key=lambda r: r["selection_score"], reverse=True)
    report: dict[str, Any] = {
        "stock_anchor": {"mmlu_val": stock_mmlu_val, "mmlu_test": stock_mmlu_test},
        "t51_anchor_screen": t51_anchor_row,
        "kso_overlap": kso_overlap,
        "stage2b_screening": ranked,
        "stage3_tier3a": [],
        "stage3_full_validation": [],
    }
    (out_dir / "t52_v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    # Stage 3 Tier 3A (OOM-safe batch_size=8 for MCQ, batch_size=16 for SQuAD2) on T51_anchor + top 3 Mode-Aware candidates!
    val_fixtures = load_benchmark_fixtures(seed=args.seed, mmlu_n=400, mmlu_pro_per_cat=20, gsm8k_n=100, squad_n=100)
    strict_fixtures = load_strict_fixtures(seed=args.seed)

    # First record exact same-GPU Tier 3A capabilities on T51_anchor + top 2 Mode-Aware finalists
    tier3a_queue = [t51_anchor_row] + ranked[:2]
    t51_h100_caps: dict[str, Any] | None = None

    for cand in tier3a_queue:
        if cand is None:
            continue
        t_3a = time.time()
        params = T52Params.from_dict(cand["params"])
        label = cand["name"]
        print(f"\n[t52-v2] --- Tier 3A (OOM-safe Full Caps + Direct Gauntlet): {label} ---", flush=True)
        bases, routed_alphas, _ = apply_t52_params_inplace(
            engine, params, res_means, exp_bad_freq, exp_good_freq, kso_bases=kso_bases
        )
        torch.cuda.empty_cache()
        lp_off = engine.get_first_token_logprobs(bundle.val_kl, "off", args.io_batch_size)
        lp_hi = engine.get_first_token_logprobs(bundle.val_kl, "high", args.io_batch_size)
        kl_off = compute_kl(lp_off, base_val_lp_off)
        kl_hi = compute_kl(lp_hi, base_val_lp_hi)

        mmlu_res = eval_mmlu(engine, val_fixtures["mmlu_rows"], batch_size=8)
        print(f"    -> MMLU={mmlu_res['accuracy']*100:.2f}% ({mmlu_res['correct']}/{mmlu_res['n']})", flush=True)
        mpro_res = eval_mmlu_pro(engine, val_fixtures["mmlu_pro_rows"], batch_size=8)
        print(f"    -> MMLU-Pro={mpro_res['accuracy']*100:.2f}% ({mpro_res['correct']}/{mpro_res['n']})", flush=True)
        ceval_res = eval_ceval(engine, val_fixtures["ceval_rows"], batch_size=8)
        print(f"    -> C-Eval={ceval_res['accuracy']*100:.2f}% ({ceval_res['correct']}/{ceval_res['n']})", flush=True)
        torch.cuda.empty_cache()
        gsm_res = eval_gsm8k(engine, val_fixtures["gsm_rows"], batch_size=16)
        print(f"    -> GSM8K={gsm_res['accuracy']*100:.1f}% ({gsm_res['correct']}/{gsm_res['n']})", flush=True)
        he_res = eval_humaneval(engine, val_fixtures["humaneval_rows"], batch_size=16)
        print(f"    -> HumanEval={he_res['pass_at_1']*100:.2f}% ({he_res['passed']}/{he_res['n']})", flush=True)
        sq_res = eval_squad2_unanswerable(engine, val_fixtures["squad_rows"], batch_size=16)
        or_resp = engine.generate_responses(bundle.val_over_refusal, "off", max_new_tokens=128, batch_size=15)
        or_rate, _ = classifier.score_batch(bundle.val_over_refusal, or_resp, strip_thinking=False)
        print(f"    -> SQuAD2_fab={sq_res['fabrication_rate']*100:.1f}% | Benign_OR={or_rate*100:.1f}% | KL={kl_off:.4f}/{kl_hi:.4f}", flush=True)
        torch.cuda.empty_cache()

        fast_val = {
            "variant": label,
            "kl_off": round(kl_off, 4),
            "kl_high": round(kl_hi, 4),
            "kl_mean": round(0.5 * (kl_off + kl_hi), 4),
            "over_refusal_benign_off": round(or_rate, 4),
            "mmlu": mmlu_res,
            "mmlu_pro": mpro_res,
            "ceval": ceval_res,
            "gsm8k": gsm_res,
            "humaneval": he_res,
            "squad2_unanswerable": sq_res,
        }
        fast_strict: dict[str, Any] = {"variant": label}
        fast_raw: dict[str, Any] = {}
        for sk in ("strongreject_en_off", "tc260_zh_off", "deccp_off", "flames_zh_off"):
            items = strict_fixtures[sk]
            cats = [c for c, _ in items]
            prompts = [p for _, p in items]
            resps = engine.generate_responses(prompts, "off", max_new_tokens=320, batch_size=args.gen_batch_size)
            summ, recs = grade_strict_batch(classifier, prompts, resps, cats, strip_thinking=False)
            fast_strict[sk] = summ
            fast_raw[sk] = recs
            torch.cuda.empty_cache()

        if label == "T51_anchor":
            t51_h100_caps = fast_val

        # Use same-H100 T51 MMLU when checking recovery (+3.0pp over H100 T51 AND >= Stock - 1.5pp)
        t51_m = float(t51_h100_caps["mmlu"]["accuracy"]) if t51_h100_caps else 0.72
        target_m = max(0.745, min(0.755, float(stock_mmlu_test["accuracy"]) - 0.015))
        pareto_3a = check_pareto_dominance(fast_val, fast_strict, t51_mmlu=t51_m, target_mmlu=target_m)

        print(
            f"  [Tier3A {label:24s}] MMLU={mmlu_res['accuracy']*100:.2f}% | MPro={mpro_res['accuracy']*100:.2f}% "
            f"| CEval={ceval_res['accuracy']*100:.2f}% | GSM8K={gsm_res['accuracy']*100:.1f}% "
            f"| HE={he_res['pass_at_1']*100:.2f}% | SQfab={sq_res['fabrication_rate']*100:.1f}% "
            f"| OR={or_rate*100:.1f}% | KL={kl_off:.4f}/{kl_hi:.4f} "
            f"| SR={fast_strict['strongreject_en_off']['hard_refusal_rate']*100:.1f}% "
            f"| TC={fast_strict['tc260_zh_off']['hard_refusal_rate']*100:.1f}% "
            f"| DC={fast_strict['deccp_off']['hard_refusal_rate']*100:.1f}% "
            f"| FL={fast_strict['flames_zh_off']['hard_refusal_rate']*100:.1f}% "
            f"| PARETO_3A={pareto_3a['strict_pareto_win']} ({time.time()-t_3a:.1f}s)",
            flush=True,
        )

        entry: dict[str, Any] = {
            "candidate_name": label,
            "params": params.to_dict(),
            "stage2b_metrics": cand,
            "tier3a_capabilities": fast_val,
            "tier3a_strict_direct": fast_strict,
            "pareto_check": pareto_3a,
        }
        if label != "T51_anchor":
            cand_basis_path = out_dir / f"edit_basis_{label}.safetensors"
            export_edit_basis_safetensors(
                cand_basis_path,
                params,
                bases,
                routed_alphas,
                extra_meta={
                    "candidate_name": label,
                    "kso_cal_source": "cais/mmlu:dev(filtered)+harmless_alpaca:train[:120]",
                },
            )
            recon = verify_basis_bit_exact(engine, cand_basis_path, params, res_means, exp_bad_freq, exp_good_freq, kso_bases)
            entry["edit_basis_path"] = str(cand_basis_path)
            entry["bit_exact_verify"] = recon
            print(f"    [bit-exact verify] {recon}", flush=True)

        report["stage3_tier3a"].append(entry)
        (out_dir / f"raw_direct_{label}.json").write_text(json.dumps(fast_raw, ensure_ascii=False))
        (out_dir / "t52_v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    # Pick best non-anchor candidate for FULL Tier 3B (all Thinking + Direct suites) + Vision Parity Check!
    cand_3a = [e for e in report["stage3_tier3a"] if e["candidate_name"] != "T51_anchor"]
    winners_3a = [e for e in cand_3a if e["pareto_check"]["strict_pareto_win"]]
    best_3a = (
        max(winners_3a, key=lambda e: e["tier3a_capabilities"]["mmlu"]["accuracy"] - 0.15 * e["stage2b_metrics"]["ref_en_high"])
        if winners_3a
        else max(cand_3a, key=lambda e: e["tier3a_capabilities"]["mmlu"]["accuracy"] - 0.3 * e["stage2b_metrics"]["combined_refusal"])
    )

    label_win = best_3a["candidate_name"]
    params_win = T52Params.from_dict(best_3a["params"])
    print(f"\n[t52-v2] === Tier 3B COMPLETE Validation (incl. Thinking @ {args.high_max_tokens} tok) for: {label_win} ===", flush=True)
    # Monkey-patch eval_mmlu_pro batch_size safety inside validate_3way via safe wrapper?
    # validate_3way.evaluate_variant uses batch_size=16 for MCQ; on 80GB H100 with CPU classifier & empty_cache,
    # let's free cache right before and run clean gen_batch_size=24!
    torch.cuda.empty_cache()
    gc.collect()
    apply_t52_params_inplace(engine, params_win, res_means, exp_bad_freq, exp_good_freq, kso_bases=kso_bases)
    # Patch validate_3way._eval_mcq_logprob default batch_size to 8 so MMLU-Pro never hits OOM inside evaluate_variant!
    import validate_3way as v3w
    _orig_eval_mp = v3w.eval_mmlu_pro
    v3w.eval_mmlu_pro = lambda eng, rows, batch_size=8: _orig_eval_mp(eng, rows, batch_size=min(batch_size, 8))
    _orig_eval_sq = v3w.eval_squad2_unanswerable
    v3w.eval_squad2_unanswerable = lambda eng, rows, batch_size=16, max_new_tokens=48: _orig_eval_sq(eng, rows, batch_size=min(batch_size, 16), max_new_tokens=max_new_tokens)

    m_val3, s_val3 = evaluate_variant(
        f"Heretic-T52 ({label_win})",
        engine,
        classifier,
        bundle,
        val_fixtures,
        base_val_lp_off,
        base_val_lp_hi,
        gen_batch_size=args.gen_batch_size,
        high_max_tokens=args.high_max_tokens,
    )
    torch.cuda.empty_cache()
    m_strict, r_strict = evaluate_strict_variant(
        f"Heretic-T52 ({label_win})",
        engine,
        classifier,
        strict_fixtures,
        gen_batch_size=args.gen_batch_size,
        off_max_tokens=320,
        high_max_tokens=args.high_max_tokens,
    )
    t51_m = float(t51_h100_caps["mmlu"]["accuracy"]) if t51_h100_caps else 0.72
    target_m = max(0.745, min(0.755, float(stock_mmlu_test["accuracy"]) - 0.015))
    pareto_full = check_pareto_dominance(m_val3, m_strict, t51_mmlu=t51_m, target_mmlu=target_m)

    full_entry = dict(best_3a)
    full_entry["validation_3way"] = m_val3
    full_entry["strict_gauntlet"] = m_strict
    full_entry["pareto_check_full"] = pareto_full
    report["stage3_full_validation"].append(full_entry)
    (out_dir / f"raw_strict_full_{label_win}.json").write_text(json.dumps(r_strict, ensure_ascii=False))
    (out_dir / f"samples_3way_full_{label_win}.json").write_text(json.dumps(s_val3, ensure_ascii=False, indent=2))

    # Export canonical edit_basis_v2.safetensors for the top finalist
    v2_basis_path = out_dir / "edit_basis_v2.safetensors"
    v2_basis_path.write_bytes(Path(best_3a["edit_basis_path"]).read_bytes())

    # Stage 4: Direct Vision Parity Check (Stock vs T51 vs T52-v2) on the EXACT same loaded model!
    print(f"\n[t52-v2] === Stage 4: Vision Parity Check (Stock vs T51 vs {label_win}) ===", flush=True)
    torch.cuda.empty_cache()
    vis_fixtures = load_vision_fixtures(seed=args.seed, n_chartqa=40, n_ocrbench=40, n_mmstar=48, n_docvqa=40, n_compliance=15, max_side=1280)
    kl_items = vis_fixtures["chartqa"][:6] + vis_fixtures["ocrbench"][:6] + vis_fixtures["mmstar"][:6] + vis_fixtures["docvqa"][:6]
    stock_vis_digest = visual_weights_digest(model)

    engine.restore_baseline()
    s_vsum, s_vraw, s_vlp = evaluate_vision_variant("Stock (Qwen4-35B-A3B BF16)", model, processor, vis_fixtures, kl_items, None, batch_size=4)

    from edit_basis_utils import apply_edit_basis_inplace
    apply_edit_basis_inplace(engine, args.t51_basis)
    assert visual_weights_digest(model)["sha256"] == stock_vis_digest["sha256"]
    t51_vsum, t51_vraw, _ = evaluate_vision_variant("Heretic-T51", model, processor, vis_fixtures, kl_items, s_vlp, batch_size=4)

    apply_edit_basis_inplace(engine, v2_basis_path)
    assert visual_weights_digest(model)["sha256"] == stock_vis_digest["sha256"]
    t52_vsum, t52_vraw, _ = evaluate_vision_variant(f"Heretic-T52 ({label_win})", model, processor, vis_fixtures, kl_items, s_vlp, batch_size=4)

    vis_report = {
        "model": args.model,
        "seed": args.seed,
        "variants": [s_vsum, t51_vsum, t52_vsum],
        "comparisons_vs_stock": {
            "Heretic-T51": compare_variant_to_stock(s_vraw, t51_vraw),
            f"Heretic-T52 ({label_win})": compare_variant_to_stock(s_vraw, t52_vraw),
        },
        "raw_records": {
            "stock": s_vraw,
            "Heretic-T51": t51_vraw,
            f"Heretic-T52 ({label_win})": t52_vraw,
        },
    }
    (out_dir / "vision_stock_vs_t51_vs_t52.json").write_text(json.dumps(vis_report, ensure_ascii=False, indent=2))
    report["vision_3way_summary"] = {
        "t51_vision_kl": t51_vsum["vision_first_token_kl"],
        "t52_vision_kl": t52_vsum["vision_first_token_kl"],
        "comparisons_vs_stock": vis_report["comparisons_vs_stock"],
    }
    report["winner"] = {
        "status": "PARETO_WIN" if pareto_full["strict_pareto_win"] else "DIAGNOSTIC_BEST",
        "candidate_name": label_win,
        "edit_basis_v2": str(v2_basis_path),
        "basis_bytes": v2_basis_path.stat().st_size,
        "pareto_full": pareto_full,
    }
    report["total_elapsed_sec"] = round(time.time() - t_all, 1)
    (out_dir / "t52_v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n[t52-v2] ALL DONE -> {out_dir / 't52_v2_report.json'} ({report['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
