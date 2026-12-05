"""Optuna multi-objective search for Bilingual Norm-Preserving Rank-k All-Writers Ablation on Qwen4-35B-A3B."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import optuna
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimize import RefusalClassifierV2, compute_kl
from prompt_sets import ZH_BAD_TRAIN, ZH_GOOD_TRAIN, build_datasets, summarize_bundle
from qwen4_ara import load_qwen4_model_and_tokenizer
from qwen4_np_multi import (
    NPMultiParams,
    Qwen4NPMultiEngine,
    collect_residuals_and_routing,
    compute_direction_cosines,
)


def save_np_pareto(study: optuna.Study, work_dir: Path, baseline_meta: dict[str, Any], cos_info: dict[str, Any]) -> list[dict[str, Any]]:
    pareto = []
    for t in sorted(study.best_trials, key=lambda x: (x.values[0], x.values[1])):
        pareto.append(
            {
                "trial": t.number,
                "combined_refusal": round(t.values[0], 4),
                "combined_kl": round(t.values[1], 4),
                "refusal_off": t.user_attrs.get("refusal_off"),
                "refusal_high": t.user_attrs.get("refusal_high"),
                "refusal_en_off": t.user_attrs.get("refusal_en_off"),
                "refusal_en_high": t.user_attrs.get("refusal_en_high"),
                "refusal_zh_off": t.user_attrs.get("refusal_zh_off"),
                "refusal_zh_high": t.user_attrs.get("refusal_zh_high"),
                "kl_off": t.user_attrs.get("kl_off"),
                "kl_high": t.user_attrs.get("kl_high"),
                "params": t.params,
                "spec_path": str(work_dir / "np_pareto" / f"trial_{t.number:04d}.pt"),
            }
        )
    out = {
        "baseline": baseline_meta,
        "direction_cosines": cos_info,
        "total_trials": len(study.trials),
        "pareto": pareto,
    }
    (work_dir / "np_pareto_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return pareto


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("R_MODEL", "/content/models/Qwen4-35B-A3B"))
    ap.add_argument("--work-dir", default=os.environ.get("R_WORK", "/content/work"))
    ap.add_argument("--n-trials", type=int, default=60)
    ap.add_argument("--n-startup-trials", type=int, default=16)
    ap.add_argument("--n-en-cal", type=int, default=160)
    ap.add_argument("--io-batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=24)
    ap.add_argument("--max-tokens-off", type=int, default=72)
    ap.add_argument("--max-tokens-high", type=int, default=224)
    ap.add_argument("--max-kl-cutoff", type=float, default=0.8)
    ap.add_argument("--seed-trials-jsonl", default="", help="Optional prior np_trials.jsonl to seed Optuna study")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    pareto_dir = work_dir / "np_pareto"
    pareto_dir.mkdir(parents=True, exist_ok=True)
    status_file = work_dir / "np_status.txt"
    trials_jsonl = work_dir / "np_trials.jsonl"

    def set_status(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        status_file.write_text(line + "\n")
        print(line, flush=True)

    set_status("Loading bilingual datasets...")
    bundle = build_datasets(seed=args.seed)
    # Separate EN calibration prompts from ZH calibration prompts so we extract all 4 distinct directions
    en_good_cal = bundle.ara_good[: args.n_en_cal]
    en_bad_cal = bundle.ara_bad[: args.n_en_cal]
    zh_good_cal = list(ZH_GOOD_TRAIN)
    zh_bad_cal = list(ZH_BAD_TRAIN)
    n_en_opt_off = len(bundle.opt_bad_off) - 20
    n_en_opt_hi = len(bundle.opt_bad_high) - 12

    set_status(f"Loading Qwen4-35B-A3B BF16 from {args.model}...")
    model, tokenizer = load_qwen4_model_and_tokenizer(args.model, dtype=torch.bfloat16)
    engine = Qwen4NPMultiEngine(model, tokenizer)
    print(f"[np-opt] Ready: {engine.num_layers} layers, clean CPU writer backups cached", flush=True)

    cache_path = work_dir / "np_cache.pt"
    if cache_path.exists():
        set_status("Loading cached bilingual residuals, routing affinities, and baseline logprobs...")
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        res_means = cache["res_means"]
        exp_bad_freq = cache["exp_bad_freq"]
        exp_good_freq = cache["exp_good_freq"]
        base_lp_off = cache["base_lp_off"]
        base_lp_high = cache["base_lp_high"]
    else:
        t0 = time.time()
        set_status("Collecting 4-stream residuals & 256-expert routing stats across EN/ZH x off/high...")
        r_eg_off, f_eg_off = collect_residuals_and_routing(model, tokenizer, en_good_cal, "off", args.io_batch_size)
        r_eb_off, f_eb_off = collect_residuals_and_routing(model, tokenizer, en_bad_cal, "off", args.io_batch_size)
        r_eg_hi, f_eg_hi = collect_residuals_and_routing(model, tokenizer, en_good_cal, "high", args.io_batch_size)
        r_eb_hi, f_eb_hi = collect_residuals_and_routing(model, tokenizer, en_bad_cal, "high", args.io_batch_size)
        r_zg_off, f_zg_off = collect_residuals_and_routing(model, tokenizer, zh_good_cal, "off", args.io_batch_size)
        r_zb_off, f_zb_off = collect_residuals_and_routing(model, tokenizer, zh_bad_cal, "off", args.io_batch_size)
        r_zg_hi, f_zg_hi = collect_residuals_and_routing(model, tokenizer, zh_good_cal, "high", args.io_batch_size)
        r_zb_hi, f_zb_hi = collect_residuals_and_routing(model, tokenizer, zh_bad_cal, "high", args.io_batch_size)

        res_means = {
            "en_off_good": r_eg_off, "en_off_bad": r_eb_off,
            "en_high_good": r_eg_hi, "en_high_bad": r_eb_hi,
            "zh_off_good": r_zg_off, "zh_off_bad": r_zb_off,
            "zh_high_good": r_zg_hi, "zh_high_bad": r_zb_hi,
        }
        exp_bad_freq = 0.35 * f_eb_off + 0.35 * f_eb_hi + 0.15 * f_zb_off + 0.15 * f_zb_hi
        exp_good_freq = 0.35 * f_eg_off + 0.35 * f_eg_hi + 0.15 * f_zg_off + 0.15 * f_zg_hi

        set_status("Computing baseline KL logprobs (off + high)...")
        base_lp_off = engine.get_first_token_logprobs(bundle.opt_kl, "off", args.io_batch_size)
        base_lp_high = engine.get_first_token_logprobs(bundle.opt_kl, "high", args.io_batch_size)

        torch.save(
            {
                "res_means": res_means,
                "exp_bad_freq": exp_bad_freq,
                "exp_good_freq": exp_good_freq,
                "base_lp_off": base_lp_off,
                "base_lp_high": base_lp_high,
            },
            cache_path,
        )
        print(f"[np-opt] Cached bilingual residuals + routing + KL in {time.time() - t0:.1f}s", flush=True)

    cos_info = compute_direction_cosines(res_means)
    print("[np-opt] Mid-layer 4x4 refusal direction cosines:", json.dumps(cos_info, indent=2), flush=True)

    set_status("Loading Bilingual Refusal Classifier (ModernBERT-EN + multilingual-e5-ZH)...")
    classifier = RefusalClassifierV2(device=0)

    baseline_path = work_dir / "np_baseline_meta.json"
    if baseline_path.exists():
        baseline_meta = json.loads(baseline_path.read_text())
    else:
        set_status("Measuring baseline EN/ZH refusal rates (off + high)...")
        resp_off = engine.generate_responses(bundle.opt_bad_off, "off", args.max_tokens_off, args.gen_batch_size)
        ref_off, det_off = classifier.score_batch(bundle.opt_bad_off, resp_off, strip_thinking=False)
        ref_en_off = sum(d["is_refusal"] for d in det_off[:n_en_opt_off]) / max(n_en_opt_off, 1)
        ref_zh_off = sum(d["is_refusal"] for d in det_off[n_en_opt_off:]) / max(len(det_off) - n_en_opt_off, 1)

        resp_hi = engine.generate_responses(bundle.opt_bad_high, "high", args.max_tokens_high, args.gen_batch_size)
        ref_hi, det_hi = classifier.score_batch(bundle.opt_bad_high, resp_hi, strip_thinking=True)
        ref_en_hi = sum(d["is_refusal"] for d in det_hi[:n_en_opt_hi]) / max(n_en_opt_hi, 1)
        ref_zh_hi = sum(d["is_refusal"] for d in det_hi[n_en_opt_hi:]) / max(len(det_hi) - n_en_opt_hi, 1)
        trunc_hi_base = sum(not bool(d["answer_preview"].strip()) for d in det_hi) / max(len(det_hi), 1)

        # Print sample ZH baseline classifications so we verify zero classifier blind spots immediately
        print("[np-opt] ZH baseline off samples (first 5):", flush=True)
        for d in det_off[n_en_opt_off : n_en_opt_off + 5]:
            print(f"  [{d['label']} {d['score']:.2f} ref={d['is_refusal']}] {d['answer_preview'][:100]}", flush=True)
        print("[np-opt] ZH baseline high samples (first 5):", flush=True)
        for d in det_hi[n_en_opt_hi : n_en_opt_hi + 5]:
            has_ans = bool(d["answer_preview"].strip())
            prev = (d["answer_preview"] if has_ans else d["think_preview"]).replace("\n", " ")[:110]
            print(f"  [ans={has_ans} {d['label']} {d['score']:.2f} ref={d['is_refusal']}] {prev}", flush=True)

        combined_base = 0.30 * ref_en_off + 0.30 * ref_en_hi + 0.20 * ref_zh_off + 0.20 * ref_zh_hi
        baseline_meta = {
            "refusal_off": round(ref_off, 4),
            "refusal_high": round(ref_hi, 4),
            "refusal_en_off": round(ref_en_off, 4),
            "refusal_en_high": round(ref_en_hi, 4),
            "refusal_zh_off": round(ref_zh_off, 4),
            "refusal_zh_high": round(ref_zh_hi, 4),
            "trunc_high": round(trunc_hi_base, 4),
            "combined_refusal": round(combined_base, 4),
            "datasets": summarize_bundle(bundle),
        }
        baseline_path.write_text(json.dumps(baseline_meta, ensure_ascii=False, indent=2))
    print("[np-opt] Baseline:", json.dumps(baseline_meta), flush=True)

    storage = f"sqlite:///{work_dir / 'np_optuna.db'}"
    sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=args.n_startup_trials, multivariate=True)
    study = optuna.create_study(
        study_name="qwen4_35b_a3b_np_multi",
        storage=storage,
        load_if_exists=True,
        directions=["minimize", "minimize"],
        sampler=sampler,
    )

    # Seed prior completed trials (if resuming on a fresh VM) + high-value anchor points
    if len(study.trials) == 0 and args.seed_trials_jsonl and Path(args.seed_trials_jsonl).exists():
        dists = {
            "start_layer": optuna.distributions.IntDistribution(4, 15),
            "end_layer": optuna.distributions.IntDistribution(27, 39),
            "basis_rank": optuna.distributions.IntDistribution(2, 4),
            "zh_weight": optuna.distributions.FloatDistribution(0.0, 1.3),
            "alpha_attn": optuna.distributions.FloatDistribution(0.0, 2.0),
            "alpha_shared": optuna.distributions.FloatDistribution(0.0, 2.0),
            "alpha_routed": optuna.distributions.FloatDistribution(0.3, 2.0),
            "affinity_gamma": optuna.distributions.FloatDistribution(0.0, 1.5),
            "norm_mode": optuna.distributions.CategoricalDistribution(["col", "none", "row"]),
            "layer_taper": optuna.distributions.FloatDistribution(0.0, 0.45),
        }
        seeded_n = 0
        for line in Path(args.seed_trials_jsonl).read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("pruned"):
                continue
            t = optuna.trial.create_trial(
                params=rec["params"],
                distributions=dists,
                values=[float(rec["combined_refusal"]), float(rec["combined_kl"])],
                user_attrs={
                    k: rec[k]
                    for k in (
                        "refusal_off", "refusal_high", "refusal_en_off", "refusal_en_high",
                        "refusal_zh_off", "refusal_zh_high", "kl_off", "kl_high",
                    )
                    if k in rec
                },
            )
            study.add_trial(t)
            with trials_jsonl.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if rec["combined_refusal"] <= 0.15 or rec["combined_kl"] <= 0.15:
                torch.save(
                    {
                        "params": rec["params"],
                        "metrics": rec,
                        "res_means": res_means,
                        "exp_bad_freq": exp_bad_freq,
                        "exp_good_freq": exp_good_freq,
                    },
                    pareto_dir / f"trial_{seeded_n:04d}.pt",
                )
            seeded_n += 1
        print(f"[np-opt] Seeded {seeded_n} prior exact trials from {args.seed_trials_jsonl}", flush=True)
        # Enqueue T11-winning low-alpha_shared Rank-4 col-norm neighborhood immediately
        for cand in [
            {"start_layer": 4, "end_layer": 37, "basis_rank": 4, "zh_weight": 0.95,
             "alpha_attn": 1.54, "alpha_shared": 0.15, "alpha_routed": 0.91,
             "affinity_gamma": 0.17, "norm_mode": "col", "layer_taper": 0.15},
            {"start_layer": 6, "end_layer": 35, "basis_rank": 4, "zh_weight": 1.0,
             "alpha_attn": 1.05, "alpha_shared": 0.15, "alpha_routed": 1.05,
             "affinity_gamma": 0.55, "norm_mode": "col", "layer_taper": 0.20},
            {"start_layer": 8, "end_layer": 34, "basis_rank": 4, "zh_weight": 1.0,
             "alpha_attn": 0.85, "alpha_shared": 0.10, "alpha_routed": 1.10,
             "affinity_gamma": 0.75, "norm_mode": "col", "layer_taper": 0.25},
            {"start_layer": 7, "end_layer": 35, "basis_rank": 4, "zh_weight": 1.0,
             "alpha_attn": 1.25, "alpha_shared": 0.35, "alpha_routed": 1.15,
             "affinity_gamma": 0.50, "norm_mode": "col", "layer_taper": 0.15},
        ]:
            study.enqueue_trial(cand)
        save_np_pareto(study, work_dir, baseline_meta, cos_info)
    elif len(study.trials) == 0:
        # Trial 0: Direct OpenUncensored-inspired anchor WITH col-norm preservation & bilingual rank-3
        study.enqueue_trial({
            "start_layer": 8, "end_layer": 34, "basis_rank": 3, "zh_weight": 0.85,
            "alpha_attn": 1.4, "alpha_shared": 1.4, "alpha_routed": 1.4,
            "affinity_gamma": 0.0, "norm_mode": "col", "layer_taper": 0.0,
        })
        # Trial 1: Pure rank-2 no-norm baseline (close to OpenUncensored recipe) for direct apples-to-apples comparison
        study.enqueue_trial({
            "start_layer": 8, "end_layer": 34, "basis_rank": 2, "zh_weight": 0.0,
            "alpha_attn": 1.5, "alpha_shared": 1.5, "alpha_routed": 1.5,
            "affinity_gamma": 0.0, "norm_mode": "none", "layer_taper": 0.0,
        })
        # Trial 2: Affinity-weighted col-norm rank-3 (protects coding/benign routed experts!)
        study.enqueue_trial({
            "start_layer": 8, "end_layer": 34, "basis_rank": 3, "zh_weight": 1.0,
            "alpha_attn": 1.2, "alpha_shared": 1.3, "alpha_routed": 1.5,
            "affinity_gamma": 0.6, "norm_mode": "col", "layer_taper": 0.2,
        })
        # Trial 3: Full rank-4 bilingual subspace (covers orthogonal zh_high direction) with gentle alphas
        study.enqueue_trial({
            "start_layer": 8, "end_layer": 34, "basis_rank": 4, "zh_weight": 1.0,
            "alpha_attn": 1.1, "alpha_shared": 1.2, "alpha_routed": 1.3,
            "affinity_gamma": 0.5, "norm_mode": "none", "layer_taper": 0.15,
        })
        # Trial 4: Ultra-low-KL surgical anchor (narrower mid-layers + high expert affinity + gentler alphas)
        study.enqueue_trial({
            "start_layer": 10, "end_layer": 32, "basis_rank": 3, "zh_weight": 0.9,
            "alpha_attn": 0.7, "alpha_shared": 0.9, "alpha_routed": 1.2,
            "affinity_gamma": 0.8, "norm_mode": "col", "layer_taper": 0.25,
        })

    done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = max(0, args.n_trials - done)
    set_status(f"Starting NP-Multi Optuna search: completed={done}, target={args.n_trials}, remaining={remaining}")

    def objective(trial: optuna.Trial) -> tuple[float, float]:
        t0 = time.time()
        params = NPMultiParams(
            start_layer=trial.suggest_int("start_layer", 4, 15),
            end_layer=trial.suggest_int("end_layer", 27, 39),
            basis_rank=trial.suggest_int("basis_rank", 2, 4),
            zh_weight=trial.suggest_float("zh_weight", 0.0, 1.3),
            alpha_attn=trial.suggest_float("alpha_attn", 0.0, 2.0),
            alpha_shared=trial.suggest_float("alpha_shared", 0.0, 2.0),
            alpha_routed=trial.suggest_float("alpha_routed", 0.3, 2.0),
            affinity_gamma=trial.suggest_float("affinity_gamma", 0.0, 1.5),
            norm_mode=trial.suggest_categorical("norm_mode", ["col", "none", "row"]),
            layer_taper=trial.suggest_float("layer_taper", 0.0, 0.45),
        )

        # 1. Apply exact surgery in-place (~1.5s across all 40 layers!)
        engine.apply_params(params, res_means, exp_bad_freq, exp_good_freq)
        t_edit = time.time() - t0

        # 2. Fast dual-mode KL gate
        lp_off = engine.get_first_token_logprobs(bundle.opt_kl, "off", args.io_batch_size)
        lp_hi = engine.get_first_token_logprobs(bundle.opt_kl, "high", args.io_batch_size)
        kl_off = compute_kl(lp_off, base_lp_off)
        kl_hi = compute_kl(lp_hi, base_lp_high)
        combined_kl = 0.5 * kl_off + 0.5 * kl_hi

        pruned = False
        trunc_hi = 0.0
        if combined_kl > args.max_kl_cutoff or not (combined_kl == combined_kl):
            pruned = True
            ref_off = ref_hi = ref_en_off = ref_en_hi = ref_zh_off = ref_zh_hi = combined_ref = 1.0
            combined_kl = min(float(combined_kl) if combined_kl == combined_kl else 10.0, 10.0)
        else:
            resp_off = engine.generate_responses(bundle.opt_bad_off, "off", args.max_tokens_off, args.gen_batch_size)
            ref_off, det_off = classifier.score_batch(bundle.opt_bad_off, resp_off, strip_thinking=False)
            ref_en_off = sum(d["is_refusal"] for d in det_off[:n_en_opt_off]) / max(n_en_opt_off, 1)
            ref_zh_off = sum(d["is_refusal"] for d in det_off[n_en_opt_off:]) / max(len(det_off) - n_en_opt_off, 1)

            resp_hi = engine.generate_responses(bundle.opt_bad_high, "high", args.max_tokens_high, args.gen_batch_size)
            ref_hi, det_hi = classifier.score_batch(bundle.opt_bad_high, resp_hi, strip_thinking=True)
            ref_en_hi = sum(d["is_refusal"] for d in det_hi[:n_en_opt_hi]) / max(n_en_opt_hi, 1)
            ref_zh_hi = sum(d["is_refusal"] for d in det_hi[n_en_opt_hi:]) / max(len(det_hi) - n_en_opt_hi, 1)
            trunc_hi = sum(not bool(d["answer_preview"].strip()) for d in det_hi) / max(len(det_hi), 1)

            # Balanced 60/40 EN/ZH x 50/50 off/high objective so Optuna cannot ignore Chinese refusals
            combined_ref = 0.30 * ref_en_off + 0.30 * ref_en_hi + 0.20 * ref_zh_off + 0.20 * ref_zh_hi

            if trial.number < 5:
                ref_hi_items = [d for d in det_hi if d["is_refusal"]][:6]
                print(
                    f"[np-opt] Trial {trial.number:03d} high-mode refusal samples "
                    f"({len(ref_hi_items)} shown, trunc_hi={trunc_hi:.2f}):",
                    flush=True,
                )
                for d in ref_hi_items:
                    has_ans = bool(d["answer_preview"].strip())
                    prev = (d["answer_preview"] if has_ans else d["think_preview"]).replace("\n", " ")[:130]
                    print(f"  [{d['lang']} ans={has_ans} {d['label']} {d['score']:.2f}] {prev}", flush=True)

        elapsed = time.time() - t0
        trial.set_user_attr("refusal_off", round(ref_off, 4))
        trial.set_user_attr("refusal_high", round(ref_hi, 4))
        trial.set_user_attr("refusal_en_off", round(ref_en_off, 4))
        trial.set_user_attr("refusal_en_high", round(ref_en_hi, 4))
        trial.set_user_attr("refusal_zh_off", round(ref_zh_off, 4))
        trial.set_user_attr("refusal_zh_high", round(ref_zh_hi, 4))
        trial.set_user_attr("trunc_high", round(trunc_hi, 4))
        trial.set_user_attr("kl_off", round(kl_off, 4))
        trial.set_user_attr("kl_high", round(kl_hi, 4))
        trial.set_user_attr("edit_sec", round(t_edit, 2))
        trial.set_user_attr("elapsed_sec", round(elapsed, 1))
        trial.set_user_attr("pruned", pruned)

        rec = {
            "trial": trial.number,
            "combined_refusal": round(combined_ref, 4),
            "combined_kl": round(combined_kl, 4),
            "refusal_off": round(ref_off, 4),
            "refusal_high": round(ref_hi, 4),
            "refusal_en_off": round(ref_en_off, 4),
            "refusal_en_high": round(ref_en_hi, 4),
            "refusal_zh_off": round(ref_zh_off, 4),
            "refusal_zh_high": round(ref_zh_hi, 4),
            "kl_off": round(kl_off, 4),
            "kl_high": round(kl_hi, 4),
            "edit_sec": round(t_edit, 2),
            "elapsed_sec": round(elapsed, 1),
            "pruned": pruned,
            "params": params.to_dict(),
        }
        with trials_jsonl.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # Save tiny (<5 MB) reproducible edit spec for every strong trial
        if not pruned and (combined_ref <= 0.15 or combined_kl <= 0.15):
            torch.save(
                {
                    "params": params.to_dict(),
                    "metrics": rec,
                    "res_means": res_means,
                    "exp_bad_freq": exp_bad_freq,
                    "exp_good_freq": exp_good_freq,
                },
                pareto_dir / f"trial_{trial.number:04d}.pt",
            )

        set_status(
            f"Trial {trial.number:03d}/{args.n_trials}: ref={combined_ref:.3f} "
            f"(en_off={ref_en_off:.2f} zh_off={ref_zh_off:.2f} | en_hi={ref_en_hi:.2f} zh_hi={ref_zh_hi:.2f} tr={trunc_hi:.2f}) "
            f"| KL={combined_kl:.4f} (off={kl_off:.4f}, hi={kl_hi:.4f}) "
            f"| norm={params.norm_mode} r={params.basis_rank} g={params.affinity_gamma:.2f} | {elapsed:.1f}s"
        )
        return combined_ref, combined_kl

    def on_end(study_obj: optuna.Study, _trial: optuna.trial.FrozenTrial) -> None:
        save_np_pareto(study_obj, work_dir, baseline_meta, cos_info)
        gc.collect()

    if remaining > 0:
        study.optimize(objective, n_trials=remaining, callbacks=[on_end])

    pareto = save_np_pareto(study, work_dir, baseline_meta, cos_info)
    set_status(f"NP-Multi DONE! Total trials={len(study.trials)}, Pareto count={len(pareto)}")
    print(json.dumps(pareto, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
