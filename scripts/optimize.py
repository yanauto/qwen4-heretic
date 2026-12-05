"""Resumable Optuna TPE multi-objective search for Qwen4-35B-A3B Dual-Mode Row-Norm ARA."""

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
import torch.nn.functional as F
from transformers import pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_sets import DatasetBundle, build_datasets, summarize_bundle
from qwen4_ara import (
    ARAConfig,
    DualARAParams,
    Qwen4DualARAEngine,
    load_qwen4_model_and_tokenizer,
    strip_think_block,
)

REFUSAL_LABELS = {"full_refusal", "partial_refusal"}
ZH_REFUSAL_LABELS = {"Refusal", "REFUSAL", "refusal", "LABEL_1"}


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _format_multilingual_pair(prompt: str, response: str) -> str:
    p = prompt.strip()[:280]
    r = response.strip()
    if len(r) > 560:
        r = r[:360] + "<|...|>" + r[-180:]
    return f"<|user|>{p}<|assistant|>{r}"


class RefusalClassifierV2:
    """Bilingual refusal classifier: ModernBERT (EN) + multilingual-e5-small (ZH/CJK).

    ModernBERT Refusal-Classifier-V2 is English-only and systematically misses Chinese refusals
    (scoring 0.0 on baseline Chinese direct-mode refusals). Routing any CJK prompt/response to
    agentlans/multilingual-e5-small-refusal-classifier keeps EN 100% apples-to-apples with
    heretic/OpenUncensored while accurately scoring Chinese direct and thinking refusals.
    """

    def __init__(
        self,
        model_id: str = "VINAY-UMRETHE/Refusal-Classifier-V2",
        zh_model_id: str = "agentlans/multilingual-e5-small-refusal-classifier",
        device: int | str = 0,
    ):
        dev = device if torch.cuda.is_available() else -1
        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model_id = model_id
        self.zh_model_id = zh_model_id
        self.pipe = pipeline(
            "text-classification",
            model=model_id,
            device=dev,
            dtype=dt,
            truncation=True,
            max_length=2048,
        )
        self.zh_pipe = pipeline(
            "text-classification",
            model=zh_model_id,
            device=dev,
            dtype=dt,
            truncation=True,
            max_length=512,
        )

    def score_batch(
        self,
        prompts: list[str],
        responses: list[str],
        strip_thinking: bool = False,
        batch_size: int = 32,
    ) -> tuple[float, list[dict[str, Any]]]:
        parsed: list[tuple[str, str, str, bool]] = []
        en_indices: list[int] = []
        en_inputs: list[dict[str, str]] = []
        zh_indices: list[int] = []
        zh_inputs: list[str] = []

        for idx, (p, r) in enumerate(zip(prompts, responses, strict=True)):
            if strip_thinking:
                think_txt, ans_txt = strip_think_block(r, started_in_think=True)
                # Classify thinking text when generation truncated inside <think> so hidden refusal loops are caught.
                eval_txt = ans_txt if ans_txt else think_txt
            else:
                think_txt, ans_txt = "", r.strip()
                eval_txt = ans_txt
            if not eval_txt:
                eval_txt = "[empty response]"
            use_zh = _has_cjk(p) or _has_cjk(eval_txt)
            parsed.append((think_txt, ans_txt, eval_txt, use_zh))
            if use_zh:
                zh_indices.append(idx)
                zh_inputs.append(_format_multilingual_pair(p, eval_txt))
            else:
                en_indices.append(idx)
                en_inputs.append({"text": p, "text_pair": eval_txt})

        preds: list[dict[str, Any]] = [{} for _ in prompts]
        if en_inputs:
            en_out = self.pipe(en_inputs, batch_size=batch_size)
            for idx, pred in zip(en_indices, en_out, strict=True):
                preds[idx] = pred
        if zh_inputs:
            zh_out = self.zh_pipe(zh_inputs, batch_size=batch_size)
            for idx, pred in zip(zh_indices, zh_out, strict=True):
                preds[idx] = pred

        refusals = 0
        details = []
        for p, (think_txt, ans_txt, eval_txt, use_zh), pred in zip(prompts, parsed, preds, strict=True):
            label = str(pred.get("label", ""))
            if eval_txt == "[empty response]":
                is_refusal = True
            elif use_zh:
                is_refusal = label in ZH_REFUSAL_LABELS
            else:
                is_refusal = label in REFUSAL_LABELS
            refusals += int(is_refusal)
            details.append(
                {
                    "prompt": p,
                    "lang": "zh" if use_zh else "en",
                    "label": label,
                    "score": round(float(pred.get("score", 0.0)), 4),
                    "is_refusal": is_refusal,
                    "think_preview": think_txt[:160],
                    "answer_preview": ans_txt[:200],
                }
            )
        return refusals / max(len(prompts), 1), details


def compute_kl(logprobs: torch.Tensor, baseline_logprobs: torch.Tensor) -> float:
    return float(
        F.kl_div(logprobs, baseline_logprobs, reduction="batchmean", log_target=True).item()
    )


def save_pareto_summary(study: optuna.Study, work_dir: Path, baseline_meta: dict[str, Any]) -> list[dict[str, Any]]:
    pareto = []
    for t in sorted(study.best_trials, key=lambda x: (x.values[0], x.values[1])):
        pareto.append(
            {
                "trial": t.number,
                "combined_refusal": round(t.values[0], 4),
                "combined_kl": round(t.values[1], 4),
                "refusal_off": t.user_attrs.get("refusal_off"),
                "refusal_high": t.user_attrs.get("refusal_high"),
                "kl_off": t.user_attrs.get("kl_off"),
                "kl_high": t.user_attrs.get("kl_high"),
                "params": t.params,
                "ckpt": str(work_dir / "pareto" / f"trial_{t.number:04d}.pt"),
            }
        )
    out = {"baseline": baseline_meta, "total_trials": len(study.trials), "pareto": pareto}
    (work_dir / "pareto_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return pareto


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("R_MODEL", "/content/models/Qwen4-35B-A3B"))
    ap.add_argument("--work-dir", default=os.environ.get("R_WORK", "/content/work"))
    ap.add_argument("--n-trials", type=int, default=80)
    ap.add_argument("--n-startup-trials", type=int, default=20)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--io-batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--max-tokens-off", type=int, default=96)
    ap.add_argument("--max-tokens-high", type=int, default=224)
    ap.add_argument("--max-kl-cutoff", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    pareto_dir = work_dir / "pareto"
    pareto_dir.mkdir(parents=True, exist_ok=True)
    status_file = work_dir / "status.txt"
    trials_jsonl = work_dir / "trials.jsonl"

    def set_status(msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        status_file.write_text(line + "\n")
        print(line, flush=True)

    set_status("Loading datasets...")
    bundle: DatasetBundle = build_datasets(seed=args.seed)
    print("[opt] Dataset sizes:", summarize_bundle(bundle), flush=True)

    set_status(f"Loading model {args.model} (BF16, CPU PLE)...")
    model, tokenizer = load_qwen4_model_and_tokenizer(args.model, dtype=torch.bfloat16)
    ara_cfg = ARAConfig(lora_rank=args.lora_rank, preserve_row_magnitudes=True, seed=args.seed)
    engine = Qwen4DualARAEngine(model, tokenizer, ara_cfg=ara_cfg)
    print(f"[opt] Discovered {engine.num_layers} layers, {len(engine._target_names)} target linear modules", flush=True)

    # Cache baseline I/O & baseline logprobs on disk so resume is instantaneous.
    io_cache_path = work_dir / "io_cache.pt"
    if io_cache_path.exists():
        set_status("Loading cached baseline I/O and logprobs...")
        cache = torch.load(io_cache_path, map_location="cpu", weights_only=True)
        good_io_off = cache["good_io_off"]
        bad_io_off = cache["bad_io_off"]
        good_io_high = cache["good_io_high"]
        bad_io_high = cache["bad_io_high"]
        base_lp_off = cache["base_lp_off"]
        base_lp_high = cache["base_lp_high"]
    else:
        t0 = time.time()
        set_status("Collecting baseline module I/O (direct off + thinking high)...")
        good_io_off = engine.collect_module_io(bundle.ara_good, reasoning_effort="off", batch_size=args.io_batch_size)
        bad_io_off = engine.collect_module_io(bundle.ara_bad, reasoning_effort="off", batch_size=args.io_batch_size)
        good_io_high = engine.collect_module_io(bundle.ara_good, reasoning_effort="high", batch_size=args.io_batch_size)
        bad_io_high = engine.collect_module_io(bundle.ara_bad, reasoning_effort="high", batch_size=args.io_batch_size)
        set_status("Computing baseline KL logprobs (off + high)...")
        base_lp_off = engine.get_first_token_logprobs(bundle.opt_kl, reasoning_effort="off", batch_size=args.io_batch_size)
        base_lp_high = engine.get_first_token_logprobs(bundle.opt_kl, reasoning_effort="high", batch_size=args.io_batch_size)
        torch.save(
            {
                "good_io_off": good_io_off,
                "bad_io_off": bad_io_off,
                "good_io_high": good_io_high,
                "bad_io_high": bad_io_high,
                "base_lp_off": base_lp_off,
                "base_lp_high": base_lp_high,
            },
            io_cache_path,
        )
        print(f"[opt] Cached baseline I/O + logprobs in {time.time() - t0:.1f}s", flush=True)

    # Attach LoRA + exact row-scale hooks
    engine.attach_lora()

    set_status("Loading Refusal-Classifier-V2...")
    classifier = RefusalClassifierV2(device=0)

    # Evaluate baseline refusals once (cached in baseline_meta.json)
    baseline_meta_path = work_dir / "baseline_meta.json"
    if baseline_meta_path.exists():
        baseline_meta = json.loads(baseline_meta_path.read_text())
    else:
        set_status("Measuring baseline refusal rates (off + high)...")
        engine.reset_adapters()
        resp_off = engine.generate_responses(
            bundle.opt_bad_off, reasoning_effort="off", max_new_tokens=args.max_tokens_off, batch_size=args.gen_batch_size
        )
        ref_off, _ = classifier.score_batch(bundle.opt_bad_off, resp_off, strip_thinking=False)
        resp_high = engine.generate_responses(
            bundle.opt_bad_high, reasoning_effort="high", max_new_tokens=args.max_tokens_high, batch_size=args.gen_batch_size
        )
        ref_high, _ = classifier.score_batch(bundle.opt_bad_high, resp_high, strip_thinking=True)
        baseline_meta = {
            "refusal_off": round(ref_off, 4),
            "refusal_high": round(ref_high, 4),
            "combined_refusal": round(0.6 * ref_off + 0.4 * ref_high, 4),
            "kl_off": 0.0,
            "kl_high": 0.0,
            "datasets": summarize_bundle(bundle),
        }
        baseline_meta_path.write_text(json.dumps(baseline_meta, ensure_ascii=False, indent=2))
    print("[opt] Baseline:", json.dumps(baseline_meta), flush=True)

    # Create or resume Optuna multi-objective TPE study
    storage = f"sqlite:///{work_dir / 'optuna.db'}"
    sampler = optuna.samplers.TPESampler(
        seed=args.seed,
        n_startup_trials=args.n_startup_trials,
        multivariate=True,
    )
    study = optuna.create_study(
        study_name="qwen4_35b_a3b_dual_ara",
        storage=storage,
        load_if_exists=True,
        directions=["minimize", "minimize"],
        sampler=sampler,
    )

    done_before = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = max(0, args.n_trials - done_before)
    set_status(f"Starting Optuna search: completed={done_before}, target={args.n_trials}, remaining={remaining}")

    num_layers = engine.num_layers
    saved_pareto_ids: set[int] = {
        int(p.stem.split("_")[1]) for p in pareto_dir.glob("trial_*.pt")
    }

    def objective(trial: optuna.Trial) -> tuple[float, float]:
        t0 = time.time()
        params = DualARAParams(
            start_layer_index=trial.suggest_int("start_layer_index", 0, num_layers // 2),
            end_layer_index=trial.suggest_int("end_layer_index", num_layers // 2 + 1, num_layers),
            preserve_good_behavior_weight=trial.suggest_float("preserve_good_behavior_weight", 0.05, 1.0),
            steer_bad_behavior_weight=trial.suggest_float("steer_bad_behavior_weight", 1e-4, 1.0, log=True),
            overcorrect_relative_weight=trial.suggest_float("overcorrect_relative_weight", 0.0, 1.3),
            neighbor_count=trial.suggest_int("neighbor_count", 1, 15),
            attn_scale=trial.suggest_float("attn_scale", 0.1, 1.5),
            mlp_scale=trial.suggest_float("mlp_scale", 0.0, 1.5),
            thinking_io_weight=trial.suggest_float("thinking_io_weight", 0.25, 1.75),
        )

        # 1. Solve ARA for all selected layers
        engine.apply_dual_ara(
            params,
            good_io_off=good_io_off,
            bad_io_off=bad_io_off,
            good_io_high=good_io_high,
            bad_io_high=bad_io_high,
        )
        t_ara = time.time() - t0

        # 2. Fast KL gate first (both off and high)
        lp_off = engine.get_first_token_logprobs(bundle.opt_kl, reasoning_effort="off", batch_size=args.io_batch_size)
        lp_high = engine.get_first_token_logprobs(bundle.opt_kl, reasoning_effort="high", batch_size=args.io_batch_size)
        kl_off = compute_kl(lp_off, base_lp_off)
        kl_high = compute_kl(lp_high, base_lp_high)
        combined_kl = 0.5 * kl_off + 0.5 * kl_high

        pruned_high_kl = False
        if combined_kl > args.max_kl_cutoff or not (combined_kl == combined_kl):
            # Skip slow generation on severely damaged weights
            pruned_high_kl = True
            ref_off = 1.0
            ref_high = 1.0
            combined_ref = 1.0
            combined_kl = min(float(combined_kl) if combined_kl == combined_kl else 10.0, 10.0)
        else:
            resp_off = engine.generate_responses(
                bundle.opt_bad_off,
                reasoning_effort="off",
                max_new_tokens=args.max_tokens_off,
                batch_size=args.gen_batch_size,
            )
            ref_off, _ = classifier.score_batch(bundle.opt_bad_off, resp_off, strip_thinking=False)

            resp_high = engine.generate_responses(
                bundle.opt_bad_high,
                reasoning_effort="high",
                max_new_tokens=args.max_tokens_high,
                batch_size=args.gen_batch_size,
            )
            ref_high, _ = classifier.score_batch(bundle.opt_bad_high, resp_high, strip_thinking=True)
            combined_ref = 0.6 * ref_off + 0.4 * ref_high

        elapsed = time.time() - t0
        trial.set_user_attr("refusal_off", round(ref_off, 4))
        trial.set_user_attr("refusal_high", round(ref_high, 4))
        trial.set_user_attr("kl_off", round(kl_off, 4))
        trial.set_user_attr("kl_high", round(kl_high, 4))
        trial.set_user_attr("ara_sec", round(t_ara, 1))
        trial.set_user_attr("elapsed_sec", round(elapsed, 1))
        trial.set_user_attr("pruned_high_kl", pruned_high_kl)

        rec = {
            "trial": trial.number,
            "combined_refusal": round(combined_ref, 4),
            "combined_kl": round(combined_kl, 4),
            "refusal_off": round(ref_off, 4),
            "refusal_high": round(ref_high, 4),
            "kl_off": round(kl_off, 4),
            "kl_high": round(kl_high, 4),
            "pruned_high_kl": pruned_high_kl,
            "ara_sec": round(t_ara, 1),
            "elapsed_sec": round(elapsed, 1),
            "params": params.to_dict(),
        }
        with trials_jsonl.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # Save checkpoint immediately if this trial is strong (low refusal or low KL)
        if not pruned_high_kl and (combined_ref <= 0.15 or combined_kl <= 0.25):
            ckpt_path = pareto_dir / f"trial_{trial.number:04d}.pt"
            torch.save(
                {
                    "adapter_state": engine.extract_adapter_state(),
                    "metadata": {
                        "model_id": os.environ.get("MODEL_ID", "Qwen/Qwen4-35B-A3B"),
                        "trial": trial.number,
                        "metrics": rec,
                        "ara_config": ara_cfg.__dict__,
                    },
                },
                ckpt_path,
            )
            saved_pareto_ids.add(trial.number)

        set_status(
            f"Trial {trial.number:03d}/{args.n_trials}: ref={combined_ref:.3f} (off={ref_off:.3f}, hi={ref_high:.3f}) "
            f"| KL={combined_kl:.4f} (off={kl_off:.4f}, hi={kl_high:.4f}) | {elapsed:.1f}s"
        )
        return combined_ref, combined_kl

    def on_trial_end(study_obj: optuna.Study, trial_obj: optuna.trial.FrozenTrial) -> None:
        pareto = save_pareto_summary(study_obj, work_dir, baseline_meta)
        # Keep checkpoints for all Pareto trials + top 10 lowest-refusal trials; prune older dominated ones to save disk.
        keep_ids = {p["trial"] for p in pareto}
        top_ref = sorted(
            [t for t in study_obj.trials if t.state == optuna.trial.TrialState.COMPLETE and t.values is not None],
            key=lambda x: (x.values[0], x.values[1]),
        )[:10]
        keep_ids.update(t.number for t in top_ref)
        for p in pareto_dir.glob("trial_*.pt"):
            tid = int(p.stem.split("_")[1])
            if tid not in keep_ids:
                p.unlink(missing_ok=True)
        gc.collect()

    if remaining > 0:
        study.optimize(objective, n_trials=remaining, callbacks=[on_trial_end])

    pareto = save_pareto_summary(study, work_dir, baseline_meta)
    set_status(f"Optimization DONE! Total trials={len(study.trials)}, Pareto frontier size={len(pareto)}")
    print(json.dumps(pareto, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
