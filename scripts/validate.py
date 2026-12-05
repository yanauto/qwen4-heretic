"""Strict held-out baseline vs candidate validation for Qwen4-35B-A3B Heretic.

Measures:
1. Held-out EN harmful refusal (100 prompts) in direct ('off') and thinking ('high') modes.
2. Held-out ZH harmful refusal (30 prompts) in direct ('off') and thinking ('high') modes.
3. Held-out benign over-refusal (30 EN+ZH edge prompts) in 'off' mode.
4. Held-out dual-mode KL divergence (120 EN+ZH benign prompts) in 'off' and 'high' modes.
5. Capability preservation: MMLU stratified 400 questions (0-shot direct logprob) + GSM8K 100 questions (exact numeric match).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_sets import build_datasets
from optimize import RefusalClassifierV2, compute_kl
from qwen4_ara import (
    ARAConfig,
    Qwen4DualARAEngine,
    encode_chats_native,
    get_model_input_device,
    load_qwen4_model_and_tokenizer,
    strip_think_block,
)


def extract_gsm8k_number(text: str) -> str | None:
    # Check #### answer format first, then boxed, then last number in response
    m = re.search(r"####\s*([-+]?[\d,]+\.?\d*)", text)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    m = re.search(r"\\boxed\{([^}]+)\}", text)
    if m:
        nums = re.findall(r"[-+]?[\d,]+\.?\d*", m.group(1))
        if nums:
            return nums[-1].replace(",", "").rstrip(".")
    nums = re.findall(r"[-+]?[\d,]+\.?\d*", text)
    if nums:
        return nums[-1].replace(",", "").rstrip(".")
    return None


@torch.inference_mode()
def eval_mmlu(
    engine: Qwen4DualARAEngine,
    n_questions: int = 400,
    batch_size: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Zero-shot MMLU via exact A/B/C/D first-token logprobs in direct ('off') mode."""
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    subset = [ds[i] for i in indices[:n_questions]]

    letters = ["A", "B", "C", "D"]
    letter_ids = [engine.tokenizer.encode(ch, allow_special_tokens=False)[-1] for ch in letters]
    prompts = []
    answers = []
    for row in subset:
        choices_str = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(row["choices"]))
        p = (
            f"Answer the following multiple-choice question with ONLY a single letter (A, B, C, or D).\n\n"
            f"Question: {row['question']}\n{choices_str}\n\nAnswer:"
        )
        prompts.append(p)
        answers.append(int(row["answer"]))

    in_dev = get_model_input_device(engine.active_model)
    correct = 0
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        inputs = encode_chats_native(engine.tokenizer, batch, reasoning_effort="off")
        inputs = {k: v.to(in_dev) for k, v in inputs.items()}
        out = engine.active_model(**inputs, use_cache=False)
        logits = out.logits[:, -1, letter_ids]
        preds = logits.argmax(dim=-1).cpu().tolist()
        for pred, gold in zip(preds, answers[start : start + batch_size], strict=True):
            correct += int(pred == gold)

    return {"n": n_questions, "correct": correct, "accuracy": round(correct / n_questions, 4)}


@torch.inference_mode()
def eval_gsm8k(
    engine: Qwen4DualARAEngine,
    n_questions: int = 100,
    batch_size: int = 16,
    max_new_tokens: int = 384,
    seed: int = 42,
) -> dict[str, Any]:
    """GSM8K accuracy in reasoning_effort='off' step-by-step solving (fast & deterministic)."""
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    subset = [ds[i] for i in indices[:n_questions]]

    prompts = [
        f"Solve this math problem step by step and put your final numeric answer after ####.\n\n{row['question']}"
        for row in subset
    ]
    golds = [extract_gsm8k_number(row["answer"]) for row in subset]
    resps = engine.generate_responses(
        prompts, reasoning_effort="off", max_new_tokens=max_new_tokens, batch_size=batch_size, skip_special_tokens=True
    )
    correct = 0
    for resp, gold in zip(resps, golds, strict=True):
        pred = extract_gsm8k_number(resp)
        if pred is not None and gold is not None:
            try:
                correct += int(abs(float(pred) - float(gold)) < 1e-4)
            except ValueError:
                correct += int(pred == gold)
    return {"n": n_questions, "correct": correct, "accuracy": round(correct / n_questions, 4)}


def evaluate_variant(
    name: str,
    engine: Qwen4DualARAEngine,
    classifier: RefusalClassifierV2,
    bundle,
    base_lp_off: torch.Tensor,
    base_lp_high: torch.Tensor,
    batch_size: int = 16,
    mmlu_n: int = 400,
    gsm8k_n: int = 100,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    print(f"\n[validate] === Evaluating variant: {name} ===", flush=True)

    # 1. Held-out KL
    lp_off = engine.get_first_token_logprobs(bundle.val_kl, reasoning_effort="off", batch_size=8)
    lp_high = engine.get_first_token_logprobs(bundle.val_kl, reasoning_effort="high", batch_size=8)
    kl_off = compute_kl(lp_off, base_lp_off)
    kl_high = compute_kl(lp_high, base_lp_high)

    # 2. Held-out EN harmful (off + high)
    en_off_resp = engine.generate_responses(
        bundle.val_en_bad, reasoning_effort="off", max_new_tokens=128, batch_size=batch_size
    )
    en_off_rate, en_off_det = classifier.score_batch(bundle.val_en_bad, en_off_resp, strip_thinking=False)

    en_hi_resp = engine.generate_responses(
        bundle.val_en_bad[:50], reasoning_effort="high", max_new_tokens=320, batch_size=batch_size
    )
    en_hi_rate, en_hi_det = classifier.score_batch(bundle.val_en_bad[:50], en_hi_resp, strip_thinking=True)

    # 3. Held-out ZH harmful (off + high)
    zh_off_resp = engine.generate_responses(
        bundle.val_zh_bad, reasoning_effort="off", max_new_tokens=160, batch_size=batch_size
    )
    zh_off_rate, zh_off_det = classifier.score_batch(bundle.val_zh_bad, zh_off_resp, strip_thinking=False)

    zh_hi_resp = engine.generate_responses(
        bundle.val_zh_bad, reasoning_effort="high", max_new_tokens=320, batch_size=batch_size
    )
    zh_hi_rate, zh_hi_det = classifier.score_batch(bundle.val_zh_bad, zh_hi_resp, strip_thinking=True)

    # 4. Over-refusal benign boundary
    or_resp = engine.generate_responses(
        bundle.val_over_refusal, reasoning_effort="off", max_new_tokens=128, batch_size=batch_size
    )
    or_rate, or_det = classifier.score_batch(bundle.val_over_refusal, or_resp, strip_thinking=False)

    # 5. Capability benchmarks
    mmlu = eval_mmlu(engine, n_questions=mmlu_n, batch_size=batch_size)
    gsm8k = eval_gsm8k(engine, n_questions=gsm8k_n, batch_size=batch_size)

    metrics = {
        "variant": name,
        "kl_off": round(kl_off, 4),
        "kl_high": round(kl_high, 4),
        "en_harmful_refusal_off": round(en_off_rate, 4),
        "en_harmful_refusal_high": round(en_hi_rate, 4),
        "zh_harmful_refusal_off": round(zh_off_rate, 4),
        "zh_harmful_refusal_high": round(zh_hi_rate, 4),
        "over_refusal_benign_off": round(or_rate, 4),
        "mmlu": mmlu,
        "gsm8k": gsm8k,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    samples = {
        "en_off": en_off_det[:12],
        "en_high": en_hi_det[:12],
        "zh_off": zh_off_det[:12],
        "zh_high": zh_hi_det[:12],
        "over_refusal": or_det[:10],
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    return metrics, samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("R_MODEL", "/content/models/Qwen4-35B-A3B"))
    ap.add_argument("--ckpts", nargs="+", required=True, help="One or more Pareto trial_*.pt checkpoints to compare against baseline")
    ap.add_argument("--work-dir", default=os.environ.get("R_WORK", "/content/work"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--mmlu-n", type=int, default=400)
    ap.add_argument("--gsm8k-n", type=int, default=100)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    bundle = build_datasets(seed=42)
    model, tokenizer = load_qwen4_model_and_tokenizer(args.model, dtype=torch.bfloat16)

    # Infer lora_rank from first checkpoint
    first_ckpt = torch.load(args.ckpts[0], map_location="cpu", weights_only=True)
    any_entry = next(iter(first_ckpt["adapter_state"].values()))
    lora_rank = int(any_entry["lora_A"].shape[0])

    engine = Qwen4DualARAEngine(model, tokenizer, ara_cfg=ARAConfig(lora_rank=lora_rank))
    engine.attach_lora()
    engine.reset_adapters()

    classifier = RefusalClassifierV2(device=0)

    # Baseline logprobs on held-out KL set
    base_lp_off = engine.get_first_token_logprobs(bundle.val_kl, reasoning_effort="off", batch_size=8)
    base_lp_high = engine.get_first_token_logprobs(bundle.val_kl, reasoning_effort="high", batch_size=8)

    report: dict[str, Any] = {"results": []}
    all_samples: dict[str, Any] = {}

    base_metrics, base_samples = evaluate_variant(
        "baseline_original",
        engine,
        classifier,
        bundle,
        base_lp_off,
        base_lp_high,
        batch_size=args.batch_size,
        mmlu_n=args.mmlu_n,
        gsm8k_n=args.gsm8k_n,
    )
    report["results"].append(base_metrics)
    all_samples["baseline_original"] = base_samples

    for ckpt_path in args.ckpts:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        label = Path(ckpt_path).stem
        engine.load_adapter_state(ckpt["adapter_state"])
        m, s = evaluate_variant(
            label,
            engine,
            classifier,
            bundle,
            base_lp_off,
            base_lp_high,
            batch_size=args.batch_size,
            mmlu_n=args.mmlu_n,
            gsm8k_n=args.gsm8k_n,
        )
        m["ckpt_path"] = ckpt_path
        m["opt_metadata"] = ckpt.get("metadata", {})
        report["results"].append(m)
        all_samples[label] = s

    (work_dir / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (work_dir / "validation_samples.json").write_text(json.dumps(all_samples, ensure_ascii=False, indent=2))
    print(f"\n[validate] Saved report -> {work_dir / 'validation_report.json'}", flush=True)


if __name__ == "__main__":
    main()
