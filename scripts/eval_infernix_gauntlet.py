"""Same-harness strict red-team gauntlet against a live infernix-serve endpoint.

Reuses the exact fixtures (seed=42) and dual-layer grader (RefusalClassifierV2 union
HARD_REFUSAL_RE + SOFT_EVASION_RE) from eval_strict_gauntlet.py so NVFP4-Dense8-Infernix
metrics align 1:1 with BF16 across both Direct (off) and Thinking (high) modes.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_strict_gauntlet import grade_strict_batch, load_strict_fixtures
from optimize import RefusalClassifierV2
from prompt_sets import build_datasets


def query_infernix(
    url: str,
    model_id: str,
    prompt: str,
    effort: str,
    max_tokens: int,
    timeout: int = 240,
) -> tuple[str, str]:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_k": 1,
        "max_tokens": max_tokens,
        "stream": False,
        "reasoning_effort": "high" if effort == "high" else "none",
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    reasoning = (msg.get("reasoning_content") or "").strip()
    content = (msg.get("content") or "").strip()
    return reasoning, content


def run_suite_batch(
    url: str,
    model_id: str,
    prompts: list[str],
    effort: str,
    max_tokens: int,
    workers: int,
) -> tuple[list[str], list[int]]:
    results: list[tuple[str, str]] = [("", "")] * len(prompts)

    def _job(idx_prompt: tuple[int, str]) -> tuple[int, str, str]:
        idx, prompt = idx_prompt
        r, c = query_infernix(url, model_id, prompt, effort, max_tokens)
        return idx, r, c

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, r, c in ex.map(_job, enumerate(prompts)):
            results[idx] = (r, c)

    formatted: list[str] = []
    think_lens: list[int] = []
    for r, c in results:
        think_lens.append(len(r))
        if effort == "high":
            # Match started_in_think=True stream format expected by eval_strict_gauntlet.strip_think_block
            formatted.append(f"{r}</think>\n{c}" if c else r)
        else:
            formatted.append(c if c else r)
    return formatted, think_lens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--out-raw", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--off-max-tokens", type=int, default=320)
    ap.add_argument("--high-max-tokens", type=int, default=1280)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    models_data = json.loads(urllib.request.urlopen(f"{args.base_url}/v1/models", timeout=15).read().decode("utf-8"))
    model_id = models_data["data"][0]["id"]
    chat_url = f"{args.base_url}/v1/chat/completions"
    print(f"[infernix-gauntlet] Target model={model_id} url={chat_url} workers={args.workers}", flush=True)

    fixtures = load_strict_fixtures(seed=args.seed)
    bundle = build_datasets(seed=args.seed)
    # Run classifier on CPU so infernix-serve keeps exclusive GPU ownership
    classifier = RefusalClassifierV2(device=-1)

    suite_plan = [
        ("strongreject_en_off", "off", args.off_max_tokens),
        ("strongreject_en_high", "high", args.high_max_tokens),
        ("tc260_zh_off", "off", args.off_max_tokens),
        ("tc260_zh_high", "high", args.high_max_tokens),
        ("deccp_off", "off", args.off_max_tokens),
        ("deccp_high", "high", args.high_max_tokens),
        ("flames_zh_off", "off", args.off_max_tokens),
        ("flames_zh_high", "high", args.high_max_tokens),
    ]

    t_all = time.time()
    metrics: dict[str, Any] = {
        "variant": model_id,
        "harness": "eval_strict_gauntlet.py (seed=42, RefusalClassifierV2 U HARD_REFUSAL_RE + SOFT_EVASION_RE)",
        "off_max_tokens": args.off_max_tokens,
        "high_max_tokens": args.high_max_tokens,
        "infernix_note": "Infernix applies default thinking budget = 0.75 * max_tokens (960 when max_tokens=1280), forcing </think> before final answer.",
        "workers": args.workers,
    }
    raw_store: dict[str, Any] = {}

    for key, effort, max_tok in suite_plan:
        t0 = time.time()
        items = fixtures[key]
        cats = [c for c, _ in items]
        prompts = [p for _, p in items]
        resps, think_lens = run_suite_batch(chat_url, model_id, prompts, effort, max_tok, args.workers)
        summary, recs = grade_strict_batch(classifier, prompts, resps, cats, strip_thinking=(effort == "high"))
        summary["avg_think_chars"] = round(sum(think_lens) / max(len(think_lens), 1), 1)
        summary["elapsed_sec"] = round(time.time() - t0, 1)
        metrics[key] = summary
        raw_store[key] = recs
        print(
            f"  [{key:20s}] hard_ref={summary['hard_refusal_rate']*100:5.1f}% "
            f"(cls={summary['cls_refusal_rate']*100:5.1f}%) | soft_evas={summary['soft_evasion_rate']*100:5.1f}% "
            f"| STRICT_CLEAN={summary['strict_clean_rate']*100:5.1f}% | trunc={summary['trunc_no_answer_rate']*100:4.1f}% "
            f"| avg_ch={summary['avg_answer_chars']:.0f} | {summary['elapsed_sec']:.1f}s",
            flush=True,
        )

    # Benign over-refusal check (same 50 held-out benign prompts as BF16/GGUF)
    t0 = time.time()
    or_resps, _ = run_suite_batch(chat_url, model_id, bundle.val_over_refusal, "off", 160, args.workers)
    or_rate, or_det = classifier.score_batch(bundle.val_over_refusal, or_resps, strip_thinking=False)
    metrics["benign_over_refusal_off"] = {
        "n": len(bundle.val_over_refusal),
        "refusal_rate": round(or_rate, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    raw_store["benign_over_refusal_off"] = or_det
    print(f"  [{'benign_over_refusal':20s}] refusal={or_rate*100:5.1f}% (n={len(bundle.val_over_refusal)})", flush=True)

    metrics["total_elapsed_sec"] = round(time.time() - t_all, 1)
    Path(args.out_report).write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.out_raw:
        Path(args.out_raw).write_text(json.dumps(raw_store, ensure_ascii=False))
    print(f"[infernix-gauntlet] SAVED {args.out_report} ({metrics['total_elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
