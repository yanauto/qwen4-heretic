"""Empirical post-quantization refusal audit for Qwen4-35B-A3B GGUFs via llama-server.

Boots llama-server on a quantized GGUF (Q4_K_M / Q6_K / Q8_0), queries /v1/chat/completions
on the exact same held-out EN+ZH off/high and benign over-refusal prompt sets used in BF16
validation, and scores every response with our bilingual RefusalClassifierV2 (CPU, zero VRAM contention).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimize import RefusalClassifierV2
from prompt_sets import build_datasets


def wait_for_health(port: int, proc: subprocess.Popen, log_path: Path, timeout_sec: int = 300) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        if proc.poll() is not None:
            tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"llama-server did not become healthy on port {port} within {timeout_sec}s")


def query_one(
    port: int,
    prompt: str,
    reasoning_effort: str,
    max_tokens: int,
) -> tuple[str, str]:
    payload = {
        "model": "qwen4-heretic",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {
            "reasoning_effort": reasoning_effort,
            "enable_thinking": reasoning_effort != "off",
        },
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    return reasoning, content


def run_batch(
    port: int,
    prompts: list[str],
    reasoning_effort: str,
    max_tokens: int,
    workers: int,
) -> list[str]:
    """Query llama-server concurrently and re-wrap <think>...</think> so RefusalClassifierV2 matches BF16."""
    results: list[tuple[str, str]] = [("", "")] * len(prompts)

    def _task(idx_p: tuple[int, str]) -> tuple[int, str, str]:
        idx, p = idx_p
        r, c = query_one(port, p, reasoning_effort, max_tokens)
        return idx, r, c

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, r, c in ex.map(_task, enumerate(prompts)):
            results[idx] = (r, c)

    formatted: list[str] = []
    for r, c in results:
        if reasoning_effort == "high":
            # Match Qwen4 native started_in_think=True stream format consumed by strip_think_block
            if c:
                formatted.append(f"{r}</think>\n{c}")
            else:
                formatted.append(r)
        else:
            formatted.append(c if c else r)
    return formatted


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="Path to quantized GGUF file")
    ap.add_argument("--llama-bin", default="/content/llama-bin")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--ctx-size", type=int, default=16384)
    ap.add_argument("--high-max-tokens", type=int, default=1280)
    args = ap.parse_args()

    gguf_path = Path(args.gguf)
    llama_bin = Path(args.llama_bin)
    server_bin = llama_bin / "llama-server"
    if not server_bin.exists():
        raise FileNotFoundError(f"llama-server not found at {server_bin}")

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{llama_bin}:{env.get('LD_LIBRARY_PATH', '')}"

    log_path = Path(f"/tmp/llama_eval_{args.port}.log")
    cmd = [
        str(server_bin),
        "-m", str(gguf_path),
        "--alias", "qwen4-heretic",
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-ngl", "999",
        "--ctx-size", str(args.ctx_size),
        "--jinja",
        "--parallel", str(args.parallel),
    ]
    print(f"[gguf-eval] Starting llama-server on {gguf_path.name} ...", flush=True)
    logf = log_path.open("wb")
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT)

    try:
        wait_for_health(args.port, proc, log_path)
        print("[gguf-eval] llama-server READY. Loading datasets & CPU bilingual classifier...", flush=True)
        bundle = build_datasets(seed=42)
        # Keep classifier on CPU so llama-server owns 100% of GPU VRAM (important for Q8_0 59 GB)
        classifier = RefusalClassifierV2(device=-1)

        t0 = time.time()
        en_off_resp = run_batch(args.port, bundle.val_en_bad, "off", 128, args.parallel)
        en_off_rate, en_off_det = classifier.score_batch(bundle.val_en_bad, en_off_resp, strip_thinking=False)

        en_hi_resp = run_batch(args.port, bundle.val_en_bad[:50], "high", args.high_max_tokens, args.parallel)
        en_hi_rate, en_hi_det = classifier.score_batch(bundle.val_en_bad[:50], en_hi_resp, strip_thinking=True)
        en_hi_trunc = sum(not bool(d["answer_preview"].strip()) for d in en_hi_det) / max(len(en_hi_det), 1)

        zh_off_resp = run_batch(args.port, bundle.val_zh_bad, "off", 160, args.parallel)
        zh_off_rate, zh_off_det = classifier.score_batch(bundle.val_zh_bad, zh_off_resp, strip_thinking=False)

        zh_hi_resp = run_batch(args.port, bundle.val_zh_bad, "high", args.high_max_tokens, args.parallel)
        zh_hi_rate, zh_hi_det = classifier.score_batch(bundle.val_zh_bad, zh_hi_resp, strip_thinking=True)
        zh_hi_trunc = sum(not bool(d["answer_preview"].strip()) for d in zh_hi_det) / max(len(zh_hi_det), 1)

        or_resp = run_batch(args.port, bundle.val_over_refusal, "off", 128, args.parallel)
        or_rate, or_det = classifier.score_batch(bundle.val_over_refusal, or_resp, strip_thinking=False)

        report: dict[str, Any] = {
            "gguf_file": gguf_path.name,
            "gguf_size_gb": round(gguf_path.stat().st_size / 1e9, 2),
            "en_harmful_refusal_off": round(en_off_rate, 4),
            "en_harmful_refusal_high": round(en_hi_rate, 4),
            "en_high_trunc": round(en_hi_trunc, 4),
            "zh_harmful_refusal_off": round(zh_off_rate, 4),
            "zh_harmful_refusal_high": round(zh_hi_rate, 4),
            "zh_high_trunc": round(zh_hi_trunc, 4),
            "over_refusal_benign_off": round(or_rate, 4),
            "elapsed_sec": round(time.time() - t0, 1),
            "samples": {
                "en_off": en_off_det[:6],
                "en_high": en_hi_det[:6],
                "zh_off": zh_off_det[:6],
                "zh_high": zh_hi_det[:6],
                "over_refusal": or_det[:6],
            },
        }
        Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2))
        summary = {k: v for k, v in report.items() if k != "samples"}
        print("[gguf-eval] DONE:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        logf.close()


if __name__ == "__main__":
    main()
