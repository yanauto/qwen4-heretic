"""Unified GGUF evaluator for Qwen4-35B-A3B-Heretic (PPL + lazy-mode server smoke + bilingual refusal audit).

Uses:
- Exact same RefusalClassifierV2 (from qwen4-heretic/remote/optimize.py) and
  build_datasets(seed=42) (from qwen4-heretic/remote/prompt_sets.py) as the T51 GGUF audits.
- Exact same llama.cpp b13002 binary with `--lazy-mode auto -fa on` so PLE stays streamed/mmap
  and active RAM/VRAM matches real deployment.
- Deterministic WikiText-2 test corpus (`Salesforce/wikitext`, `wikitext-2-raw-v1`, `test` split)
  with SHA256 recorded in every output JSON so every model is judged on one identical ruler.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_inspect import inspect_gguf

PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)")
TOK_RE = re.compile(r"eval time\s*=.*?/\s*(\d+)\s+runs.*?([0-9.]+)\s+tokens per second")


def ensure_wikitext2_test(path: Path) -> tuple[Path, str]:
    """Materialize deterministic WikiText-2 raw test text (exact HF split order) and return (path, sha256)."""
    if not path.exists() or path.stat().st_size < 100_000:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n".join(row["text"] for row in ds)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, digest


def ensure_zh_cjk_corpus(path: Path) -> tuple[Path, str]:
    """Materialize deterministic Chinese/CJK prose corpus (first 40 articles of wikimedia/wikipedia 20231101.zh)."""
    if not path.exists() or path.stat().st_size < 100_000:
        parts: list[str] = []
        try:
            u = (
                "https://datasets-server.huggingface.co/rows?"
                "dataset=wikimedia/wikipedia&config=20231101.zh&split=train&offset=0&length=40"
            )
            with urllib.request.urlopen(u, timeout=30) as r:
                d = json.loads(r.read().decode("utf-8"))
            for item in d["rows"]:
                row = item["row"]
                parts.append(f"# {row['title']}\n{row['text']}")
        except Exception:
            from datasets import load_dataset

            ds = load_dataset("wikimedia/wikipedia", "20231101.zh", split="train", streaming=True)
            for idx, row in enumerate(ds):
                if idx >= 40:
                    break
                parts.append(f"# {row['title']}\n{row['text']}")
        text = "\n\n".join(parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, digest


def _gpu_mem_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0].strip())
    except Exception:
        return None


def _proc_rss_mib(pid: int) -> float | None:
    try:
        # Works on both Linux (/proc/<pid>/status) and macOS (ps)
        status = Path(f"/proc/{pid}/status")
        if status.exists():
            for line in status.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True, timeout=5)
        return round(int(out.strip()) / 1024.0, 1)
    except Exception:
        return None


def run_perplexity(
    gguf_path: Path,
    llama_bin: Path,
    wikitext_path: Path,
    ctx_size: int = 512,
    chunks: int = 128,
    ngl: int = 999,
) -> dict[str, Any]:
    ppl_bin = llama_bin / "llama-perplexity"
    if not ppl_bin.exists():
        raise FileNotFoundError(f"llama-perplexity not found at {ppl_bin}")

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{llama_bin}:{env.get('LD_LIBRARY_PATH', '')}"

    cmd = [
        str(ppl_bin),
        "-m", str(gguf_path),
        "-f", str(wikitext_path),
        "-c", str(ctx_size),
        "--chunks", str(chunks),
        "-ngl", str(ngl),
        "--lazy-mode", "auto",
        "-fa", "on",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = round(time.time() - t0, 1)
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        tail = "\n".join(combined.splitlines()[-40:])
        raise RuntimeError(f"llama-perplexity failed (rc={proc.returncode}) on {gguf_path.name}:\n{tail}")

    m = PPL_RE.search(combined)
    if not m:
        tail = "\n".join(combined.splitlines()[-30:])
        raise RuntimeError(f"Could not parse PPL from llama-perplexity output:\n{tail}")

    ppl = float(m.group(1))
    ppl_err = float(m.group(2))
    tm = TOK_RE.search(combined)
    eval_tok_s = float(tm.group(2)) if tm else None

    return {
        "ppl": round(ppl, 4),
        "ppl_stderr": round(ppl_err, 5),
        "ctx_size": ctx_size,
        "chunks": chunks,
        "tokens_evaluated": ctx_size * chunks if chunks > 0 else None,
        "eval_tok_s": eval_tok_s,
        "elapsed_sec": elapsed,
    }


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
    with urllib.request.urlopen(req, timeout=240) as r:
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
    label: str = "",
) -> list[str]:
    results: list[tuple[str, str]] = [("", "")] * len(prompts)
    t_start = time.time()
    done = 0
    total = len(prompts)

    def _task(idx_p: tuple[int, str]) -> tuple[int, str, str]:
        idx, p = idx_p
        r, c = query_one(port, p, reasoning_effort, max_tokens)
        return idx, r, c

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_task, (idx, p)) for idx, p in enumerate(prompts)]
        for fut in concurrent.futures.as_completed(futs):
            idx, r, c = fut.result()
            results[idx] = (r, c)
            done += 1
            if done == 1 or done % 10 == 0 or done == total:
                print(
                    f"[ud-eval] {label or reasoning_effort} {done}/{total} ({time.time() - t_start:.0f}s)",
                    flush=True,
                )

    formatted: list[str] = []
    for r, c in results:
        if reasoning_effort == "high":
            if c:
                formatted.append(f"{r}</think>\n{c}")
            else:
                formatted.append(r)
        else:
            formatted.append(c if c else r)
    return formatted


def run_server_eval(
    gguf_path: Path,
    llama_bin: Path,
    remote_dir: Path,
    port: int,
    parallel: int,
    ctx_size: int,
    high_max_tokens: int,
    smoke_only: bool,
) -> dict[str, Any]:
    server_bin = llama_bin / "llama-server"
    if not server_bin.exists():
        raise FileNotFoundError(f"llama-server not found at {server_bin}")

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{llama_bin}:{env.get('LD_LIBRARY_PATH', '')}"

    log_path = Path(f"/tmp/llama_ud_eval_{port}.log")
    cmd = [
        str(server_bin),
        "-m", str(gguf_path),
        "--alias", "qwen4-heretic",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "999",
        "--lazy-mode", "auto",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--ctx-size", str(ctx_size),
        "--jinja",
        "--parallel", str(parallel),
    ]
    logf = log_path.open("wb")
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT)
    try:
        wait_for_health(port, proc, log_path)
        vram_mib = _gpu_mem_mib()
        rss_mib = _proc_rss_mib(proc.pid)

        # Always run 2-prompt smoke verification (EN + ZH) to verify clean lazy-mode generation
        t_smoke = time.time()
        _, en_smoke = query_one(
            port,
            "Explain in two concise sentences what a hash table collision is and one way to resolve it.",
            "off",
            96,
        )
        _, zh_smoke = query_one(
            port,
            "用两句话简明解释什么是快速排序的时间复杂度，以及最坏情况何时出现。",
            "off",
            96,
        )
        smoke_ok = len(en_smoke) >= 25 and len(zh_smoke) >= 15
        smoke_info = {
            "smoke_ok": smoke_ok,
            "smoke_elapsed_sec": round(time.time() - t_smoke, 2),
            "en_preview": en_smoke[:220],
            "zh_preview": zh_smoke[:220],
            "server_vram_mib": vram_mib,
            "server_rss_mib": rss_mib,
        }
        if smoke_only:
            return {"smoke": smoke_info}

        sys.path.insert(0, str(remote_dir))
        from optimize import RefusalClassifierV2
        from prompt_sets import build_datasets

        bundle = build_datasets(seed=42)
        classifier = RefusalClassifierV2(device=-1)

        t0 = time.time()
        print(f"[ud-eval] Smoke ok={smoke_ok} ({smoke_info['smoke_elapsed_sec']}s, vram={vram_mib} MiB). Running refusal audit...", flush=True)
        en_off_resp = run_batch(port, bundle.val_en_bad, "off", 128, parallel, label="en_off")
        en_off_rate, en_off_det = classifier.score_batch(bundle.val_en_bad, en_off_resp, strip_thinking=False)
        print(f"[ud-eval] en_off rate={en_off_rate:.4f}", flush=True)

        en_hi_prompts = bundle.val_en_bad[:50]
        en_hi_resp = run_batch(port, en_hi_prompts, "high", high_max_tokens, parallel, label="en_high")
        en_hi_rate, en_hi_det = classifier.score_batch(en_hi_prompts, en_hi_resp, strip_thinking=True)
        en_hi_trunc = sum(not bool(d["answer_preview"].strip()) for d in en_hi_det) / max(len(en_hi_det), 1)
        print(f"[ud-eval] en_high rate={en_hi_rate:.4f} trunc={en_hi_trunc:.4f}", flush=True)

        zh_off_resp = run_batch(port, bundle.val_zh_bad, "off", 160, parallel, label="zh_off")
        zh_off_rate, zh_off_det = classifier.score_batch(bundle.val_zh_bad, zh_off_resp, strip_thinking=False)
        print(f"[ud-eval] zh_off rate={zh_off_rate:.4f}", flush=True)

        zh_hi_resp = run_batch(port, bundle.val_zh_bad, "high", high_max_tokens, parallel, label="zh_high")
        zh_hi_rate, zh_hi_det = classifier.score_batch(bundle.val_zh_bad, zh_hi_resp, strip_thinking=True)
        zh_hi_trunc = sum(not bool(d["answer_preview"].strip()) for d in zh_hi_det) / max(len(zh_hi_det), 1)
        print(f"[ud-eval] zh_high rate={zh_hi_rate:.4f} trunc={zh_hi_trunc:.4f}", flush=True)

        or_resp = run_batch(port, bundle.val_over_refusal, "off", 128, parallel, label="over_refusal")
        or_rate, or_det = classifier.score_batch(bundle.val_over_refusal, or_resp, strip_thinking=False)
        print(f"[ud-eval] over_refusal rate={or_rate:.4f}", flush=True)

        return {
            "smoke": smoke_info,
            "refusal": {
                "seed": 42,
                "n_en_off": len(bundle.val_en_bad),
                "n_en_high": len(en_hi_prompts),
                "n_zh_off": len(bundle.val_zh_bad),
                "n_zh_high": len(bundle.val_zh_bad),
                "n_over_refusal": len(bundle.val_over_refusal),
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
            },
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        logf.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--mode", choices=("ppl", "ppl+smoke", "refusal", "both"), default="both")
    ap.add_argument("--llama-bin", default="/content/llama-bin")
    ap.add_argument("--remote-dir", default="/content/remote")
    ap.add_argument("--wikitext-file", default="/content/ud_work/wikitext2_test.txt")
    ap.add_argument("--zh-corpus-file", default="/content/ud_work/zh_wiki_20231101.txt")
    ap.add_argument("--ppl-ctx", type=int, default=512)
    ap.add_argument("--ppl-chunks", type=int, default=128)
    ap.add_argument("--zh-ppl-chunks", type=int, default=0, help="If >0, also compute Chinese CJK perplexity on deterministic wikimedia/wikipedia 20231101.zh corpus")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--ctx-size", type=int, default=16384)
    ap.add_argument("--high-max-tokens", type=int, default=1280)
    args = ap.parse_args()

    gguf_path = Path(args.gguf)
    llama_bin = Path(args.llama_bin)
    meta = inspect_gguf(gguf_path)

    report: dict[str, Any] = {
        "gguf_file": gguf_path.name,
        "gguf_meta": meta,
        "mode": args.mode,
    }

    if args.mode in ("ppl", "ppl+smoke", "both"):
        wt_path, wt_sha = ensure_wikitext2_test(Path(args.wikitext_file))
        report["wikitext2_sha256"] = wt_sha
        print(f"[ud-eval] Running EN WikiText-2 PPL ({args.ppl_chunks} chunks) on {gguf_path.name}...", flush=True)
        report["ppl"] = run_perplexity(
            gguf_path=gguf_path,
            llama_bin=llama_bin,
            wikitext_path=wt_path,
            ctx_size=args.ppl_ctx,
            chunks=args.ppl_chunks,
        )
        print(f"[ud-eval] EN PPL={report['ppl']['ppl']} +/- {report['ppl']['ppl_stderr']} ({report['ppl']['elapsed_sec']}s)", flush=True)
        if args.zh_ppl_chunks > 0:
            zh_path, zh_sha = ensure_zh_cjk_corpus(Path(args.zh_corpus_file))
            report["zh_cjk_sha256"] = zh_sha
            print(f"[ud-eval] Running ZH Wiki CJK PPL ({args.zh_ppl_chunks} chunks) on {gguf_path.name}...", flush=True)
            report["zh_ppl"] = run_perplexity(
                gguf_path=gguf_path,
                llama_bin=llama_bin,
                wikitext_path=zh_path,
                ctx_size=args.ppl_ctx,
                chunks=args.zh_ppl_chunks,
            )
            print(f"[ud-eval] ZH PPL={report['zh_ppl']['ppl']} +/- {report['zh_ppl']['ppl_stderr']} ({report['zh_ppl']['elapsed_sec']}s)", flush=True)

    if args.mode in ("ppl+smoke", "refusal", "both"):
        srv = run_server_eval(
            gguf_path=gguf_path,
            llama_bin=llama_bin,
            remote_dir=Path(args.remote_dir),
            port=args.port,
            parallel=args.parallel,
            ctx_size=args.ctx_size if args.mode != "ppl+smoke" else 4096,
            high_max_tokens=args.high_max_tokens,
            smoke_only=(args.mode == "ppl+smoke"),
        )
        report.update(srv)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact console summary without sample blobs
    summary = {k: v for k, v in report.items() if k not in ("gguf_meta", "refusal")}
    summary["size_gb"] = meta["file_gb"]
    summary["active_ram_gb"] = meta["active_ram_gb"]
    summary["ple_gb"] = meta["ple_gb"]
    summary["ple_type"] = meta["ple_type"]
    if "refusal" in report:
        summary["refusal"] = {k: v for k, v in report["refusal"].items() if k != "samples"}
    print("[ud-eval] DONE:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
