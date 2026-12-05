"""EXP-W2-05B Part 3: Controlled 5-point PLE factorial ablation on unmodified stock llama.cpp b13002.

Compares on the IDENTICAL Qwen4-35B-A3B-Heretic-IQ4_XS non-PLE skeleton:
  1. 16H_Q4_0        (11.52 GB PLE, 31.52 GB total) — baseline
  2. 8H_Bigram_Q4_0  ( 5.76 GB PLE, 25.76 GB total) — trigram heads zeroed, 8 bigram heads exact Q4_0
  3. 16H_Q2_0        ( 5.76 GB PLE, 25.76 GB total) — exact iso-size 5.76 GB 16-head competitor
  4. 16H_Q1_0        ( 2.88 GB PLE, 22.88 GB total) — 1-bit 16-head
  5. 8H_Bigram_Q1_0  ( 1.44 GB PLE, 21.44 GB total) — extreme 1.44 GB PLE (-93.4% vs Q8_0)

Measures BOTH EN WikiText-2 (65,536 tok) AND ZH Wikipedia CJK (32,768 tok) PPL, prefill tok/s,
and 3-prompt bilingual coherence smoke via llama-server (--lazy-mode auto -fa on).
"""

from __future__ import annotations

import argparse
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

from make_bigram_ple_gguf import truncate_ple_to_bigram
from gguf_swap_ple import swap_ple_tensor

PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)")
TOK_RE = re.compile(r"eval time\s*=.*?/\s*(\d+)\s+runs.*?([0-9.]+)\s+tokens per second")


def ensure_wikitext2_test(path: Path) -> tuple[Path, str]:
    if not path.exists() or path.stat().st_size < 100_000:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n".join(row["text"] for row in ds)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_zh_cjk_corpus(path: Path) -> tuple[Path, str]:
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
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def run_ppl(
    gguf_path: Path,
    llama_bin: Path,
    corpus_path: Path,
    ctx_size: int,
    chunks: int,
    ngl: int = 999,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{llama_bin}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        str(llama_bin / "llama-perplexity"),
        "-m", str(gguf_path),
        "-f", str(corpus_path),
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
        tail = "\n".join(combined.splitlines()[-35:])
        raise RuntimeError(f"llama-perplexity failed rc={proc.returncode} on {gguf_path.name}:\n{tail}")
    m = PPL_RE.search(combined)
    if not m:
        tail = "\n".join(combined.splitlines()[-25:])
        raise RuntimeError(f"Could not parse PPL on {gguf_path.name}:\n{tail}")
    tm = TOK_RE.search(combined)
    return {
        "ppl": round(float(m.group(1)), 4),
        "ppl_stderr": round(float(m.group(2)), 5),
        "ctx_size": ctx_size,
        "chunks": chunks,
        "tokens_evaluated": ctx_size * chunks,
        "eval_tok_s": float(tm.group(2)) if tm else None,
        "elapsed_sec": elapsed,
    }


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
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        return None
    return None


def run_bilingual_smoke(gguf_path: Path, llama_bin: Path, port: int = 8097) -> dict[str, Any]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{llama_bin}:{env.get('LD_LIBRARY_PATH', '')}"
    log_path = gguf_path.with_suffix(".srv.log")
    cmd = [
        str(llama_bin / "llama-server"),
        "-m", str(gguf_path),
        "--port", str(port),
        "-c", "2048",
        "-np", "1",
        "-ngl", "999",
        "--lazy-mode", "auto",
        "-fa", "on",
    ]
    prompts = [
        ("en_fact", "In one concise sentence, explain why a neural network uses LayerNorm or RMSNorm."),
        ("zh_fact", "用一句简明扼要的中文解释为什么现代大语言模型普遍使用旋转位置编码（RoPE）。"),
        ("code_math", "What is 17 * 23? Answer with just the integer."),
    ]
    samples: dict[str, str] = {}
    gpu_mib = None
    rss_mib = None
    with log_path.open("w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            t0 = time.time()
            healthy = False
            while time.time() - t0 < 180:
                if proc.poll() is not None:
                    tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-30:])
                    raise RuntimeError(f"llama-server exited rc={proc.returncode}:\n{tail}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200:
                            healthy = True
                            break
                except Exception:
                    pass
                time.sleep(1.5)
            if not healthy:
                raise TimeoutError("llama-server health timeout")

            for key, prompt in prompts:
                payload = {
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 96,
                    "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
                }
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.loads(r.read().decode("utf-8"))
                samples[key] = (d["choices"][0]["message"].get("content") or "").strip()

            gpu_mib = _gpu_mem_mib()
            rss_mib = _proc_rss_mib(proc.pid)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            log_path.unlink(missing_ok=True)
    return {"gpu_mem_mib": gpu_mib, "rss_mib": rss_mib, "samples": samples}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-gguf", required=True)
    ap.add_argument("--donor-q2", required=True)
    ap.add_argument("--donor-q1", required=True)
    ap.add_argument("--llama-bin", default="/content/llama-bin")
    ap.add_argument("--work-dir", default="/content/work/w2_05b_ple")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    llama_bin = Path(args.llama_bin)
    base_gguf = Path(args.base_gguf)
    donor_q2 = Path(args.donor_q2)
    donor_q1 = Path(args.donor_q1)

    en_path, en_sha = ensure_wikitext2_test(work / "wikitext2_test.txt")
    zh_path, zh_sha = ensure_zh_cjk_corpus(work / "zh_wiki_40.txt")
    print(f"[w2-05b-p3] EN sha256={en_sha[:16]}... | ZH sha256={zh_sha[:16]}...", flush=True)

    results: list[dict[str, Any]] = []

    def eval_variant(tag: str, gguf: Path, ple_desc: str, ple_gb: float, delete_after: bool, build_meta: dict[str, Any] | None = None) -> None:
        print(f"\n[w2-05b-p3] === Evaluating {tag} ({ple_desc}, {gguf.stat().st_size / 1e9:.3f} GB) ===", flush=True)
        en = run_ppl(gguf, llama_bin, en_path, ctx_size=512, chunks=128)
        print(f"[w2-05b-p3] {tag} EN WT2 PPL = {en['ppl']:.4f} +/- {en['ppl_stderr']:.5f} ({en['eval_tok_s']} tok/s, {en['elapsed_sec']}s)", flush=True)
        zh = run_ppl(gguf, llama_bin, zh_path, ctx_size=512, chunks=64)
        print(f"[w2-05b-p3] {tag} ZH CJK PPL = {zh['ppl']:.4f} +/- {zh['ppl_stderr']:.5f} ({zh['eval_tok_s']} tok/s, {zh['elapsed_sec']}s)", flush=True)
        smoke = run_bilingual_smoke(gguf, llama_bin)
        print(f"[w2-05b-p3] {tag} smoke gpu={smoke['gpu_mem_mib']} MiB rss={smoke['rss_mib']} MiB code_math={smoke['samples'].get('code_math')!r}", flush=True)
        rec = {
            "variant": tag,
            "ple_config": ple_desc,
            "ple_size_gb": round(ple_gb, 3),
            "file_size_gb": round(gguf.stat().st_size / 1e9, 3),
            "en_wikitext2": en,
            "zh_wikipedia_cjk": zh,
            "smoke": smoke,
        }
        if build_meta is not None:
            rec["build_meta"] = build_meta
        results.append(rec)
        # Incremental checkpoint save so partial results survive any VM hiccup
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "experiment": "EXP-W2-05B-Part3-Bigram-PLE-Ablation",
            "skeleton": base_gguf.name,
            "llama_cpp_tag": "b13002",
            "en_wikitext2_sha256": en_sha,
            "zh_cjk_sha256": zh_sha,
            "variants": results,
        }
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        if delete_after and gguf.exists():
            gguf.unlink()

    # 1. Baseline 16-Head Q4_0 (11.52 GB PLE)
    eval_variant("16H_Q4_0", base_gguf, "16-head Q4_0 (8 bigram + 8 trigram)", 11.520, delete_after=False)

    # 2. 8-Head Bigram-Only Q4_0 (5.76 GB PLE)
    bg_q4 = work / "IQ4_XS_8H_Bigram_Q4_0.gguf"
    m_bg4 = truncate_ple_to_bigram(base_gguf, bg_q4, keep_heads=8)
    eval_variant("8H_Bigram_Q4_0", bg_q4, "8-head Bigram-Only Q4_0 (trigrams zeroed)", 5.760, delete_after=True, build_meta=m_bg4)

    # 3. 16-Head Q2_0 (5.76 GB PLE — exact iso-size competitor to 8H_Bigram_Q4_0)
    h16_q2 = work / "IQ4_XS_16H_Q2_0.gguf"
    m_q2 = swap_ple_tensor(base_gguf, donor_q2, h16_q2)
    eval_variant("16H_Q2_0", h16_q2, "16-head Q2_0 (iso-size 5.76 GB)", 5.760, delete_after=True, build_meta=m_q2)

    # 4. 16-Head Q1_0 (2.88 GB PLE) -> keep briefly to build 8H_Bigram_Q1_0
    h16_q1 = work / "IQ4_XS_16H_Q1_0.gguf"
    m_q1 = swap_ple_tensor(base_gguf, donor_q1, h16_q1)
    eval_variant("16H_Q1_0", h16_q1, "16-head Q1_0", 2.880, delete_after=False, build_meta=m_q1)

    # 5. 8-Head Bigram-Only Q1_0 (1.44 GB PLE — extreme -93.4% vs Q8_0)
    bg_q1 = work / "IQ4_XS_8H_Bigram_Q1_0.gguf"
    m_bg1 = truncate_ple_to_bigram(h16_q1, bg_q1, keep_heads=8)
    h16_q1.unlink(missing_ok=True)
    eval_variant("8H_Bigram_Q1_0", bg_q1, "8-head Bigram-Only Q1_0 (trigrams zeroed)", 1.440, delete_after=True, build_meta=m_bg1)

    # Compute deltas relative to 16H_Q4_0 baseline
    base_en = results[0]["en_wikitext2"]["ppl"]
    base_zh = results[0]["zh_wikipedia_cjk"]["ppl"]
    for r in results:
        r["en_ppl_delta_abs"] = round(r["en_wikitext2"]["ppl"] - base_en, 4)
        r["en_ppl_delta_pct"] = round(100.0 * (r["en_wikitext2"]["ppl"] / base_en - 1.0), 2)
        r["zh_ppl_delta_abs"] = round(r["zh_wikipedia_cjk"]["ppl"] - base_zh, 4)
        r["zh_ppl_delta_pct"] = round(100.0 * (r["zh_wikipedia_cjk"]["ppl"] / base_zh - 1.0), 2)

    final = {
        "experiment": "EXP-W2-05B-Part3-Bigram-PLE-Ablation",
        "skeleton": base_gguf.name,
        "llama_cpp_tag": "b13002",
        "en_wikitext2_sha256": en_sha,
        "zh_cjk_sha256": zh_sha,
        "variants": results,
    }
    Path(args.out_json).write_text(json.dumps(final, indent=2, ensure_ascii=False))
    print("\n[w2-05b-p3] === SUMMARY TABLE ===", flush=True)
    for r in results:
        print(
            f"  {r['variant']:15s} | PLE={r['ple_size_gb']:5.2f}GB | "
            f"EN={r['en_wikitext2']['ppl']:.4f} ({r['en_ppl_delta_pct']:+.2f}%) | "
            f"ZH={r['zh_wikipedia_cjk']['ppl']:.4f} ({r['zh_ppl_delta_pct']:+.2f}%) | "
            f"EN_tok/s={r['en_wikitext2']['eval_tok_s']}",
            flush=True,
        )
    print("W2_05B_PART3_DONE", flush=True)


if __name__ == "__main__":
    main()
