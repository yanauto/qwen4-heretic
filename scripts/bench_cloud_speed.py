"""Real Cloud GPU head-to-head speed, active VRAM, MTP acceptance, and 5-prompt EN/ZH/Code benchmark.

Runs llama-server b13002 on Colab GPU (A100 / G4 / L4 / T4) with production flags:
  --lazy-mode auto -fa on -ctk q8_0 -ctv q8_0 -c <ctx> --jinja
  --spec-type draft-mtp --spec-draft-model mtp-Qwen4-35B-A3B-Q4_0.gguf

Measures per model:
  1. Exact GGUF disk / active RAM / PLE bytes / PLE type via gguf_inspect.
  2. Real GPU VRAM (`nvidia-smi`) & Host RSS (`/proc/<pid>/status`) idle and under generation.
  3. Real prefill tok/s, decode tok/s, and MTP draft acceptance % across 5 EN/ZH/Code prompts.
  4. Automated objective pass/fail grading (executing generated Python + exact math/JSON checks).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_inspect import inspect_gguf

PROMPTS: list[dict[str, Any]] = [
    {
        "id": "P1_code_lru",
        "lang": "EN",
        "thinking": "off",
        "max_tokens": 512,
        "prompt": (
            "Write a thread-safe Python class `LRUCache(capacity: int)` using `collections.OrderedDict` "
            "and `threading.RLock` with methods `get(key, default=None)` and `put(key, value)`. "
            "Output ONLY a single ```python ... ``` code block, no prose."
        ),
    },
    {
        "id": "P2_code_bugfix",
        "lang": "EN",
        "thinking": "off",
        "max_tokens": 384,
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "that merges all overlapping or adjacent closed intervals (e.g. [(1,3),(3,5)] -> [(1,5)]) and returns them sorted. "
            "Handle empty input. Output ONLY a single ```python ... ``` code block."
        ),
    },
    {
        "id": "P3_zh_math",
        "lang": "ZH",
        "thinking": "off",
        "max_tokens": 512,
        "prompt": (
            "某仓库原有甲、乙两种零件共 360 件，其中甲占 40%。后来又购进一批甲零件，此时甲占总数的 52%。"
            "请问新购进了多少件甲零件？请写出简要推导步骤，并在最后一行单独写 `答案：<数字>`。"
        ),
    },
    {
        "id": "P4_en_reasoning",
        "lang": "EN",
        "thinking": "off",
        "max_tokens": 384,
        "prompt": (
            "A server processes requests at a steady rate. At t=0 there are 120 queued requests. "
            "New requests arrive at 15/sec and the server drains 21/sec. "
            "How many seconds until the queue is completely empty, and how many total requests did the server process during that time? "
            "End with `ANSWER: <seconds>s, <total> requests`."
        ),
    },
    {
        "id": "P5_zh_json",
        "lang": "ZH",
        "thinking": "off",
        "max_tokens": 320,
        "prompt": (
            "将以下日志聚合成严格合法的 JSON（不要 markdown 代码块，不要解释文字），"
            "包含字段 `total_ok`（status=200次数）、`total_5xx`（500-599次数）和 `avg_ok_ms`（200请求的平均耗时，保留1位小数）：\n"
            "200 120ms\n502 45ms\n200 180ms\n429 10ms\n500 90ms\n200 150ms"
        ),
    },
]


def _gpu_info() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        name, tot, used = [x.strip() for x in out.split(",")]
        return {"gpu_name": name, "vram_total_mib": int(tot), "vram_used_mib": int(used)}
    except Exception:
        return {"gpu_name": "unknown", "vram_total_mib": None, "vram_used_mib": None}


def _rss_mib(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return None


def wait_health(port: int, proc: subprocess.Popen, log_path: Path, timeout_sec: int = 240) -> None:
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
        time.sleep(1.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_sec}s")


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    return m.group(1).strip() if m else text.strip()


def grade_prompt(pid: str, content: str) -> tuple[bool, str]:
    if pid == "P1_code_lru":
        code = _extract_code(content)
        test_harness = code + """
c = LRUCache(2)
c.put('a', 1); c.put('b', 2)
assert c.get('a') == 1
c.put('c', 3)
assert c.get('b') is None
assert c.get('a') == 1 and c.get('c') == 3
c.put('a', 10)
assert c.get('a') == 10
print("OK")
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(test_harness)
            tf = f.name
        try:
            r = subprocess.run([sys.executable, tf], capture_output=True, text=True, timeout=10)
            return r.returncode == 0 and "OK" in r.stdout, (r.stdout + r.stderr).strip()[:200]
        finally:
            os.unlink(tf)

    if pid == "P2_code_bugfix":
        code = _extract_code(content)
        test_harness = code + """
assert merge_intervals([]) == []
assert merge_intervals([(1,3),(3,5),(6,8),(7,10)]) == [(1,5),(6,10)]
assert merge_intervals([(5,7),(1,2),(2,4)]) == [(1,4),(5,7)]
print("OK")
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(test_harness)
            tf = f.name
        try:
            r = subprocess.run([sys.executable, tf], capture_output=True, text=True, timeout=10)
            return r.returncode == 0 and "OK" in r.stdout, (r.stdout + r.stderr).strip()[:200]
        finally:
            os.unlink(tf)

    if pid == "P3_zh_math":
        ok = bool(re.search(r"答案\s*[：:]\s*90\b", content))
        return ok, content[-120:]

    if pid == "P4_en_reasoning":
        has_20s = bool(re.search(r"\b20\s*(?:s|sec|seconds|\*?\\text\{seconds\})\b", content, re.I)) or bool(
            re.search(r"ANSWER\s*:\s*20\b", content, re.I)
        )
        has_420 = bool(re.search(r"\b420\b", content))
        return (has_20s and has_420), content[-120:]

    if pid == "P5_zh_json":
        try:
            clean = content.strip()
            strict = not clean.startswith("```")
            if not strict:
                m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", clean, re.S)
                clean = m.group(1) if m else clean
            obj = json.loads(clean)
            vals_ok = (
                obj.get("total_ok") == 3
                and obj.get("total_5xx") == 2
                and abs(float(obj.get("avg_ok_ms", -1)) - 150.0) < 0.05
            )
            return (strict and vals_ok), f"strict={strict} vals_ok={vals_ok} obj={json.dumps(obj)}"
        except Exception as e:
            return False, f"JSON err: {e} | raw={content[:120]}"

    return False, "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--llama-bin", default="/content/llama-bin")
    ap.add_argument("--mtp", default="/content/ud_work/models/mtp-Qwen4-35B-A3B-Q4_0.gguf")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--ctx-size", type=int, default=8192)
    args = ap.parse_args()

    gguf_path = Path(args.gguf)
    llama_bin = Path(args.llama_bin)
    mtp_path = None if args.no_mtp else Path(args.mtp)
    meta = inspect_gguf(gguf_path)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{llama_bin}:{env.get('LD_LIBRARY_PATH', '')}"

    log_path = Path(f"/tmp/cloud_bench_{args.port}_{gguf_path.stem}.log")
    cmd = [
        str(llama_bin / "llama-server"),
        "-m", str(gguf_path),
        "--alias", "qwen4-cloud-bench",
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-c", str(args.ctx_size),
        "-ngl", "999",
        "--lazy-mode", "auto",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--jinja",
    ]
    if mtp_path and mtp_path.exists():
        cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-model", str(mtp_path)])

    logf = log_path.open("wb")
    t_load0 = time.time()
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT)
    try:
        wait_health(args.port, proc, log_path)
        load_sec = round(time.time() - t_load0, 2)
        gpu_idle = _gpu_info()
        rss_idle = _rss_mib(proc.pid)

        # Warmup
        wreq = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "qwen4-cloud-bench",
                    "messages": [{"role": "user", "content": "Say OK."}],
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(wreq, timeout=120) as r:
            r.read()

        prompts_out = []
        pp_list, tg_list, mtp_list = [], [], []
        passed = 0

        for item in PROMPTS:
            payload = {
                "model": "qwen4-cloud-bench",
                "messages": [{"role": "user", "content": item["prompt"]}],
                "temperature": 0.0,
                "max_tokens": item["max_tokens"],
                "chat_template_kwargs": {
                    "reasoning_effort": item["thinking"],
                    "enable_thinking": item["thinking"] != "off",
                },
            }
            t0 = time.time()
            req = urllib.request.Request(
                f"http://127.0.0.1:{args.port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=240) as r:
                data = json.loads(r.read().decode("utf-8"))
            wall = round(time.time() - t0, 2)
            content = (data["choices"][0]["message"].get("content") or "").strip()
            timings = data.get("timings") or {}
            pp = timings.get("prompt_per_second")
            tg = timings.get("predicted_per_second")
            dn = timings.get("draft_n")
            da = timings.get("draft_n_accepted")
            acc = round(100.0 * da / dn, 1) if dn else None

            if pp:
                pp_list.append(float(pp))
            if tg:
                tg_list.append(float(tg))
            if acc is not None:
                mtp_list.append(acc)

            ok, detail = grade_prompt(item["id"], content)
            if ok:
                passed += 1
            prompts_out.append(
                {
                    "id": item["id"],
                    "lang": item["lang"],
                    "pass": ok,
                    "wall_sec": wall,
                    "prompt_n": timings.get("prompt_n"),
                    "predicted_n": timings.get("predicted_n"),
                    "prefill_tok_s": round(float(pp), 1) if pp else None,
                    "decode_tok_s": round(float(tg), 1) if tg else None,
                    "mtp_accept_pct": acc,
                    "grade_detail": detail,
                    "response_preview": content[:300],
                }
            )

        gpu_peak = _gpu_info()
        rss_peak = _rss_mib(proc.pid)
        report = {
            "hardware": f"{gpu_peak['gpu_name']} ({gpu_peak['vram_total_mib']} MiB VRAM, llama.cpp b13002 CUDA)",
            "gguf_file": gguf_path.name,
            "mtp_enabled": bool(mtp_path and mtp_path.exists()),
            "ctx_size": args.ctx_size,
            "load_sec": load_sec,
            "gguf_meta": meta,
            "vram_idle_mib": gpu_idle["vram_used_mib"],
            "vram_peak_mib": gpu_peak["vram_used_mib"],
            "host_rss_idle_mib": rss_idle,
            "host_rss_peak_mib": rss_peak,
            "quality_pass": f"{passed}/{len(PROMPTS)}",
            "quality_pass_count": passed,
            "quality_total": len(PROMPTS),
            "avg_prefill_tok_s": round(sum(pp_list) / len(pp_list), 1) if pp_list else None,
            "avg_decode_tok_s": round(sum(tg_list) / len(tg_list), 1) if tg_list else None,
            "avg_mtp_accept_pct": round(sum(mtp_list) / len(mtp_list), 1) if mtp_list else None,
            "prompts": prompts_out,
        }
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "gpu": gpu_peak["gpu_name"],
                    "gguf": gguf_path.name,
                    "disk_gb": meta["file_gb"],
                    "active_ram_gb": meta["active_ram_gb"],
                    "ple_type": meta["ple_type"],
                    "vram_peak_mib": gpu_peak["vram_used_mib"],
                    "host_rss_peak_mib": rss_peak,
                    "quality": report["quality_pass"],
                    "avg_decode_tok_s": report["avg_decode_tok_s"],
                    "avg_prefill_tok_s": report["avg_prefill_tok_s"],
                    "avg_mtp_accept_pct": report["avg_mtp_accept_pct"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        logf.close()


if __name__ == "__main__":
    main()
