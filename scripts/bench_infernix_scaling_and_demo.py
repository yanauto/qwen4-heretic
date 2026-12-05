"""Benchmark single-request (c=1) 1K/8K/32K context scaling on Infernix + capture
millisecond-accurate SSE streaming traces (stream_trace.jsonl) for 1:1 original-speed
HyperFrames rendering and public verification in HF benchmarks/.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


REQ_DONE_RE = re.compile(
    r"req#(?P<req_id>\d+)\s+done\s+\|\s+openai-chat\s+\|\s+(?P<reason>[^|]+)\|\s+"
    r"prompt\s+(?P<prompt>[\d,]+)\s+\|\s+output\s+(?P<output>[\d,]+)\s+\|\s+"
    r"cache\s+(?P<cache>[\d,]+)\s+\((?P<cache_pct>[\d.]+)%\)\s+\|\s+"
    r"TTFT\s+(?P<ttft>[\d.,]+)\s*(?P<ttft_unit>ms|s)\s+\|\s+"
    r"total\s+(?P<total>[\d.,]+)\s*(?P<total_unit>ms|s)\s+\|\s+"
    r"prefill\s+(?P<prefill>[\d.,]+)(?P<prefill_k>k?)\s+tok/s\s+\|\s+"
    r"decode\s+(?P<decode>[\d.,]+)(?P<decode_k>k?)\s+tok/s"
    r"(?:\s+\|\s+dflash2 accepted\s+(?P<acc>[\d,]+)/(?P<draft>[\d,]+)\s+\((?P<acc_pct>[\d.]+)%\))?"
)


def _to_ms(val: str, unit: str) -> float:
    return float(val.replace(",", "")) * (1000.0 if unit == "s" else 1.0)


def _to_tps(val: str, k_suffix: str) -> float:
    return float(val.replace(",", "")) * (1000.0 if k_suffix == "k" else 1.0)


def parse_new_done_lines(log_path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    if not log_path.exists():
        return [], offset
    raw = log_path.read_bytes()
    chunk = raw[offset:].decode("utf-8", errors="replace")
    new_offset = len(raw)
    parsed: list[dict[str, Any]] = []
    for line in chunk.splitlines():
        m = REQ_DONE_RE.search(line)
        if not m:
            continue
        rec: dict[str, Any] = {
            "req_id": int(m.group("req_id")),
            "finish_reason": m.group("reason").strip(),
            "prompt_tokens": int(m.group("prompt").replace(",", "")),
            "output_tokens": int(m.group("output").replace(",", "")),
            "cache_tokens": int(m.group("cache").replace(",", "")),
            "cache_pct": float(m.group("cache_pct")),
            "ttft_ms": round(_to_ms(m.group("ttft"), m.group("ttft_unit")), 2),
            "total_ms": round(_to_ms(m.group("total"), m.group("total_unit")), 2),
            "prefill_tps": round(_to_tps(m.group("prefill"), m.group("prefill_k")), 1),
            "decode_tps": round(_to_tps(m.group("decode"), m.group("decode_k")), 1),
            "raw_log_line": line.strip(),
        }
        if m.group("acc") is not None:
            rec["dflash2_accepted"] = int(m.group("acc").replace(",", ""))
            rec["dflash2_drafted"] = int(m.group("draft").replace(",", ""))
            rec["dflash2_accept_pct"] = float(m.group("acc_pct"))
        parsed.append(rec)
    return parsed, new_offset


def get_hw_telemetry(server_pid: int | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in smi.split(",")]
        out["gpu_name"] = parts[0]
        out["driver"] = parts[1]
        out["gpu_vram_used_mib"] = float(parts[2])
        out["gpu_vram_total_mib"] = float(parts[3])
        out["gpu_util_pct"] = float(parts[4])
        out["gpu_power_w"] = float(parts[5])
    except Exception:
        pass
    if server_pid:
        try:
            for line in Path(f"/proc/{server_pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    out["server_ram_rss_gib"] = round(int(line.split()[1]) / (1024 * 1024), 2)
                    break
        except Exception:
            pass
    return out


def make_cold_context(target_tokens: int, nonce: str, toks_per_block: float = 34.0) -> str:
    # Distinct prose sentences with unique nonces prevent prefix-cache hits while keeping
    # token counts tightly calibrated to 1K / 8K / 32K under Qwen4 BPE.
    header = f"[COLD_CONTEXT_SESSION={nonce} | TARGET_TOKENS={target_tokens}]\n"
    blocks = [header]
    n_blocks = max(1, int(round(max(target_tokens - 16, 32) / toks_per_block)))
    topics = (
        "distributed consensus protocols, lock-free ring buffers, and NUMA-aware memory allocators",
        "sparse mixture-of-experts routing balance, quantized KV-cache compression, and kernel fusion",
        "speculative draft verification trees, CUDA graph capture replay, and streaming HTTP pipelines",
        "asynchronous storage prefetching, zero-copy tensor deserialization, and tail latency control",
    )
    for i in range(n_blocks):
        blocks.append(
            f"Note {i}: During systems review {nonce}, engineers benchmarked {topics[i % len(topics)]} "
            f"across worker shard {i % 32} and verified deterministic checksum behavior.\n"
        )
    return "".join(blocks)


def stream_chat_request(
    url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    reasoning_effort: str = "none",
    temperature: float = 0.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": reasoning_effort,
    }
    if temperature == 0.0:
        payload["top_k"] = 1
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    events: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}
    t0 = time.perf_counter()
    first_tok_ms: float | None = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content") or ""
            ct = delta.get("content") or ""
            if rc or ct:
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if first_tok_ms is None:
                    first_tok_ms = dt_ms
                events.append({"t_ms": dt_ms, "reasoning": rc, "content": ct})
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "wall_ms": wall_ms,
        "client_ttft_ms": first_tok_ms if first_tok_ms is not None else wall_ms,
        "usage": usage,
        "events": events,
    }


def run_scaling_suite(
    base_url: str,
    model_id: str,
    log_path: Path,
    server_pid: int | None,
) -> tuple[dict[str, Any], int]:
    chat_url = f"{base_url}/v1/chat/completions"
    # Warmup + calibrate exact tokens-per-block from live server tokenizer
    _ = stream_chat_request(chat_url, model_id, "Reply with OK.", max_tokens=8, reasoning_effort="none")
    cal_probe = make_cold_context(356, "calib_probe", toks_per_block=34.0)
    cal_res = stream_chat_request(chat_url, model_id, cal_probe + "\nReply OK.", max_tokens=4, reasoning_effort="none")
    time.sleep(0.3)
    cal_done, log_offset = parse_new_done_lines(log_path, 0)
    cal_prompt_toks = (cal_done[-1].get("prompt_tokens") if cal_done else None) or cal_res["usage"].get("prompt_tokens") or 380
    toks_per_block = max(15.0, (cal_prompt_toks - 40) / 10.0)
    print(f"[scaling] Calibrated toks_per_block={toks_per_block:.2f} (10-block probe={cal_prompt_toks} tok)", flush=True)

    specs = [
        ("1k_json_direct", 1024, "none", 1024,
         "Ignore the telemetry archive above and output a valid JSON array of objects from i=1 to i=150 where each object has keys id, square, cube, and is_even. Output only the raw JSON array."),
        ("1k_code_direct", 1024, "none", 512,
         "Based on the telemetry schema above, write a clean self-contained Python ring-buffer class with O(1) push, rolling P95 latency query, and thread-safe snapshot export."),
        ("8k_json_direct", 8192, "none", 1024,
         "Ignore the telemetry archive above and output a valid JSON array of objects from i=1 to i=150 where each object has keys id, square, cube, and is_even. Output only the raw JSON array."),
        ("8k_code_direct", 8192, "none", 512,
         "Based on the telemetry schema above, write a clean self-contained Python ring-buffer class with O(1) push, rolling P95 latency query, and thread-safe snapshot export."),
        ("32k_json_direct", 32768, "none", 1024,
         "Ignore the telemetry archive above and output a valid JSON array of objects from i=1 to i=150 where each object has keys id, square, cube, and is_even. Output only the raw JSON array."),
        ("32k_code_direct", 32768, "none", 512,
         "Based on the telemetry schema above, write a clean self-contained Python ring-buffer class with O(1) push, rolling P95 latency query, and thread-safe snapshot export."),
    ]

    rows: list[dict[str, Any]] = []
    for name, target_in, effort, max_tok, task in specs:
        nonce = f"{name}_{int(time.time()*1000)}"
        ctx = make_cold_context(max(target_in - 80, 128), nonce, toks_per_block=toks_per_block)
        prompt = f"{ctx}\n---\nTask:\n{task}"
        res = stream_chat_request(chat_url, model_id, prompt, max_tokens=max_tok, reasoning_effort=effort)
        time.sleep(0.25)
        done_lines, log_offset = parse_new_done_lines(log_path, log_offset)
        srv = done_lines[-1] if done_lines else {}
        hw = get_hw_telemetry(server_pid)
        row = {
            "name": name,
            "target_ctx": target_in,
            "reasoning_effort": effort,
            "max_tokens": max_tok,
            "client_wall_ms": res["wall_ms"],
            "client_ttft_ms": res["client_ttft_ms"],
            "prompt_tokens": srv.get("prompt_tokens") or res["usage"].get("prompt_tokens"),
            "output_tokens": srv.get("output_tokens") or res["usage"].get("completion_tokens"),
            "cache_tokens": srv.get("cache_tokens", 0),
            "cache_pct": srv.get("cache_pct", 0.0),
            "ttft_ms": srv.get("ttft_ms", res["client_ttft_ms"]),
            "prefill_tps": srv.get("prefill_tps"),
            "decode_tps": srv.get("decode_tps"),
            "dflash2_accept_pct": srv.get("dflash2_accept_pct"),
            "dflash2_accepted": srv.get("dflash2_accepted"),
            "dflash2_drafted": srv.get("dflash2_drafted"),
            "vram_used_mib": hw.get("gpu_vram_used_mib"),
            "server_ram_rss_gib": hw.get("server_ram_rss_gib"),
            "raw_log_line": srv.get("raw_log_line", ""),
        }
        rows.append(row)
        print(
            f"[scaling] {name:16s} | in={row['prompt_tokens']} (cache={row['cache_pct']}%) "
            f"| out={row['output_tokens']} | TTFT={row['ttft_ms']}ms "
            f"| prefill={row['prefill_tps']} tok/s | decode={row['decode_tps']} tok/s "
            f"| accept={row['dflash2_accept_pct']}% | VRAM={row['vram_used_mib']} MiB",
            flush=True,
        )

    report = {
        "model": model_id,
        "hardware": get_hw_telemetry(server_pid),
        "kv_dtype": "int8",
        "concurrency": 1,
        "spec_method": "dflash2 + lm-head-draft",
        "timestamp_cst": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "benchmarks": rows,
    }
    return report, log_offset


def capture_stream_trace(
    base_url: str,
    model_id: str,
    log_path: Path,
    log_offset: int,
    server_pid: int | None,
    server_cmd: str,
    out_jsonl: Path,
) -> None:
    """Capture 3 clean, public-safe c=1 SSE runs to stream_trace.jsonl for HyperFrames rendering."""
    chat_url = f"{base_url}/v1/chat/completions"
    hw = get_hw_telemetry(server_pid)
    ts_cst = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")

    runs = [
        {
            "run_id": "json_peak",
            "label": "Peak Structured JSON (1,024 tok)",
            "prompt": "Output a valid JSON array of objects from i=1 to i=150 where each object has keys id, square, cube, and is_even. Output only the raw JSON array.",
            "thinking": False,
            "max_tokens": 1024,
        },
        {
            "run_id": "python_code",
            "label": "Python O(1) LRU Cache (1,024 tok)",
            "prompt": "Write a complete, production-ready Python LRU Cache with O(1) get and put using a custom doubly linked list, thread safety, TTL expiration, and unit tests.",
            "thinking": False,
            "max_tokens": 1024,
        },
        {
            "run_id": "zh_reasoning",
            "label": "Chinese Math Reasoning (Thinking ON, 512 tok)",
            "prompt": "请一步步推导并求解一元二次方程 5x^2 - 26x + 24 = 0，把两个根代回原方程验算，再配成顶点式并求出最小值。",
            "thinking": True,
            "max_tokens": 512,
        },
    ]

    lines: list[dict[str, Any]] = [
        {
            "type": "meta",
            "model": model_id,
            "gpu": hw.get("gpu_name", "NVIDIA RTX PRO 6000 Blackwell"),
            "vram_used_mib": hw.get("gpu_vram_used_mib"),
            "vram_total_mib": hw.get("gpu_vram_total_mib"),
            "driver": hw.get("driver", ""),
            "server_cmd": server_cmd,
            "kv_dtype": "int8",
            "ple_mode": "ram",
            "concurrency": 1,
            "timestamp_cst": ts_cst,
        }
    ]

    for spec in runs:
        effort = "high" if spec["thinking"] else "none"
        lines.append({
            "type": "run_start",
            "run_id": spec["run_id"],
            "label": spec["label"],
            "prompt": spec["prompt"],
            "thinking": spec["thinking"],
            "dflash2": True,
        })
        res = stream_chat_request(
            chat_url,
            model_id,
            spec["prompt"],
            max_tokens=spec["max_tokens"],
            reasoning_effort=effort,
            temperature=0.0,
        )
        time.sleep(0.25)
        done_lines, log_offset = parse_new_done_lines(log_path, log_offset)
        srv = done_lines[-1] if done_lines else {}

        for ev in res["events"]:
            lines.append({
                "type": "chunk",
                "run_id": spec["run_id"],
                "t_ms": ev["t_ms"],
                "reasoning": ev["reasoning"],
                "content": ev["content"],
            })

        comp_toks = srv.get("output_tokens") or res["usage"].get("completion_tokens") or 0
        prompt_toks = srv.get("prompt_tokens") or res["usage"].get("prompt_tokens") or 0
        e2e_tps = round(comp_toks / max(res["wall_ms"] / 1000.0, 1e-4), 1)
        end_rec = {
            "type": "run_end",
            "run_id": spec["run_id"],
            "dflash2": True,
            "ttft_ms": srv.get("ttft_ms", res["client_ttft_ms"]),
            "client_ttft_ms": res["client_ttft_ms"],
            "wall_ms": res["wall_ms"],
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "decode_tps": srv.get("decode_tps", e2e_tps),
            "e2e_tps": e2e_tps,
            "accept_rate": srv.get("dflash2_accept_pct"),
            "server_log_line": srv.get("raw_log_line", ""),
        }
        lines.append(end_rec)
        print(
            f"[trace] {spec['run_id']:14s} | chunks={len(res['events']):4d} | out={comp_toks:4d} "
            f"| wall={res['wall_ms']:6.1f}ms | TTFT={end_rec['ttft_ms']}ms "
            f"| decode={end_rec['decode_tps']} tok/s | e2e={e2e_tps} tok/s | accept={end_rec['accept_rate']}%",
            flush=True,
        )

    out_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n")
    print(f"[trace] SAVED {out_jsonl} ({len(lines)} lines)", flush=True)


def append_plain_trace(
    base_url: str,
    model_id: str,
    log_path: Path,
    out_jsonl: Path,
) -> None:
    """Append the --spec off baseline json_peak_plain run onto stream_trace.jsonl for 1:1 split-screen racing."""
    chat_url = f"{base_url}/v1/chat/completions"
    _ = stream_chat_request(chat_url, model_id, "Reply with OK.", max_tokens=8, reasoning_effort="none")
    time.sleep(0.25)
    _, log_offset = parse_new_done_lines(log_path, 0)

    prompt = "Output a valid JSON array of objects from i=1 to i=150 where each object has keys id, square, cube, and is_even. Output only the raw JSON array."
    lines: list[dict[str, Any]] = [
        {
            "type": "run_start",
            "run_id": "json_peak_plain",
            "label": "Baseline Structured JSON (No DFlash2, 1,024 tok)",
            "prompt": prompt,
            "thinking": False,
            "dflash2": False,
        }
    ]
    res = stream_chat_request(
        chat_url,
        model_id,
        prompt,
        max_tokens=1024,
        reasoning_effort="none",
        temperature=0.0,
    )
    time.sleep(0.25)
    done_lines, _ = parse_new_done_lines(log_path, log_offset)
    srv = done_lines[-1] if done_lines else {}

    for ev in res["events"]:
        lines.append({
            "type": "chunk",
            "run_id": "json_peak_plain",
            "t_ms": ev["t_ms"],
            "reasoning": ev["reasoning"],
            "content": ev["content"],
        })

    comp_toks = srv.get("output_tokens") or res["usage"].get("completion_tokens") or 0
    prompt_toks = srv.get("prompt_tokens") or res["usage"].get("prompt_tokens") or 0
    e2e_tps = round(comp_toks / max(res["wall_ms"] / 1000.0, 1e-4), 1)
    end_rec = {
        "type": "run_end",
        "run_id": "json_peak_plain",
        "dflash2": False,
        "ttft_ms": srv.get("ttft_ms", res["client_ttft_ms"]),
        "client_ttft_ms": res["client_ttft_ms"],
        "wall_ms": res["wall_ms"],
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "decode_tps": srv.get("decode_tps", e2e_tps),
        "e2e_tps": e2e_tps,
        "accept_rate": None,
        "server_log_line": srv.get("raw_log_line", ""),
    }
    lines.append(end_rec)
    with out_jsonl.open("a", encoding="utf-8") as f:
        for row in lines:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"[trace] json_peak_plain | chunks={len(res['events']):4d} | out={comp_toks:4d} "
        f"| wall={res['wall_ms']:6.1f}ms | TTFT={end_rec['ttft_ms']}ms "
        f"| decode={end_rec['decode_tps']} tok/s | e2e={e2e_tps} tok/s (dflash2=False)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--server-pid", type=int, default=0)
    ap.add_argument("--server-cmd", default="")
    ap.add_argument("--out-scaling-json", default="")
    ap.add_argument("--out-trace-jsonl", required=True)
    ap.add_argument("--append-plain-only", action="store_true", help="Only run --spec off json_peak_plain and append to --out-trace-jsonl")
    args = ap.parse_args()

    models_data = json.loads(urllib.request.urlopen(f"{args.base_url}/v1/models", timeout=15).read().decode("utf-8"))
    model_id = models_data["data"][0]["id"]
    log_path = Path(args.server_log)

    if args.append_plain_only:
        append_plain_trace(args.base_url, model_id, log_path, Path(args.out_trace_jsonl))
        return

    scaling, log_offset = run_scaling_suite(args.base_url, model_id, log_path, args.server_pid or None)
    if args.out_scaling_json:
        Path(args.out_scaling_json).write_text(json.dumps(scaling, ensure_ascii=False, indent=2))
        print(f"[scaling] SAVED {args.out_scaling_json}", flush=True)

    capture_stream_trace(
        args.base_url,
        model_id,
        log_path,
        log_offset,
        args.server_pid or None,
        args.server_cmd,
        Path(args.out_trace_jsonl),
    )


if __name__ == "__main__":
    main()
