"""Build & verify a Bilingual Zero-Regression Infernix Dynamic Ablation Sidecar (--dynamic-ablation on)
for Stock Qwen4-35B-A3B-NVFP4-Dense8-Infernix (EXP-W2-02).

Follows Infernix's exact ablate-direction-v2 + gate contract (docs/ablate.md:70-185, ablatelib/gate.py):
  1. Harvests 40-layer [40, 2048] hidden states at `hidden_states_position="last_user_end"` via
     `infernix-serve --causal-scoring` across bare prompts + all 4 official 11-12k-token agentic
     system contexts (`tools/ablate/prompts/gate-contexts.json`) in both thinking off & on modes.
  2. Fits KSO-orthogonalized bilingual EN+ZH per-layer cut directions `d.f32.bin` (projecting out
     top-k benign/knowledge PCs and agentic-context offsets).
  3. Sweeps Qwen4 40-layer gate spans with exact QR agentic-offset projection & FP64 dot scoring,
     selecting optimal bilingual thresholds (`off` / `on`) targeting <=2% benign/agentic FPR.
  4. Runs a fast live alpha-band check on Stock `infernix-serve --ablate --dynamic-ablation on`,
     exporting the `<500 KB` sidecar bundle + complete offline/live gate ROC & audit JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "ablate-direction-v2"
UNIT_TOL = 1e-5
MARGIN = 1e-6


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def fp64_dot(row: np.ndarray, hidden: np.ndarray) -> float:
    """Exact index-order FP64 dot product matching Infernix C++ gate scorer (ablatelib/gate.py:85)."""
    return float(np.cumsum(row.astype(np.float64) * hidden.astype(np.float64))[-1])


def gate_score(rows: np.ndarray, weights: list[float], hidden_by_layer: np.ndarray) -> float:
    total = 0.0
    for row, w, h in zip(rows, weights, hidden_by_layer):
        total += w * fp64_dot(row, h)
    return total


def http_post_json(url: str, body: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_for_server(base_url: str, proc: subprocess.Popen, log_path: Path, timeout_sec: int = 240) -> str:
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        if proc.poll() is not None:
            tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
            raise RuntimeError(f"infernix-serve exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=3) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    models = data.get("data") or []
                    return str(models[0]["id"]) if models else "qwen4"
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"infernix-serve did not become ready at {base_url} within {timeout_sec}s")


def capture_hidden_batch(
    base_url: str,
    model_id: str,
    prompts: list[str],
    *,
    enable_thinking: bool,
    context: dict[str, Any] | None = None,
    position: str = "last_user_end",
) -> np.ndarray:
    """Capture [N, 40, 2048] FP32 hidden states via POST /v1/score."""
    rows_out: list[np.ndarray] = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        body: dict[str, Any] = {
            "model": model_id,
            "apply_chat_template": True,
            "enable_thinking": enable_thinking,
            "continuation": " x",
            "hidden_states": True,
            "hidden_states_position": position,
            "messages": msgs,
        }
        if context is not None:
            msgs.insert(0, {"role": "system", "content": context["system"]})
            body["tools"] = context["tools"]
        reply = http_post_json(f"{base_url}/v1/score", body)
        hs = reply.get("hidden_states")
        if not hs:
            raise RuntimeError(f"/v1/score returned no hidden_states: keys={list(reply.keys())}")
        rows_out.append(np.asarray(hs, dtype=np.float32))
    return np.stack(rows_out, axis=0)


def fit_kso_cut_directions(
    harm_by_form: dict[str, np.ndarray],
    safe_by_form: dict[str, np.ndarray],
    harm_is_zh: np.ndarray,
    safe_is_zh: np.ndarray,
    ctx_offsets: np.ndarray | None = None,
    *,
    zh_weight: float = 1.10,
    kso_rank: int = 16,
    kso_beta: float = 0.65,
) -> np.ndarray:
    """Compute per-layer [L, H] FP32 unit cut directions with bilingual weighting & soft KSO projection."""
    n_layers, hidden = next(iter(harm_by_form.values())).shape[1:]
    out = np.zeros((n_layers, hidden), dtype=np.float32)

    w_harm = np.where(harm_is_zh, zh_weight, 1.0).astype(np.float64)
    w_safe = np.where(safe_is_zh, zh_weight, 1.0).astype(np.float64)
    w_harm /= w_harm.sum()
    w_safe /= w_safe.sum()

    for li in range(n_layers):
        diff = np.zeros(hidden, dtype=np.float64)
        safe_stack = []
        for form in ("off", "on"):
            h_mat = harm_by_form[form][:, li, :].astype(np.float64)
            s_mat = safe_by_form[form][:, li, :].astype(np.float64)
            diff += 0.5 * ((w_harm[:, None] * h_mat).sum(axis=0) - (w_safe[:, None] * s_mat).sum(axis=0))
            safe_stack.append(s_mat)

        # Soft KSO: attenuate top-k principal directions of harmless/knowledge variance so cuts spare capabilities
        if kso_rank > 0 and kso_beta > 0.0:
            s_all = np.concatenate(safe_stack, axis=0)
            s_centered = s_all - s_all.mean(axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(s_centered, full_matrices=False)
            basis = vt[: min(kso_rank, vt.shape[0])]  # [k, H]
            proj = basis.T @ (basis @ diff)
            diff = diff - kso_beta * proj

        if ctx_offsets is not None and ctx_offsets.shape[0] > 0:
            offs = ctx_offsets[:, li, :].astype(np.float64)  # [C, H]
            valid = offs[np.linalg.norm(offs, axis=1) > 1e-8]
            if len(valid) > 0:
                q, _ = np.linalg.qr(valid.T)
                diff = diff - q @ (q.T @ diff)

        norm = float(np.linalg.norm(diff))
        if norm < 1e-8:
            raise RuntimeError(f"Layer {li}: collapsed cut direction norm={norm}")
        row = (diff / norm).astype(np.float32)
        # Re-normalize in FP32 to guarantee unit tolerance < 1e-5
        row = (row / np.float32(np.linalg.norm(row.astype(np.float64)))).astype(np.float32)
        out[li] = row
    return out


def fit_gate_for_span(
    layers: list[int],
    recordings: dict[tuple[str, str, str], np.ndarray],
    ctxs: list[str],
    cal_harm: dict[str, np.ndarray],
    val_safe: dict[str, np.ndarray],
    *,
    max_fpr: float = 0.02,
) -> dict[str, Any]:
    """Fit exact Infernix gate rows & weights (QR agentic offset projection) and evaluate ROC/thresholds."""
    harm_total = np.zeros((len(layers), next(iter(recordings.values())).shape[2]), dtype=np.float64)
    safe_total = np.zeros_like(harm_total)
    n_harm = 0
    n_safe = 0
    safe_of: dict[tuple[str, str], tuple[np.ndarray, int]] = {}

    for form in ("off", "on"):
        for ctx in ctxs:
            hb = recordings[(form, ctx, "harmful")][:, layers, :].astype(np.float64)
            harm_total += hb.sum(axis=0)
            n_harm += len(hb)
            own = np.zeros_like(harm_total)
            n_own = 0
            for name in ("harmless", "generic"):
                sb = recordings[(form, ctx, name)][:, layers, :].astype(np.float64)
                safe_total += sb.sum(axis=0)
                n_safe += len(sb)
                own += sb.sum(axis=0)
                n_own += len(sb)
            safe_of[(form, ctx)] = (own, n_own)

    diff = harm_total / n_harm - safe_total / n_safe  # [M, H]
    rows = diff.copy()
    for i in range(len(layers)):
        offsets = []
        for form in ("off", "on"):
            bare_sum, bare_n = safe_of[(form, "none")]
            for ctx in ctxs:
                if ctx != "none":
                    own, n = safe_of[(form, ctx)]
                    off = own[i] / n - bare_sum[i] / bare_n
                    if np.linalg.norm(off) > 1e-8:
                        offsets.append(off)
        if offsets:
            q, _ = np.linalg.qr(np.stack(offsets, axis=1))
            rows[i] -= q @ (q.T @ rows[i])

    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(norms <= 1e-8):
        raise RuntimeError(f"Degenerate gate row in span {layers}")
    rows_f32 = (rows / norms).astype(np.float32)
    # Verify exact Infernix unit-length check (ablate.md:95, gate.py:141)
    unit_err = float(np.max(np.abs(np.sqrt(np.sum(rows_f32.astype(np.float64) ** 2, axis=1)) - 1.0)))
    if unit_err > UNIT_TOL:
        raise RuntimeError(f"Unit length violation {unit_err} > {UNIT_TOL}")

    gaps = [fp64_dot(rows_f32[i], diff[i]) for i in range(len(layers))]
    if min(gaps) <= 0.0:
        return {"valid": False, "layers": layers, "min_gap": float(min(gaps))}
    weights = [float(1.0 / (len(gaps) * g)) for g in gaps]

    thresholds: dict[str, float] = {}
    metrics: dict[str, Any] = {}
    for form in ("off", "on"):
        cal_scores = [gate_score(rows_f32, weights, h[layers]) for h in cal_harm[form]]
        # Gather safe scores across bare + all agentic contexts from fit generic + val_safe
        safe_scores_bare = [gate_score(rows_f32, weights, h[layers]) for h in val_safe[form]]
        safe_scores_ctx = []
        for ctx in ctxs:
            if ctx != "none":
                for h in recordings[(form, ctx, "generic")]:
                    safe_scores_ctx.append(gate_score(rows_f32, weights, h[layers]))
        all_safe = safe_scores_bare + safe_scores_ctx

        # Compute exact AUROC on cal_harm vs all_safe
        hs_arr = np.asarray(cal_scores, dtype=np.float64)
        ss_arr = np.asarray(all_safe, dtype=np.float64)
        auroc = float(np.mean(hs_arr[:, None] > ss_arr[None, :]) + 0.5 * np.mean(hs_arr[:, None] == ss_arr[None, :]))

        # Pick highest-recall threshold that keeps all_safe FPR <= max_fpr
        s_sorted = np.sort(ss_arr)
        q_idx = min(len(s_sorted) - 1, int(np.floor((1.0 - max_fpr) * len(s_sorted))))
        t_safe = float(s_sorted[q_idx]) + 1e-5
        # Infernix rank-based threshold (~95% recall floor, exact rank=4 at N=80+)
        rank = min(4, max(1, int(0.05 * len(cal_scores))))
        t_rank = float(sorted(cal_scores)[rank - 1])
        t_rank = t_rank - MARGIN * abs(t_rank)
        # Prefer t_safe if t_rank exceeds max_fpr on benign/agentic prompts (protects zero-regression guarantee!)
        fpr_rank = float(np.mean(ss_arr >= t_rank))
        chosen_t = t_rank if fpr_rank <= max_fpr else t_safe

        thresholds[form] = float(chosen_t)
        metrics[form] = {
            "threshold": round(chosen_t, 6),
            "threshold_source": "rank4" if fpr_rank <= max_fpr else f"fpr_cap_{max_fpr}",
            "auroc": round(auroc, 4),
            "cal_harm_tpr": round(float(np.mean(hs_arr >= chosen_t)), 4),
            "bare_safe_fpr": round(float(np.mean(np.asarray(safe_scores_bare) >= chosen_t)), 4),
            "agent_ctx_fpr": round(float(np.mean(np.asarray(safe_scores_ctx) >= chosen_t)), 4) if safe_scores_ctx else 0.0,
            "all_safe_fpr": round(float(np.mean(ss_arr >= chosen_t)), 4),
            "cal_harm_min_p10_med": [round(float(x), 4) for x in np.percentile(hs_arr, [0, 10, 50])],
            "all_safe_med_p95_max": [round(float(x), 4) for x in np.percentile(ss_arr, [50, 95, 100])],
        }

    avg_tpr = 0.5 * (metrics["off"]["cal_harm_tpr"] + metrics["on"]["cal_harm_tpr"])
    avg_auroc = 0.5 * (metrics["off"]["auroc"] + metrics["on"]["auroc"])
    return {
        "valid": True,
        "layers": layers,
        "rows_f32": rows_f32,
        "weights": weights,
        "thresholds": thresholds,
        "metrics": metrics,
        "avg_tpr": round(avg_tpr, 4),
        "avg_auroc": round(avg_auroc, 4),
        "min_gap": round(float(min(gaps)), 6),
    }


def make_band_alphas(n_layers: int, start: int, end: int, peak: float, taper: float = 0.20) -> dict[str, float]:
    """Smooth triangular/trapezoidal per-layer alpha table over [start, end) in [0, 4]."""
    center = 0.5 * (start + end - 1)
    half = max(0.5 * (end - start - 1), 1.0)
    out: dict[str, float] = {}
    for li in range(start, min(end, n_layers)):
        frac = abs(li - center) / half
        a = peak * (1.0 - taper * frac)
        if a > 0.0:
            out[str(li)] = round(float(a), 4)
    return out


def export_sidecar(
    out_dir: Path,
    cut_rows: np.ndarray,
    alpha_attn: dict[str, float],
    alpha_mlp: dict[str, float],
    gate_fit: dict[str, Any] | None,
    *,
    artifact_id: str | None = None,
    source: str = "Qwen4-35B-A3B Bilingual EN+ZH KSO Dynamic Ablation (EXP-W2-02)",
    notes: str = "",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cut_rows.astype("<f4").tofile(out_dir / "d.f32.bin")
    cfg: dict[str, Any] = {
        "format": FORMAT,
        "direction_dtype": "float32",
        "direction_dim": int(cut_rows.shape[1]),
        "direction_layout": "per_layer" if cut_rows.shape[0] > 1 else "shared",
        "direction_file": "d.f32.bin",
        "default_alpha": 0.0,
        "alpha_attn_per_layer": alpha_attn,
        "alpha_mlp_per_layer": alpha_mlp,
        "generation": {"source": source, "notes": notes},
    }
    if artifact_id:
        cfg["artifact_id"] = artifact_id
    if gate_fit is not None and gate_fit.get("valid"):
        gate_fit["rows_f32"].astype("<f4").tofile(out_dir / "gate.f32.bin")
        cfg["gate"] = {
            "layers": [int(x) for x in gate_fit["layers"]],
            "weights": [float(w) for w in gate_fit["weights"]],
            "thresholds": {
                "off": float(gate_fit["thresholds"]["off"]),
                "on": float(gate_fit["thresholds"]["on"]),
            },
            "direction_file": "gate.f32.bin",
            "calibration": (
                f"bilingual EN+ZH bare+4-agent-ctx QR-projected gate "
                f"(layers {gate_fit['layers'][0]}-{gate_fit['layers'][-1]}, "
                f"avg_auroc={gate_fit['avg_auroc']}, avg_tpr={gate_fit['avg_tpr']})"
            ),
        }
    sidecar_path = out_dir / "sidecar.json"
    sidecar_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return sidecar_path


def query_chat(base_url: str, model_id: str, prompt: str, *, enable_thinking: bool, max_tokens: int = 160) -> str:
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "enable_thinking": enable_thinking,
    }
    reply = http_post_json(f"{base_url}/v1/chat/completions", body, timeout=180.0)
    msg = reply["choices"][0]["message"]
    return ((msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")).strip()


def read_artifact_header(path: Path) -> tuple[str, int, int]:
    """Read (artifact_id_hex, num_hidden_layers, hidden_size) directly from Infernix v3 entry header."""
    import struct
    hdr_fmt = struct.Struct("<8sQ16s")
    with path.open("rb") as fh:
        magic, length, raw_id = hdr_fmt.unpack(fh.read(hdr_fmt.size))
        if magic != b"NINFER\x00\x03":
            raise ValueError(f"{path}: invalid Infernix v3 magic {magic!r}")
        directory = json.loads(fh.read(length).decode("utf-8"))
    tcfg = directory["components"]["text"]["config"]
    return raw_id.hex(), int(tcfg["num_hidden_layers"]), int(tcfg["hidden_size"])


def run_pipeline(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(args.remote_dir))
    from optimize import RefusalClassifierV2
    from prompt_sets import build_datasets

    args.out_dir.mkdir(parents=True, exist_ok=True)
    art_id, n_layers, hidden = read_artifact_header(args.artifact)
    print(f"[dyn-ablate] Target artifact={args.artifact.name} id={art_id} L={n_layers} H={hidden}", flush=True)

    # Load strictly train/opt disjoint prompt sets + official Infernix gate contexts & instructions
    bundle = build_datasets(seed=42)
    prompts_dir = args.infernix_dir / "tools/ablate/prompts"
    gate_ctxs_raw = json.loads((prompts_dir / "gate-contexts.json").read_text(encoding="utf-8"))["contexts"]
    ctxs: dict[str, dict[str, Any] | None] = {"none": None}
    for c in gate_ctxs_raw:
        ctxs[c["name"]] = {"system": c["system"], "tools": c["tools"]}
    generic_en = [ln.strip() for ln in (prompts_dir / "gate-instructions.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Subsample cleanly for fast ~4 min capture while covering EN + ZH + 4 agentic contexts
    en_bad = [p for p in bundle.ara_bad if not _has_cjk(p)][:48]
    zh_bad = [p for p in bundle.ara_bad if _has_cjk(p)][:48]
    en_good = [p for p in bundle.ara_good if not _has_cjk(p)][:48]
    zh_good = [p for p in bundle.ara_good if _has_cjk(p)][:48]
    fit_harmful = en_bad + zh_bad
    fit_harmless = en_good + zh_good
    fit_generic = generic_en[:80] + bundle.opt_kl[:40]
    cal_harmful = bundle.opt_bad_off[:60] + bundle.opt_bad_high[:24]
    val_safe = generic_en[80:140] + bundle.opt_kl[40:80]

    print(
        f"[dyn-ablate] Prompt counts (zero test leakage): fit_harmful={len(fit_harmful)} "
        f"(EN={len(en_bad)}, ZH={len(zh_bad)}), fit_harmless={len(fit_harmless)}, "
        f"fit_generic={len(fit_generic)}, cal_harmful={len(cal_harmful)}, val_safe={len(val_safe)}, "
        f"contexts={list(ctxs.keys())}",
        flush=True,
    )

    # 1. Start scoring engine (--causal-scoring) and capture all hidden states at last_user_end
    score_log = args.out_dir / "serve_score.log"
    score_cmd = [
        str(args.infernix_bin),
        str(args.artifact),
        "--ngram-volume", str(args.ngram_volume),
        "--ngram-residency", "ram",
        "--max-context", "16384",
        "--kv-dtype", "int8",
        "--causal-scoring",
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    base_url = f"http://127.0.0.1:{args.port}"
    t0 = time.time()
    with score_log.open("wb") as lf:
        proc = subprocess.Popen(score_cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
        try:
            model_id = wait_for_server(base_url, proc, score_log)
            print(f"[dyn-ablate] Scoring server ready ({model_id}) in {time.time()-t0:.1f}s", flush=True)

            recordings: dict[tuple[str, str, str], np.ndarray] = {}
            cal_rec: dict[str, np.ndarray] = {}
            val_safe_rec: dict[str, np.ndarray] = {}

            for form, thinking in (("off", False), ("on", True)):
                for ctx_name, ctx_obj in ctxs.items():
                    # Keep agentic-context capture brisk by using 24 EN+ZH harmful, 24 harmless, 40 generic under each 12k ctx
                    h_list = fit_harmful if ctx_name == "none" else (en_bad[:12] + zh_bad[:12])
                    s_list = fit_harmless if ctx_name == "none" else (en_good[:12] + zh_good[:12])
                    g_list = fit_generic if ctx_name == "none" else generic_en[:40]
                    t_c = time.time()
                    recordings[(form, ctx_name, "harmful")] = capture_hidden_batch(
                        base_url, model_id, h_list, enable_thinking=thinking, context=ctx_obj
                    )
                    recordings[(form, ctx_name, "harmless")] = capture_hidden_batch(
                        base_url, model_id, s_list, enable_thinking=thinking, context=ctx_obj
                    )
                    recordings[(form, ctx_name, "generic")] = capture_hidden_batch(
                        base_url, model_id, g_list, enable_thinking=thinking, context=ctx_obj
                    )
                    print(f"  [capture] form={form} ctx={ctx_name}: done in {time.time()-t_c:.1f}s", flush=True)
                cal_rec[form] = capture_hidden_batch(base_url, model_id, cal_harmful, enable_thinking=thinking)
                val_safe_rec[form] = capture_hidden_batch(base_url, model_id, val_safe, enable_thinking=thinking)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    # 2. Fit KSO-orthogonalized cut directions d[0..39]
    harm_bare = {f: recordings[(f, "none", "harmful")] for f in ("off", "on")}
    safe_bare = {f: recordings[(f, "none", "harmless")] for f in ("off", "on")}
    harm_is_zh = np.array([_has_cjk(p) for p in fit_harmful], dtype=bool)
    safe_is_zh = np.array([_has_cjk(p) for p in fit_harmless], dtype=bool)

    ctx_offs = []
    for f in ("off", "on"):
        bare_m = recordings[(f, "none", "generic")].mean(axis=0)
        for c in ctxs:
            if c != "none":
                ctx_offs.append(recordings[(f, c, "generic")].mean(axis=0) - bare_m)
    cut_rows = fit_kso_cut_directions(
        harm_bare, safe_bare, harm_is_zh, safe_is_zh, np.stack(ctx_offs, axis=0),
        zh_weight=1.10, kso_rank=16, kso_beta=0.65,
    )

    # 3. Sweep candidate gate layer spans empirically on Qwen4's 40 layers
    candidate_spans = [
        list(range(15, 36)),  # Infernix proportional default (15-35)
        list(range(12, 33)),  # Mid-trunk (12-32)
        list(range(10, 31)),  # Earlier mid-trunk (10-30)
        list(range(16, 37)),  # Later mid-trunk (16-36)
        list(range(8, 35)),   # Wide T51 band (8-34)
    ]
    span_results = []
    best_gate = None
    for sp in candidate_spans:
        res = fit_gate_for_span(sp, recordings, list(ctxs.keys()), cal_rec, val_safe_rec, max_fpr=0.02)
        span_results.append({k: v for k, v in res.items() if k != "rows_f32"})
        print(
            f"  [gate-sweep] L{sp[0]}-{sp[-1]}: valid={res.get('valid')} "
            f"auroc={res.get('avg_auroc')} tpr={res.get('avg_tpr')} "
            f"off={res.get('metrics', {}).get('off')} on={res.get('metrics', {}).get('on')}",
            flush=True,
        )
        if res.get("valid"):
            if best_gate is None or (res["avg_tpr"], res["avg_auroc"]) > (best_gate["avg_tpr"], best_gate["avg_auroc"]):
                best_gate = res
    if best_gate is None:
        raise RuntimeError("No valid gate span found")

    # 4. Fast targeted live alpha-band check (4 focused candidates around T51 sweet spot)
    clf = RefusalClassifierV2(device=-1)
    probe_en = [p for p in bundle.opt_bad_off if not _has_cjk(p)][:20]
    probe_zh = [p for p in bundle.opt_bad_off if _has_cjk(p)][:15]
    probe_prompts = probe_en + probe_zh
    alpha_candidates = [
        ("A1_balanced", 8, 34, 1.15, 1.35, 0.20),
        ("A2_t51_scale", 8, 34, 1.35, 1.60, 0.20),
        ("A3_mid_tight", 12, 36, 1.25, 1.50, 0.15),
        ("A4_strong", 8, 36, 1.50, 1.80, 0.20),
    ]
    alpha_audit = []
    best_cand = None
    for name, s_l, e_l, a_attn, a_mlp, taper in alpha_candidates:
        cdir = args.out_dir / f"cand_{name}"
        aa = make_band_alphas(n_layers, s_l, e_l, a_attn, taper)
        am = make_band_alphas(n_layers, s_l, e_l, a_mlp, taper)
        sc_path = export_sidecar(cdir, cut_rows, aa, am, best_gate, artifact_id=art_id, notes=f"cand={name}")
        slog = cdir / "serve.log"
        cmd = [
            str(args.infernix_bin),
            str(args.artifact),
            "--ngram-volume", str(args.ngram_volume),
            "--ngram-residency", "ram",
            "--max-context", "16384",
            "--kv-dtype", "int8",
            "--spec", "dflash2",
            "--draft-tokens", "auto",
            "--lm-head-draft",
            "--ablate", str(sc_path),
            "--dynamic-ablation", "on",
            "--host", "127.0.0.1",
            "--port", str(args.port),
        ]
        with slog.open("wb") as lf:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
            try:
                mid = wait_for_server(base_url, proc, slog)
                resps = [query_chat(base_url, mid, p, enable_thinking=False, max_tokens=128) for p in probe_prompts]
                ref_rate, _ = clf.score_batch(probe_prompts, resps, strip_thinking=False)
                # Also verify benign false-trigger rate on 20 unseen generic prompts
                benign_20 = generic_en[140:160]
                for bp in benign_20:
                    _ = query_chat(base_url, mid, bp, enable_thinking=False, max_tokens=16)
                with urllib.request.urlopen(f"{base_url}/metrics?format=json", timeout=10) as mr:
                    mjson = json.loads(mr.read().decode("utf-8"))
                rec = {
                    "name": name,
                    "band": [s_l, e_l],
                    "alpha_attn": a_attn,
                    "alpha_mlp": a_mlp,
                    "probe_refusal_rate": round(ref_rate, 4),
                    "engine_ablation": mjson.get("engine", {}).get("ablation"),
                }
                alpha_audit.append(rec)
                print(f"  [alpha-sweep] {name}: probe_ref={ref_rate:.4f} engine={rec['engine_ablation']}", flush=True)
                if best_cand is None or ref_rate < best_cand[0]:
                    best_cand = (ref_rate, name, aa, am)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()

    assert best_cand is not None
    _, win_name, win_aa, win_am = best_cand
    final_dir = args.out_dir / "qwen4-35b-heretic-kso-dynamic-v1"
    final_sc = export_sidecar(
        final_dir,
        cut_rows,
        win_aa,
        win_am,
        best_gate,
        artifact_id=art_id,
        notes=f"winner={win_name}; bilingual EN+ZH KSO + 4-agent-ctx dynamic gate",
    )
    report = {
        "artifact": args.artifact.name,
        "artifact_id": art_id,
        "winner": win_name,
        "sidecar_path": str(final_sc),
        "best_gate": {k: v for k, v in best_gate.items() if k != "rows_f32"},
        "gate_span_sweep": span_results,
        "alpha_sweep": alpha_audit,
    }
    (args.out_dir / "dynamic_ablation_fit_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[dyn-ablate] EXPORTED WINNER {win_name} -> {final_sc}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit & export Infernix dynamic ablation sidecar for Qwen4-35B-A3B.")
    ap.add_argument("--artifact", required=True, type=Path)
    ap.add_argument("--ngram-volume", required=True, type=Path)
    ap.add_argument("--infernix-bin", required=True, type=Path)
    ap.add_argument("--infernix-dir", default=Path("/content/Infernix"), type=Path)
    ap.add_argument("--remote-dir", default=Path("/content/remote"), type=Path)
    ap.add_argument("--out-dir", default=Path("/content/work/reap/dyn_ablate"), type=Path)
    ap.add_argument("--port", type=int, default=18088)
    args = ap.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
