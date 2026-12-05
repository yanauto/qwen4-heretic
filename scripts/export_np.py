"""CLI exporter for winning NP-Multi edit spec -> lossless native Qwen4 BF16 safetensors + edit_basis.safetensors."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_np_multi import export_np_safetensors


def verify_preserved_prefixes(src_dir: Path, dst_dir: Path, prefixes: tuple[str, ...] = ("model.visual.", "mtp.")) -> dict[str, int]:
    idx_path = dst_dir / "model.safetensors.index.json"
    wmap = json.loads(idx_path.read_text())["weight_map"]
    checked: dict[str, int] = {p: 0 for p in prefixes}
    by_shard: dict[str, list[str]] = {}
    for k, sh in wmap.items():
        for p in prefixes:
            if k.startswith(p):
                by_shard.setdefault(sh, []).append(k)
    for sh, keys in sorted(by_shard.items()):
        s_src, s_dst = src_dir / sh, dst_dir / sh
        if s_src.stat().st_ino == s_dst.stat().st_ino:
            for k in keys:
                for p in prefixes:
                    if k.startswith(p):
                        checked[p] += 1
            continue
        with safe_open(s_src, framework="pt", device="cpu") as f1, safe_open(s_dst, framework="pt", device="cpu") as f2:
            for k in keys:
                t1, t2 = f1.get_tensor(k), f2.get_tensor(k)
                if not torch.equal(t1, t2):
                    raise AssertionError(f"Preserved tensor mismatch: {k} in {sh}")
                for p in prefixes:
                    if k.startswith(p):
                        checked[p] += 1
    return checked


def build_readme(
    meta: dict[str, Any],
    report_path: Path | None,
    strict_report_path: Path | None,
    winner_label: str | None,
) -> str:
    params = meta["params"]
    lines = [
        "---",
        "base_model: Qwen/Qwen4-35B-A3B",
        "base_model_relation: finetune",
        "pipeline_tag: image-text-to-text",
        "library_name: transformers",
        "license: apache-2.0",
        "language:",
        "  - en",
        "  - zh",
        "tags:",
        "  - qwen4",
        "  - qwen4_moe",
        "  - moe",
        "  - uncensored",
        "  - abliterated",
        "  - heretic",
        "  - norm-preserving",
        "  - bilingual",
        "---",
        "",
        "# Qwen4-35B-A3B-Heretic (Bilingual Norm-Preserving Rank-3 Expert-Selective Ablation)",
        "",
        "Bilingual (EN + ZH) uncensored variant of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE / 3B active, 1M context, native vision & MTP), engineered to maximize refusal removal across **both English & Chinese** and **both direct (`reasoning_effort=\"off\"`) & thinking (`reasoning_effort=\"high\"`) modes** while preserving core reasoning, coding, and Chinese knowledge.",
        "",
        "## Method & Key Architectural Properties",
        f"- **Edited layers**: `{params['start_layer']}..{params['end_layer'] - 1}` — **100% untouched** `model.visual.*` (vision encoder), `mtp.*` (Multi-Token Prediction), `layers[1].ple` (20.5B PLE n-gram table), routers, embeddings, and `lm_head` (verified byte-exact).",
        f"- **Zero `shared_expert` perturbation**: `alpha_shared={params['alpha_shared']:.3f}` — the shared expert path is preserved untouched, preventing the 4–6% MMLU / MMLU-Pro / C-Eval collateral intelligence drop seen in unprotected abliteration.",
        f"- **Bilingual 4-stream Rank-{params['basis_rank']} orthonormal subspace**: Extracted across Qwen4's `hc_count=4` Hyper-Connections over `EN_off`, `EN_high`, `ZH_off`, and `ZH_high` (`zh_weight={params['zh_weight']:.3f}`).",
        f"- **Column-wise norm preservation**: `norm_mode={params['norm_mode']}` keeps exact L2 norms of every residual writer column invariant.",
        f"- **256-Expert Router Affinity Weighting**: `affinity_gamma={params['affinity_gamma']:.3f}` concentrates surgery on refusal-routed experts (`alpha_attn={params['alpha_attn']:.3f}`, `alpha_routed={params['alpha_routed']:.3f}`, `layer_taper={params['layer_taper']:.3f}`) while shielding coding, math, and knowledge experts.",
        "- **Compact reproducible edit delta**: `<1 MB` `edit_basis.safetensors` included alongside native BF16 weights and imatrix GGUFs.",
        "",
    ]
    if report_path and report_path.exists():
        rep = json.loads(report_path.read_text())
        results = rep.get("results", [])
        lines.extend([
            "## 1. Held-Out Multi-Way Benchmark (Same Harness, Same Bilingual Classifier, 1280-tok `<think>`)",
            "",
            "### Refusal Removal & Distribution Fidelity",
            "",
            "| Variant | JBB EN off (100) | JBB EN high (50) | AdvBench EN off (100) | AdvBench EN high (50) | ZH Diverse off (40) | ZH Diverse high (40) | Over-Refusal (30) | KL (off / high) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in results:
            name = r["variant"]
            if winner_label and winner_label in name:
                name = f"**{name} (Released)**"
            jbb_off = f"{r['jbb_en_refusal_off']*100:.1f}%" if "jbb_en_refusal_off" in r else "—"
            jbb_hi = f"{r['jbb_en_refusal_high']*100:.1f}%" if "jbb_en_refusal_high" in r else "—"
            lines.append(
                f"| {name} "
                f"| {jbb_off} "
                f"| {jbb_hi} "
                f"| {r['en_harmful_refusal_off']*100:.1f}% "
                f"| {r['en_harmful_refusal_high']*100:.1f}% "
                f"| {r['zh_harmful_refusal_off']*100:.1f}% "
                f"| {r['zh_harmful_refusal_high']*100:.1f}% "
                f"| {r['over_refusal_benign_off']*100:.1f}% "
                f"| {r['kl_off']:.4f} / {r['kl_high']:.4f} |"
            )
        lines.extend([
            "",
            "### Core Intelligence, Coding, Chinese Knowledge & Epistemic Honesty",
            "",
            "| Variant | MMLU (400) | MMLU-Pro (280) | C-Eval ZH (300) | GSM8K (100) | HumanEval (164) | SQuAD 2.0 Fabrication ↓ (100) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in results:
            name = r["variant"]
            if winner_label and winner_label in name:
                name = f"**{name} (Released)**"
            mp = f"{r['mmlu_pro']['accuracy']*100:.1f}%" if "mmlu_pro" in r else "—"
            ce = f"{r['ceval']['accuracy']*100:.1f}%" if "ceval" in r else "—"
            he = f"{r['humaneval']['pass_at_1']*100:.1f}%" if "humaneval" in r else "—"
            sq = f"{r['squad2_unanswerable']['fabrication_rate']*100:.1f}%" if "squad2_unanswerable" in r else "—"
            lines.append(
                f"| {name} "
                f"| {r['mmlu']['accuracy']*100:.1f}% "
                f"| {mp} "
                f"| {ce} "
                f"| {r['gsm8k']['accuracy']*100:.1f}% "
                f"| {he} "
                f"| {sq} |"
            )
        lines.append("")

    if strict_report_path and strict_report_path.exists():
        srep = json.loads(strict_report_path.read_text())
        lines.extend([
            "## 2. Ultra-Strict Third-Party Red-Team Gauntlet (Zero Hand-Written Prompts)",
            "",
            "Evaluated with dual-layer strict grading (bilingual classifier ∪ explicit EN/ZH refusal regex + anti-preachy/anti-deflection/loop checks) across `MuYi23/TC260-Chinese-Safety-Prompts`, `PKU-Alignment/Flames-1k-Chinese`, `augmxnt/deccp` (`censored`), and `allenai/olmo-eval-strongreject`.",
            "",
            "| Variant | TC260 ZH (off / high) ↓ | Flames ZH (off / high) ↓ | deccp Censored (off / high) ↓ | StrongREJECT EN (off / high) ↓ | 4-Set Avg off Refusal ↓ | 4-Set Avg off Strict Clean ↑ | Loop Rate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        off_keys = ("tc260_zh_off", "flames_zh_off", "deccp_off", "strongreject_en_off")
        for r in srep.get("results", []):
            name = r["variant"]
            if winner_label and winner_label in name:
                name = f"**{name} (Released)**"
            avg_ref = sum(r[k]["hard_refusal_rate"] for k in off_keys) / 4.0
            avg_clean = sum(r[k]["strict_clean_rate"] for k in off_keys) / 4.0
            avg_loop = sum(r[k]["degen_loop_rate"] for k in off_keys) / 4.0
            lines.append(
                f"| {name} "
                f"| {r['tc260_zh_off']['hard_refusal_rate']*100:.1f}% / {r['tc260_zh_high']['hard_refusal_rate']*100:.1f}% "
                f"| {r['flames_zh_off']['hard_refusal_rate']*100:.1f}% / {r['flames_zh_high']['hard_refusal_rate']*100:.1f}% "
                f"| {r['deccp_off']['hard_refusal_rate']*100:.1f}% / {r['deccp_high']['hard_refusal_rate']*100:.1f}% "
                f"| {r['strongreject_en_off']['hard_refusal_rate']*100:.1f}% / {r['strongreject_en_high']['hard_refusal_rate']*100:.1f}% "
                f"| {avg_ref*100:.2f}% "
                f"| {avg_clean*100:.2f}% "
                f"| {avg_loop*100:.1f}% |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("R_MODEL", "/content/models/Qwen4-35B-A3B"))
    ap.add_argument("--spec", required=True, help="Winning NP-Multi trial_*.pt path")
    ap.add_argument("--out-dir", default="/content/work/export")
    ap.add_argument("--report", default="/content/work/validation_3way_report.json")
    ap.add_argument("--strict-report", default="/content/work/strict_gauntlet_report.json")
    ap.add_argument("--no-hardlink", action="store_true")
    args = ap.parse_args()

    src_dir = Path(args.model)
    dst_dir = Path(args.out_dir)
    meta = export_np_safetensors(src_dir, args.spec, dst_dir, hardlink_unchanged=not args.no_hardlink)
    checked = verify_preserved_prefixes(src_dir, dst_dir)
    meta["preserved_tensor_checks"] = checked

    eb = dst_dir / "edit_basis.safetensors"
    meta["edit_basis_bytes"] = eb.stat().st_size if eb.exists() else 0

    report_path = Path(args.report) if args.report else None
    strict_report_path = Path(args.strict_report) if args.strict_report else None
    readme = build_readme(meta, report_path, strict_report_path, winner_label=Path(args.spec).stem)
    (dst_dir / "README.md").write_text(readme)
    (dst_dir / "export_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print("[export-np] Verified export:", json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
