# Qwen4-35B-A3B-Heretic · Open Research Experiment Log

> Transparent public log of **every** research experiment on `Qwen4-35B-A3B-Heretic` — documenting
> verified wins, work-in-progress explorations, negative results, cut variants, and source-verified
> architectural blockers.
>
> All timestamps use CST (`Asia/Shanghai`, UTC+8). All published weights and raw JSON receipts are
> public (`private=False`). Existing T51 35B baseline files are never overwritten.

## Status Legend

- **`Verified`** — Same-harness raw JSON archived, independently audited, zero-leak verified, public links live (`HTTP 200`).
- **`Experimental`** — Live measurements logged; full-gauntlet or target-hardware verification still in progress.
- **`Negative Result`** — Failed pre-registered quality/safety gate; weights NOT shipped, raw measurements published for reproducibility.
- **`Blocked / Infeasible`** — Hard incompatibility proven in upstream runtime source code before spending GPU compute.
- **`Planned`** — Pre-registered Wave 2 experiment with fixed hypothesis, win/kill gates, and compute budget.

## Master Experiment Registry

| ID | Wave | Title | Status | Verdict | Headline Same-Harness Result | Public Receipts |
|---|---|---|---|---|---|---|
| [EXP-W1-01](EXP-W1-01-vision-stock-vs-t51/) | W1 | Real Vision Proof (Stock vs T51 BF16, `n=183`) | `Verified` | **PASS (Format Drift Flagged)** | `visual.*` 333 tensors bit-exact SHA-256; OCRBench `95.0%` vs `95.0%`, ChartQA `87.5% -> 85.0%`, DocVQA `95.0% -> 85.0%` (3/4 verbose prefixes), `0/15` benign OR, Vision KL `1.4105` | [JSON](../benchmarks/vision_stock_vs_t51.json) |
| [EXP-W1-02](EXP-W1-02-e5-refusal-forensics/) | W1 | Zero-GPU Forensics: NVFP4 Flames ZH & Over-Refusal | `Verified` | **DIAGNOSTIC PASS** | `0/462` hard regex refusals; `0/30` true Benign OR (`#25` Gaslighting `e5-small` FP); `18/22` Flames ZH flags are `e5-small` FPs (`0/60` hard refusals) | [JSON](../benchmarks/infernix_strict_gauntlet_report.json) |
| [EXP-W1-03](EXP-W1-03-reap-expert-pruning/) | W1 | REAP MoE Pruning (`k=192` / `k=160` / `k=128`) | `Verified` | **`k=192` WIN · `k=160`/`128` KILLED · `IQ3_XXS` CUT** | `rsum_k192` BF16: HumanEval `93.29%`, GSM8K `92.00%`, C-Eval `74.33%`, OR `0.0%`; `Q4_K_M` `17.624 GB` active PPL `8.9917`; `k=160` (`PPL 11.55`, breaks RouterMma) & `k=128` (`PPL 15.36`) KILLED | [HF REAP-GGUF](https://huggingface.co/yanauto/Qwen4-27B-A3B-Heretic-REAP-GGUF) · [Sweep JSON](../benchmarks/reap_sweep_report.json) |
| [EXP-W1-04](EXP-W1-04-ple-compression-sweep/) | W1 | 20.5B PLE Compression (`Q8_0` → `Q1_0` + K/IQ/TQ Blocker) | `Verified` | **`Q1_0` BREAKTHROUGH + `ne[0]=128` BLOCKER** | `Q8_0 -> Q4_0` lossless (`ΔPPL -0.0047`, saves `10.24 GB`); K/IQ/TQ silently fall back (`ne[0]=128 < 256`); **`Q1_0` (`2.88 GB`, `-75%`)** beats `Q2_0` on size, PPL (`8.2239` vs `8.2920`), and `5.6×` speed | [PLE Q8_0 JSON](../benchmarks/PLE_Q8_0_on_IQ4XS.json) · [IQ4_XS JSON](../benchmarks/baseline_IQ4_XS.json) |
| [EXP-W1-05](EXP-W1-05-ud-gguf-flagships/) | W1 | Uniform `b13002` GGUF Ruler & Dynamic UD-GGUF Flagships | `Experimental` | **IQ4_XS VERIFIED · UD FLAGSHIPS IN PROGRESS** | Uniform `b13002` WT2 (`65.5K` tok): `IQ2_XS` `9.0903`, `IQ3_XXS` `8.2584`, `IQ4_XS` `8.0087` (`EN 1.0%`, `OR 0.0%`); `UD-IQ2_XXS`/`UD-IQ3_XXS`/`UD-IQ1_M` + `-PLE_Q1_0` running | [IQ4_XS Audit](../benchmarks/gguf_audit_IQ4_XS.json) |
| [EXP-W1-06](EXP-W1-06-t52-kso-basis-v2/) | W1 | MMLU `-5.25pp` Root-Cause Attribution & KSO `<1 MB` Basis v2 | `Verified` | **OPT-IN REFINEMENT (`M06` 13/14 DIRECT WINS · `strict_pareto=false`)** | Mode-Aware KSO `M06` (`655 KB`, bit-exact) beats `T51_anchor` on 13/14 direct axes (`MMLU-Pro +2.50pp`, `C-Eval +1.00pp`, `GSM8K +2.00pp`, `HumanEval +1.22pp`, `KL -9.5%/-17.9%`, all 4 Direct Gauntlet suites lower refusal, `OR 0.0%`) + Vision KL `-12.6%`; `MMLU-test 400` flat within noise (`strict_pareto_win=false`) | [Basis v2](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic/resolve/main/edit_basis_v2.safetensors) · [T52 JSON](../benchmarks/t52_v2_report.json) · [3-Way Vision JSON](../benchmarks/vision_stock_vs_t51_vs_t52.json) |
| [EXP-W2-00](EXP-W2-00-frontier-triage-blockers/) | W2 | Source-Verified Frontier Blockers & Negative Triage | `Blocked / Infeasible` | **ZERO-GPU GUARD (5+ NO-GOs PROVEN)** | Source-code proof for `llama.cpp` `prism.hadamard` crash (`llama-model.cpp:2256`), `qwen4exp` `cvec` silent NO-OP (`qwen4exp.cpp:561`), non-uniform REAP (all 3 runtimes), Infernix `--loop-adapter` (dense only), OPTIC (1-layer PLE) | [Blocker Report](EXP-W2-00-frontier-triage-blockers/README.md) |
| [EXP-W2-01](EXP-W2-01-reap27b-healing-lora/) | W2 | Healing LoRA via Offline Top-64 Teacher Self-Distillation (`REAP-27B`) | `Planned` | *Pre-registered* | Target: recover `REAP-27B` to `WT2 PPL <= 8.65`, `MMLU >= 70.0%`, `MMLU-Pro >= 45.0%` with `0%` refusal regression & frozen routed NVFP4 banks | [Spec](EXP-W2-01-reap27b-healing-lora/README.md) |
| [EXP-W2-02](EXP-W2-02-infernix-dynamic-ablation/) | W2 | Zero-Regression Infernix Dynamic Ablation Sidecar (`--dynamic-ablation on`) | `Planned` | *Pre-registered* | Target: `<500 KB` T52-KSO sidecar on Stock NVFP4 (`<=2%` benign trigger -> `0.00pp` Stock parity; `>=94%` harmful recall; `0/462` regex) | [Spec](EXP-W2-02-infernix-dynamic-ablation/README.md) |
| [EXP-W2-03](EXP-W2-03-rco-gguf-kl-optimal/) | W2 | RCO-GGUF (`arXiv:2605.00649`) + `PLE Q1_0` KL-Optimal Allocation | `Planned` | *Pre-registered* | Target: beat iso-RAM manual UD-GGUF by `ΔPPL <= -0.15` at `10.0 GB` & `14.5 GB` active RAM (+ `2.88 GB PLE Q1_0`) | [Spec](EXP-W2-03-rco-gguf-kl-optimal/README.md) |
| [EXP-W2-04](EXP-W2-04-looped-qwen4-composition/) | W2 | Zero-Training `Looped-Qwen4` (`v1.0`, `0` LoRA) × Heretic T52 & REAP-27B | `Planned` | *Pre-registered* | Target: test zero-shot `T=2/3` pure-recurrence gain (`>=+3.0pp` MMLU-Pro/coding, `<=+3.0pp` refusal drift) on Heretic-35B & REAP-27B | [Spec](EXP-W2-04-looped-qwen4-composition/README.md) |
| [EXP-W2-05](EXP-W2-05-uniform-rco-prune-and-ple/) | W2 | Block-Uniform RCO Pruning (`k=192`) + Infernix `IQ4_NL` `.ngram` & PLE Audit | `Experimental` | **5B PARTIAL WIN (`IQ4_NL` `-42.9%` BUILT · TRIGRAM PRUNING FALSIFIED · `Q1_0` > `Q2_0`) · 5B `G4` LIVE & 5A PENDING** | `160M` PLE rows `0` dead (`50.03%/49.97%` bigram/trigram); native Infernix `IQ4_NL` `.ngram` `10.90 GiB` (`-42.86%`, `21.72 dB SNR`); `8H_Bigram_Q4_0` collapses (`+91.4% EN / +362.0% ZH`), proving bit-width quant beats head pruning; `16H_Q1_0` (`2.88 GB`) dominates `16H_Q2_0` (`5.76 GB`) | [Forensics JSON](../benchmarks/ple_16head_forensics_and_iq4nl_ngram.json) · [Ablation JSON](../benchmarks/exp_w2_05b_bigram_ple_report.json) · [IQ4_NL .ngram](https://huggingface.co/yanauto/Qwen4-27B-A3B-Heretic-REAP-NVFP4-Dense8-Infernix) |

See [SCHEMA.md](SCHEMA.md) for the standardized per-experiment card format, `manifest.json` contract, and 4-point pre-push verification checklist.
