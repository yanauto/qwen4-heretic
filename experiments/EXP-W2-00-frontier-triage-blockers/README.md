# EXP-W2-00: Source-Verified Frontier Architecture Blockers & Zero-GPU Triage

- **Status**: `Blocked / Infeasible` *(Zero-GPU Static Code & Literature Audit)*
- **Date (CST)**: `2026-12-06 01:55 CST`
- **Track / Wave**: Wave 2 (Frontier Reconnaissance)
- **Audited Codebases**: `transformers 5.27.0.dev0` (`qwen4_moe`), `ggml-org/llama.cpp b13002` (`qwen4exp`), `Wallawalla47/Infernix` (`9c3ac59`), `IST-DASLab/GSQ`, `IST-DASLab/RCO`, `ml-explore/mlx-lm`, `Blaizzy/mlx-vlm`
- **Hardware & Compute**: `0` GPU hours (`0.0 CU` spent)
- **Verdict**: **5+ HARD NO-GOs PROVEN BEFORE BURNING GPU COMPUTE**

## 1. Purpose
Before launching Wave 2 GPU runs, every prominent 2025–2026 quantization, MoE-compression, PLE-compression, and uncensoring technique was audited directly against upstream runtime source code and live arXiv/HF/GitHub repositories. Publishing these verified negative triage findings prevents redundant wasted GPU compute across the community.

## 2. Source-Verified Blockers & Rejected Directions

| Technique / Paper | Verdict | Exact Source / Literature Proof | Adopted Alternative |
|---|---|---|---|
| **QuaRot / SpinQuant / `prism.hadamard` Weight Rotation** | **BLOCKED** | `llama.cpp/src/llama-model.cpp:2256-2269`: `load_hparams_hadamard()` whitelists only `{LFM3, LLAMA, QWEN3, QWEN3MOE, QWEN35, QWEN35MOE, QWEN3NEXT}` and **throws `std::runtime_error`** on `LLM_ARCH_QWEN4EXP`. Note: `qwen4exp.cpp:974-1017` Hadamard ops are **KV-cache rotation only**, not weight rotation. `Infernix` likewise has zero RHT/FastQ weight ops. | [EXP-W2-03](../EXP-W2-03-rco-gguf-kl-optimal/) (Stock-compatible RCO-GGUF) |
| **OSFP4 (`arXiv:2610.08231`) & DualQuant (`arXiv:2610.13767`) NVFP4** | **REJECTED** | `Infernix/docs/maintainer/nvfp4-quantization-methods.md` already ran a pre-registered 25-matrix audit on Qwen4-family NVFP4 against `nvfp4_mse`: OSFP4 improved median Frobenius error by only `2.57%–3.94%` (below the `>=10%` adoption bar), and DualQuant regressed `-3.75%`. | Keep `nvfp4_mse` / ModelOpt NVFP4 |
| **1.58-bit / Ternary (`TQ1_0` / `TQ2_0`)** | **REJECTED** | Post-training ternary on BF16 Qwen4 collapses PPL vs `IQ1_M`/`IQ2_XXS`; silently falls back to `Q4_0` on PLE (`ne[0]=128 < QK_K=256`, `llama-quant.cpp:475,759`). | `IQ1_M`/`IQ2_XXS` + `PLE Q1_0` |
| **Non-Uniform Per-Layer REAP (`num_experts` list)** | **BLOCKED** | Hard-blocked by ALL 3 stock runtimes: `transformers` (`configuration_qwen4_moe.py:132,215` `@strict` scalar `int`), `llama.cpp` (`qwen4exp.cpp:308-310` single global `n_expert`), `Infernix` (`config.cpp:223` single `moe.experts` + `RouterMma` `% 64`). Confirmed by `IST-DASLab/RCO` requiring custom `loaders/vllm_pruned_patch.py`. | [EXP-W2-05](../EXP-W2-05-uniform-rco-prune-and-ple/) (Block-Uniform RCO `k=192`) |
| **Expert Merging (`HC-SMoE` `2410.08589`, `M-SMoE` `2310.01334`, `DEK` `2407.09590`)** | **REJECTED** | REAP (ICLR 2026, `arXiv:2510.13999`) proved merging causes irreducible "functional subspace collapse" on generative coding/math tasks and prevents direct NVFP4 bank slicing. | [EXP-W2-01](../EXP-W2-01-reap27b-healing-lora/) (REAP + Healing LoRA) |
| **`llama.cpp` `--control-vector` (`cvec`) on `qwen4exp`** | **BLOCKED (NO-OP)** | `llama.cpp/src/models/qwen4exp.cpp:561-562` contains only a comment mentioning `build_cvec` and **`0` calls to `build_cvec()`** — silent NO-OP at runtime. Mainline `llama.cpp` is also additive-only (`h+v`) rather than projection on 4-stream HC tensors. | [EXP-W2-02](../EXP-W2-02-infernix-dynamic-ablation/) (Infernix native `--dynamic-ablation on`) |
| **Infernix `--loop-adapter` on `Qwen4-35B-A3B`** | **BLOCKED** | `Infernix/src/models/load_options.h:55`, `src/models/qwen3_5/load.cpp:50`, `docs/looped-qwen.md:1`: wired ONLY for Qwen3.5/3.8 dense (`qwen3_5`), NOT `qwen4_exp`. | [EXP-W2-04](../EXP-W2-04-looped-qwen4-composition/) (via `jasontitus/loopedqwen-next` & `beamivalice/sushi`) |
| **OPTIC Cross-Layer PLE (`arXiv:2610.31309`)** | **INAPPLICABLE** | OPTIC shares token codes across 30+ Gemma-4 token-PLE layers. Qwen4 has only **1 PLE layer** (`ple_layer_ids=[2]`) storing hashed 2/3-grams (`160M` rows) — no cross-layer token vectors exist to share. | `PLE Q1_0` (`2.88 GB`) + [EXP-W2-05](../EXP-W2-05-uniform-rco-prune-and-ple/) (`IQ4_NL` `.ngram`) |
| **Training Qwen4 SAEs From Scratch** | **REJECTED (ROI)** | No pretrained Qwen4-35B-A3B SAEs exist; training 40-layer SAEs on 4-stream HC activations requires `100–300 H100-hr`, far exceeding ROI vs KSO + Dynamic Ablation. | KSO (`EXP-W1-06`) + Dynamic Ablation (`EXP-W2-02`) |
| **Cloud Linux `oQ4e-mtp` / MLX 4-bit** | **DEFERRED (#6 Backlog)** | PyPI `mlx==0.32.5` DOES ship Linux `mlx[cuda12]`/`mlx[cpu]`, so CUDA-verified plain 4-bit MLX is feasible once `mlx-lm` PR #2410/#2411 lands in `main` (Unsloth's `mlx_qwen4_moe.py` is AGPL-3.0). However, viral `oQ4e-mtp` requires macOS Metal (`jundot/omlx`), and Metal SSD-ngram offload cannot be verified on Linux CUDA. | Conditional backlog post-Wave 2 |

## 3. Re-Entry Conditions
Every blocked entry above specifies an objective upstream trigger (e.g., `ggml-org/llama.cpp` whitelisting `LLM_ARCH_QWEN4EXP` in `load_hparams_hadamard` or wiring `build_cvec`, or `mlx-lm` merging `qwen4_moe.py` under MIT) under which it can be cleanly reopened.
