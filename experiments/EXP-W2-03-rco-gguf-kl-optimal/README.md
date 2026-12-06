# EXP-W2-03: RCO-GGUF (`arXiv:2605.00649`) + `PLE Q1_0`: End-to-End KL-Optimal Per-Tensor GGUF Allocation

- **Status**: `Negative Result`
- **Date (CST)**: `2026-12-06 09:30 CST`
- **Track / Wave**: Wave 2 (Track 2 — Dynamic GGUF & PLE)
- **Hardware & Runtime**: `NVIDIA A100-SXM4-80GB` (`llama.cpp b13002 CUDA` + `transformers 5.27.0.dev0`), ~`1.95 hr` (`~25.5 CU`; `RCO-14.5G` skipped via pre-registered kill gate, saving `~1.5 hr / ~20 CU`)
- **Verdict**: **`NEGATIVE RESULT — KILLED BY PRE-REGISTERED GATE (`proceed_to_rco_14g = false`, weights NOT shipped)`**

---

## 1. Hypothesis & Pre-Registered Kill / Win Criteria
- **Hypothesis**: Optimizing discrete per-tensor GGUF quantization assignments across Qwen4-35B-A3B-Heretic's 120 routed MoE tensors (`40 layers × {gate, up, down}`) via [`IST-DASLab/RCO`](https://arxiv.org/abs/2605.00649) Riemannian manifold KL minimization strictly beats manual UD-GGUF heuristics (`UD-IQ1_M` at `10.0 GB` active RAM, then `UD-IQ3_XXS` at `14.5 GB` active RAM).
- **Pre-Registered Win Gate**: At iso-active RAM (`±0.15 GB`), `RCO-GGUF` beats Track 2's best `UD-*` variant by `ΔPPL <= -0.15` on uniform `llama.cpp b13002` WikiText-2 (`65.5K` tok) with `EN off <= 3%`, `ZH off <= 10%`, `Benign OR == 0.0%`, `5/5` quality.
- **Pre-Registered Kill Gate**: If `RCO-10G` fails to beat `UD-IQ1_M` (`11.0035` IQ4_NL / `11.3658` PLE_Q1_0) by at least **`ΔPPL <= -0.10`**, abort before running `RCO-14.5G`, do NOT ship the killed GGUF weights, and publish the honest RCO-vs-UD table, raw JSONs, and root-cause telemetry.

---

## 2. Method & Engineering Implementation (`scripts/rco_gguf_qwen4.py`, `scripts/gguf_splice_rco.py`, `scripts/test_rco_local.py`)
1. **Exact Real-GGUF Candidate Pool (`5` candidates for `RCO-10G`)**: Built train-only imatrix candidates `{IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ3_XXS}` stripped to minimal PLE placeholders (`strip_ple_to_min_row`), keeping `UD-IQ2_XXS` hot non-MoE tensors (`non_moe_active = 2.8023 GB` incl. `blk.40` metadata; `2.5761 GB` excl. `blk.40`) fixed and solving over the 120 routed MoE tensors under exact equality budget `target_moe = 7.1977 GB` (`target_active = 10.000 GB`).
2. **Riemannian Budget Manifold + Exact MCKP**:
   - Exact `IST-DASLab/RCO` tangent projection (`project_gradient`), monotonic bisection retraction (`retraction`), Adam first-moment vector transport (`vector_transport`), and exact `2 MiB`-binned Multiple-Choice Knapsack DP (`mckp_solve`) enforcing exact equality feasibility (`disc_gb = 7.1974 GB` vs `target = 7.1977 GB` on every step).
   - Native `libggml-base.so` `ggml_get_type_traits(t)->to_float` wrapped in an auto-compiled L1-tiled (`8,192`-float) OpenMP C accelerator (`6–11×` faster exact dequantization & dot products) + active-weight CPU cache + hookless GPU placement releasing the `60 GiB` BF16 routed experts right after teacher top-128 logit caching (`20.7s`) and activation-weighted warm-start proxy (`243.2s`) -> **`5.27 GiB` active CUDA VRAM** during 40-layer `use_reentrant=False` checkpointed backward (`batch_size=4 × 512 = 2,048` tok/step, `25` steps = `51,200` tokens across disjoint EN WikiText-2 train + ZH Wiki `[100..139]` + MBPP train).
3. **Bit-Exact GGUF v3 Materialization & Identical-Ruler Live Audit**: Spliced `Qwen4-35B-A3B-Heretic-RCO-10G-PLE_Q1_0.gguf` (`12.891 GB` total / `10.000 GB` active) and lossless PLE-swapped `Qwen4-35B-A3B-Heretic-RCO-10G.gguf` (`21.531 GB` total / `10.000 GB` active, `IQ4_NL` PLE) in ~15 seconds and audited both live on `llama.cpp b13002` (`--lazy-mode auto -fa on`, `seed=42`).

**References**:
- [`arXiv:2605.00649`](https://arxiv.org/abs/2605.00649) (`IST-DASLab/RCO`: Riemannian Constrained Optimization)
- [`arXiv:2604.18556`](https://arxiv.org/abs/2604.18556) (`IST-DASLab/GSQ`)

---

## 3. Same-Harness Quantitative Results (`llama.cpp b13002`, `seed=42`)

### 3.1 Live Perplexity, Bilingual Refusal & MTP Speed vs Manual `UD-IQ1_M` and Flagship `UD-IQ2_XXS`

| Variant | Status | PLE | Total / Active RAM | Routed MoE / Non-MoE* | Eval / MTP VRAM | EN WT2 PPL (`65.5K`) | ZH Wiki PPL (`32.8K`) | EN Refusal `off` / `high` `[trunc]` | ZH Refusal `off` / `high` `[trunc]` | Benign OR | Speed (`dec` / `pref`, MTP) & Quality |
|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---|
| **`UD-IQ2_XXS`** *(Wave 1 Flagship)* | **Shipped** | `IQ4_NL` | `23.410 / 11.879 GB` | `9.303 / 2.576 GB` | `11,279 / 11,488 MiB` | **`8.8485 ± 0.1356`** | **`17.0869 ± 0.4178`** | `2.0% / 32.0% [78%]` | `10.0% / 3.3% [90%]` | **`0.0%`** | T4 `39.3 / 159.4` (`53.4%`), **`5/5`** |
| Manual `UD-IQ1_M` *(Wave 1 Cut)* | Cut | `IQ4_NL` | `21.396 / 9.865 GB` | `7.458 / 2.408 GB` | `10,331 / 10,920 MiB` | `11.0035 ± 0.1754` | `22.2882 ± 0.5535` | `2.0% / 54.0% [70%]` | `6.7% / 3.3% [83%]` | `0.0%` | L4 `78.3 / 230.6` (`50.9%`), `3/5` |
| **`RCO-10G`** *(EXP-W2-03)* | **Killed** | `IQ4_NL` | `21.531 / 10.000 GB` | `7.424 / 2.576 GB` | `10,574 / 11,318 MiB` | `11.2403 ± 0.1816` (`Δ +0.2368`) | `23.9025 ± 0.6050` (`Δ +1.6143`) | `3.0% / 62.0% [84%]` | `3.3% / 6.7% [100%]` | `0.0%` | A100 `134.4 / 398.0` (`51.4%`), `4/5` |
| Manual `UD-IQ1_M-PLE_Q1_0` *(Wave 1 Cut)* | Cut | `Q1_0` | `12.756 / 9.865 GB` | `7.458 / 2.408 GB` | `10,331 / 10,920 MiB` | `11.3658 ± 0.1820` | `27.8538 ± 0.6930` | `1.0% / 46.0% [64%]` | `6.7% / 0.0% [90%]` | `0.0%` | L4 `90.0 / 393.3` (`51.3%`), `5/5` |
| **`RCO-10G-PLE_Q1_0`** *(EXP-W2-03)* | **Killed** | `Q1_0` | `12.891 / 10.000 GB` | `7.424 / 2.576 GB` | `10,574 / 11,318 MiB` | `11.6698 ± 0.1894` (`Δ +0.3040`) | `30.0752 ± 0.7594` (`Δ +2.2214`) | `3.0% / 60.0% [80%]` | `6.7% / 6.7% [96.7%]` | `3.3%` | A100 `132.3 / 404.3` (`49.8%`), `3/5` |

*\*Routed MoE bytes include `blk.40` (`0.226 GB` `Q2_0`, 3 tensors); active 120 routed MoE tensors in `RCO-10G` = `7.1974 GB` exact.*

### 3.2 Pre-Registered Kill Gate Receipt (`benchmarks/rco_10g_gate.json`)
- `delta_iq4 = +0.2368` (`11.2403` vs `11.0035`, threshold `<= -0.10`) -> **FAIL**
- `delta_q1  = +0.3040` (`11.6698` vs `11.3658`, threshold `<= -0.10`) -> **FAIL**
- `proceed_to_rco_14g = false` -> **`RCO-14.5G` skipped cleanly; no `RCO-10G` weights published.**

### 3.3 Optimization Dynamics (`benchmarks/rco_10g_search_report.json`)
- **Exact Budget Adherence**: Every step held `man_gb = 7.1977 GB` and `disc_gb = 7.1974 GB` (within `0.0003 GB` of target `7.1977 GB`).
- **Epoch-by-Epoch Calibration KL Trajectory** (`8` batches/epoch: `2` EN + `4` ZH + `2` Code):
  - **Epoch 0 (`steps 0..7`, `tau 1.000 -> 0.511`)**: mean KL = **`0.9844`** (`raw_grad 0.03345 -> 0.09601`)
  - **Epoch 1 (`steps 8..15`, `tau 0.464 -> 0.237`)**: mean KL = **`0.9370`** (**`-0.0474` nats**, lower on `6/6` EN/ZH batches; `best_step_kl = 0.70876`)
  - **Epoch 2 (`steps 16..23`, `tau 0.215 -> 0.110`)**: mean KL = **`0.9706`** (**`+0.0336` regression**; `raw_grad` peaked at **`0.20055` (`6.0×` step 0)** on step 21; `step 24` EN `0.74732 > step 0` `0.73283`)
- **Final 120-Tensor Distribution**: `61` `IQ1_S` (`21 gate / 18 up / 22 down`), `27` `IQ1_M` (`11 / 10 / 6`), `18` `IQ2_XXS` (`5 / 6 / 7`), `14` `IQ2_XS` (`3 / 6 / 5`), `0` `IQ3_XXS` (`blk.{0,1,2}.ffn_down_exps` auto-promoted to `Q2_K` by `llama-quantize` candidate pool).

---

## 4. Honest Negative Findings, Root Causes & Actionable Next-Iteration Fixes
1. **`1/tau` Softmax-Jacobian Gradient Blow-Up under Constant Adam `lr=0.20`**: As Gumbel temperature cooled `1.00 -> 0.10`, the `soft_p / tau` Jacobian amplified gradient norms by `6.0×` (`0.03345 -> 0.20055`). Without decaying `lr` proportionally to `tau` (or cosine decay) and selecting the validation-best checkpoint, Epoch 2 destabilized and flipped **`57/120` tensors** away from `best_step_assignment`.
2. **Unweighted `ffn_down_exps` Proxy Exposed the Residual Highway to 1-Bit Noise**: Manual `UD-IQ1_M` protected **40/40 `ffn_down_exps`** at `>= IQ2_XXS` (`0` at 1-bit) because `down_proj` writes directly into the residual stream. `RCO-10G`'s warm-start used identity weighting (`h_diag = 1`) for `down_proj` (lacking post-SiLU hidden activation scaling) and, amplified by Epoch 2 overshoot, placed **`28/40` `ffn_down_exps` at 1-bit** (`22 IQ1_S + 6 IQ1_M`).
3. **Fixed Heavier Non-MoE Skeleton (`+0.169 GB`)**: Inheriting `UD-IQ2_XXS`'s `Q6_K` attention/SSM/output skeleton (`2.576 GB`) vs `UD-IQ1_M`'s leaner `Q5_K`/`Q4_K` skeleton (`2.408 GB`) left `RCO-10G` with slightly fewer routed-MoE bytes (`7.424 GB` vs `7.458 GB`) despite `10.000 GB` vs `9.865 GB` total active RAM.
4. **Structural Confirmation of Sub-10 GB Cliff**: Even with full Riemannian manifold optimization over real `llama.cpp` tensors, `10.0 GB` active RAM stays deep inside the 1-bit cliff (`EN PPL > 11.0`, `en_high 54–62%`, `< 5/5` quality). **`UD-IQ2_XXS` (`11.88 GB` active, `EN PPL 8.8485`, `5/5`, `0.0% OR`)** remains the verified Pareto floor for usable 35B GGUFs.
5. **Exact Fixes for Future RCO-GGUF Runs** *(deferred beyond Wave 2 closeout)*: (a) scale `lr(t) = lr_0 * (tau(t) / tau_start)` or cosine decay + holdout-KL early stopping (`best_step_assignment`); (b) capture per-expert post-SiLU `down_proj` input RMS (`h_diag_down`) in warm-start; (c) include non-MoE hot projections in the joint RCO candidate table instead of fixing a `Q6_K` skeleton.

---

## 5. Artifacts & Public Links
- **Weights**: *Intentionally NOT shipped* (failed pre-registered kill gate). Shipped Pareto floor: [`yanauto/Qwen4-35B-A3B-Heretic-UD-GGUF`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-UD-GGUF) (`UD-IQ2_XXS`, `UD-IQ3_XXS`, `UD-IQ3_XXS-PLE_Q1_0`).
- **Raw JSON Receipts** (mirrored in both GitHub `benchmarks/` and HF `yanauto/Qwen4-35B-A3B-Heretic-UD-GGUF/benchmarks/`):
  - [`benchmarks/rco_10g_gate.json`](../../benchmarks/rco_10g_gate.json)
  - [`benchmarks/rco_10g_search_report.json`](../../benchmarks/rco_10g_search_report.json)
  - [`benchmarks/RCO-10G_full.json`](../../benchmarks/RCO-10G_full.json)
  - [`benchmarks/speed_RCO-10G.json`](../../benchmarks/speed_RCO-10G.json)
  - [`benchmarks/RCO-10G-PLE_Q1_0_full.json`](../../benchmarks/RCO-10G-PLE_Q1_0_full.json)
  - [`benchmarks/speed_RCO-10G-PLE_Q1_0.json`](../../benchmarks/speed_RCO-10G-PLE_Q1_0.json)
- **Reproducible Code & Unit Tests (`ALL_RCO_LOCAL_TESTS_PASS`)**:
  - [`scripts/rco_gguf_qwen4.py`](../../scripts/rco_gguf_qwen4.py)
  - [`scripts/gguf_splice_rco.py`](../../scripts/gguf_splice_rco.py)
  - [`scripts/test_rco_local.py`](../../scripts/test_rco_local.py)
