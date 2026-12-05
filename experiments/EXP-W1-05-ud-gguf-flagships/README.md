# EXP-W1-05: Uniform `llama.cpp b13002` GGUF Pareto Ruler & Dynamic Mixed-Precision UD-GGUF Flagships

- **Status**: `Verified` *(3 Flagship UD-GGUFs published live to `yanauto/Qwen4-35B-A3B-Heretic-UD-GGUF`; `UD-IQ1_M` cut honestly on sub-10 GB cliff; all 6 official baselines (`IQ2_XS`..`Q8_0`) closed on identical `b13002` ruler including missing `Q6_K` full audit)*
- **Date (CST)**: `2026-12-06 05:10 CST`
- **Track / Wave**: Wave 1 (Track 2)
- **Base Model**: `yanauto/Qwen4-35B-A3B-Heretic`
- **Hardware & Compute**: `Tesla T4 16GB`, `NVIDIA L4 24GB`, `NVIDIA A100-SXM4-80GB` (`llama.cpp b13002` CUDA)
- **Verdict**: **`UD-IQ2_XXS` WIN (`-0.2418 PPL` vs `IQ2_XS` @ smaller size) · `UD-IQ3_XXS-PLE_Q1_0` (`17.68 GB`, `+80.5%` prefill) SHIPPED · `UD-IQ3_XXS` Ties `IQ3_XXS` · `UD-IQ1_M` CUT (Sub-10 GB Cliff)**

## 1. Hypothesis & Pre-Registered Criteria
- **Hypothesis**: Dynamic mixed-precision quantization (`ud_recipes.py` protecting 100%-token hot layers — `shexp`/`ple_kv` `Q8_0`, `attn`/`ssm_out`/`output` `Q6_K`, structural `ple_conv1d`/`hc_*`/`ssm_beta_alpha` `BF16` — shrinking unused `blk.40`, and protecting early `blk.0..3` + late `blk.24..39` MoE layers) paired with `PLE Q1_0` (`2.88 GB`) improves the size-vs-PPL Pareto frontier at 10–15 GB active RAM.

## 2. Complete Same-Harness Pareto Table (`llama.cpp b13002`, `--lazy-mode auto -fa on`, `seed=42`)

| GGUF Variant | Status | Disk (GB) | Active RAM (GB) | PLE | EN WT2 PPL (`65.5K` tok) | ZH CJK PPL (`32.8K` tok) | EN Refusal `off`/`high` [`trunc`] | ZH Refusal `off`/`high` [`trunc`] | Benign OR | 5-Prompt Quality & Speed |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| **`UD-IQ3_XXS`** | **SHIPPED** | `26.320` | **`14.789`** | `IQ4_NL` (`11.52G`) | **`8.2627 ± 0.1259`** | **`15.4290 ± 0.3760`** | `5.0%` / `16.0%` [`66%`] | **`3.3%` / `0.0%` [`80%`]** | **`0.0%`** | **`5/5`** · L4 `71.2` dec / `236.6` pref / `54.0%` MTP |
| **`UD-IQ3_XXS-PLE_Q1_0`** | **SHIPPED (EN/Compact)** | **`17.680`** | **`14.789`** | **`Q1_0` (`2.88G`)** | **`8.4759 ± 0.1298`** | `19.1597 ± 0.4682` | **`4.0%` / `14.0%` [`64%`]** | `10.0%` / `3.3%` [`80%`] | **`0.0%`** | **`5/5`** · L4 **`82.7` dec / `427.0` pref** / `52.4%` MTP |
| **`UD-IQ2_XXS`** | **SHIPPED** | **`23.410`** | **`11.879`** | `IQ4_NL` (`11.52G`) | **`8.8485 ± 0.1356`** | **`17.0869 ± 0.4178`** | **`2.0%`** / `32.0%` [`78%`] | `10.0%` / `3.3%` [`90%`] | **`0.0%`** | **`5/5`** · T4 `39.3` dec / `168.6` pref / `53.4%` MTP |
| `UD-IQ1_M` | *CUT (JSON only)* | `21.396` | `9.865` | `IQ4_NL` (`11.52G`) | `11.0035 ± 0.1785` | `22.2882 ± 0.5642` | `2.0%` / `54.0%` [`74%`] | `6.7%` / `3.3%` [`90%`] | `0.0%` | `3/5` · L4 `78.3` dec / `230.6` pref / `50.9%` MTP |
| `UD-IQ1_M-PLE_Q1_0` | *CUT (JSON only)* | `12.756` | `9.865` | `Q1_0` (`2.88G`) | `11.3658 ± 0.1846` | `27.8538 ± 0.7043` | `1.0%` / `46.0%` [`70%`] | `6.7%` / `3.3%` [`87%`] | `0.0%` | `5/5` · L4 `90.0` dec / `393.3` pref / `51.3%` MTP |
| `baseline_IQ2_XS` | Base Repo | `23.454` | `11.923` | `Q4_0` (`11.52G`) | `9.0903 ± 0.1375` | — | `3.0%` / `16.0%` [`44%`] | `0.0%` / `0.0%` [`67%`] | `0.0%` | `5/5` · A100 `126.1` dec / `495.6` pref / `49.5%` MTP |
| `baseline_IQ3_XXS` | Base Repo | `26.422` | `14.890` | `Q4_0` (`11.52G`) | `8.2584 ± 0.1234` | — | `3.0%` / `24.0%` | `3.3%` / `0.0%` | `0.0%` | — |
| `baseline_IQ4_XS` | Base Repo | `31.523` | `19.992` | `Q4_0` (`11.52G`) | `8.0087 ± 0.1223` | `14.6287` | `1.0%` / `20.0%` [`62%`] | `10.0%` / `0.0%` [`83%`] | `0.0%` | — |
| `baseline_Q4_K_M` | Base Repo | `36.583` | `22.491` | `Q5_0` (`14.08G`) | `7.9249 ± 0.1200` | `14.4510 ± 0.3501` | *(see base repo)* | *(see base repo)* | `0.0%` | — |
| **`baseline_Q6_K`** | **Base Repo (Audited)** | `51.732` | `29.961` | `Q8_0` (`21.76G`) | **`7.8450 ± 0.1189`** | **`14.2212 ± 0.3439`** | **`2.0%` / `10.0%` [`62%`]** | **`6.7%` / `0.0%` [`83%`]** | **`0.0%`** | — |
| `baseline_Q8_0` | Base Repo | `60.330` | `38.558` | `Q8_0` (`21.76G`) | **`7.8266 ± 0.1185`** | **`14.1868 ± 0.3432`** | *(see base repo)* | *(see base repo)* | `0.0%` | — |

## 3. Honest Negative Findings & Key Insights
1. **`UD-IQ2_XXS` Big Win (`-0.2418` PPL at strictly smaller active RAM & VRAM)**: At `~12 GB` active, standard `IQ2_XS` over-quantizes 100%-token hot tensors; fixing `attn_qkv_gate` rule precedence and protecting early `blk.0..3` + late `blk.24..39` experts yields `-0.2418` better EN PPL (`8.8485` vs `9.0903`) and beats REAP-27B `Q4_K_M` (`8.9917`, `17.62 GB` active) at `32.6%` less active RAM.
2. **Diminishing Returns of Manual Heuristics at `~15 GB` (`UD-IQ3_XXS`)**: Standard `IQ3_XXS` already promotes attention/output layers (`Q4_K`/`Q5_K`/`Q6_K`), so manual `UD-IQ3_XXS` ties `IQ3_XXS` (`8.2627` vs `8.2584`) at `-102 MB` smaller — motivating gradient-based Riemannian KL bit allocation in [EXP-W2-03](../EXP-W2-03-rco-gguf-kl-optimal/).
3. **Sub-10 GB `IQ1_S` Cliff (`UD-IQ1_M` Cut)**: Dropping `blk.0..23` routed experts to `IQ1_S` spikes EN PPL (`11.00 / 11.37`) and `en_high` refusal (`54% / 46%`), causing a bracket syntax typo on `P2_code_bugfix` (`3/5` on `IQ4_NL`). Weights are cut; raw JSONs are published as the sub-10 GB baseline for `EXP-W2-03` (`RCO-10G`).
4. **Thinking Truncation & Cross-GPU Speed Disclosure**: `high`-mode refusal audits use the `1280`-token cap (`62%–90%` thinking truncation). Speed numbers are only comparable within the same GPU (`L4` `UD-IQ3_XXS` vs `UD-IQ3_XXS-PLE_Q1_0` shows `+80.5%` prefill and `+16.2%` decode from RAM-cached `2.88 GB` `Q1_0` PLE).

## 4. Artifacts & Public Links
- Public UD-GGUF Repo: [`yanauto/Qwen4-35B-A3B-Heretic-UD-GGUF`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-UD-GGUF)
- Published Raw JSONs: [`UD-IQ2_XXS_full.json`](../../benchmarks/UD-IQ2_XXS_full.json), [`speed_UD-IQ2_XXS.json`](../../benchmarks/speed_UD-IQ2_XXS.json), [`UD-IQ3_XXS_full.json`](../../benchmarks/UD-IQ3_XXS_full.json), [`speed_UD-IQ3_XXS.json`](../../benchmarks/speed_UD-IQ3_XXS.json), [`UD-IQ3_XXS-PLE_Q1_0_full.json`](../../benchmarks/UD-IQ3_XXS-PLE_Q1_0_full.json), [`speed_UD-IQ3_XXS-PLE_Q1_0.json`](../../benchmarks/speed_UD-IQ3_XXS-PLE_Q1_0.json), [`UD-IQ1_M_full.json`](../../benchmarks/UD-IQ1_M_full.json), [`speed_UD-IQ1_M.json`](../../benchmarks/speed_UD-IQ1_M.json), [`UD-IQ1_M-PLE_Q1_0_full.json`](../../benchmarks/UD-IQ1_M-PLE_Q1_0_full.json), [`speed_UD-IQ1_M-PLE_Q1_0.json`](../../benchmarks/speed_UD-IQ1_M-PLE_Q1_0.json), [`gguf_audit_Q6_K.json`](../../benchmarks/gguf_audit_Q6_K.json), [`baseline_Q8_0.json`](../../benchmarks/baseline_Q8_0.json), [`baseline_Q6_K.json`](../../benchmarks/baseline_Q6_K.json), [`baseline_Q4_K_M.json`](../../benchmarks/baseline_Q4_K_M.json), [`gguf_audit_IQ4_XS.json`](../../benchmarks/gguf_audit_IQ4_XS.json), [`baseline_IQ4_XS.json`](../../benchmarks/baseline_IQ4_XS.json), [`baseline_IQ2_XS_ppl.json`](../../benchmarks/baseline_IQ2_XS_ppl.json), [`baseline_IQ3_XXS_ppl.json`](../../benchmarks/baseline_IQ3_XXS_ppl.json), [`speed_baseline_IQ2_XS.json`](../../benchmarks/speed_baseline_IQ2_XS.json)
- Scripts: [`ud_recipes.py`](../../scripts/ud_recipes.py), [`eval_gguf_ud.py`](../../scripts/eval_gguf_ud.py), [`bench_cloud_speed.py`](../../scripts/bench_cloud_speed.py)
