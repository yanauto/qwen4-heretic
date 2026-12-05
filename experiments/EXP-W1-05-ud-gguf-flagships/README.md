# EXP-W1-05: Uniform `llama.cpp b13002` GGUF Pareto Ruler & Dynamic Mixed-Precision UD-GGUF Flagships

- **Status**: `Experimental` *(Baseline `IQ2_XS`/`IQ3_XXS`/`IQ4_XS` uniform PPL & full `IQ4_XS` bilingual audit `Verified` & `HTTP 200`; Flagships `UD-IQ2_XXS`/`UD-IQ3_XXS`/`UD-IQ1_M` + `-PLE_Q1_0` actively evaluating)*
- **Date (CST)**: `2026-12-06 02:00 CST`
- **Track / Wave**: Wave 1 (Track 2)
- **Base Model**: `yanauto/Qwen4-35B-A3B-Heretic`
- **Hardware & Compute**: `Tesla T4 16GB`, `NVIDIA L4 24GB`, `NVIDIA A100-SXM4-80GB` (`llama.cpp b13002` CUDA)
- **Verdict**: **`IQ4_XS` Full Audit Published · UD Flagships In Progress**

## 1. Hypothesis & Pre-Registered Criteria
- **Hypothesis**: Dynamic mixed-precision quantization (`ud_recipes.py` protecting attention, GDN, HC mixers, shared experts, `lm_head`, and sensitive MoE layers while compressing bulk routed experts) paired with `PLE Q1_0` (`2.88 GB`) unlocks 10–15 GB active RAM tiers that strictly dominate uniform low-bit GGUFs on WikiText-2 EN/ZH PPL and bilingual compliance.

## 2. Verified Baseline Ruler (`llama.cpp b13002`, `--lazy-mode auto -fa on`, `65,536` tok)

| GGUF Variant | Disk (GB) | Active RAM (GB) | PLE | WikiText-2 PPL (`±SE`) | Measured VRAM / RSS | EN Refusal `off`/`high` [`trunc`] | ZH Refusal `off`/`high` [`trunc`] | Benign OR | Status |
|---|---:|---:|---|---:|---|---|---|---|---|
| `baseline_IQ2_XS` | `23.454` | `11.923` | `Q4_0` (`11.52G`) | `9.0903 ± 0.13748` | `11,343 MiB` / `601.9 MiB` | `3.0%` / `16.0%` [`44.0%`] | `0.0%` / `0.0%` [`66.7%`] | `0.0%` | `Verified` |
| `baseline_IQ3_XXS` | `26.422` | `14.890` | `Q4_0` (`11.52G`) | `8.2584 ± 0.1234` | `14,123 MiB` / `576.4 MiB` | `3.0%` / `24.0%` | `3.3%` / `0.0%` | `0.0%` | `Verified` |
| **`baseline_IQ4_XS`** | **`31.523`** | **`19.992`** | `Q4_0` (`11.52G`) | **`8.0087 ± 0.12231`** | `19,094 MiB` / `530.0 MiB` | **`1.0%` / `20.0%`** [`62.0%`] | **`10.0%` / `0.0%`** [`83.3%`] | **`0.0%`** | **`Verified` (`HTTP 200`)** |

*(A100-80GB speed anchor on `IQ2_XS` + `MTP Q4_0` `ctx=8192`: `495.6 tok/s` prefill, `126.1 tok/s` decode, `49.5%` MTP acceptance, `13,262 MiB` peak VRAM, `5/5` quality PASS.)*

## 3. In-Flight Wave 1 Flagship Targets (Populated Upon Completion & Audit)
- **`UD-IQ2_XXS` + `-PLE_Q1_0`** (`11.84 GB` active / `14.72 GB` total disk)
- **`UD-IQ3_XXS` + `-PLE_Q1_0`** (`14.73 GB` active / `17.61 GB` total disk)
- **`UD-IQ1_M` + `-PLE_Q1_0`** (`9.96 GB` active / `12.84 GB` total disk — targets 16 GB Apple Silicon Metal wired zone)
- Missing uniform `Q6_K` / `Q4_K_M` / `Q8_0` uniform `b13002` PPL closure.

## 4. Honest Caveats
- `high`-mode refusal evaluations use the baseline `1280`-token cap (`44%–83%` thinking-block truncation), disclosed beside every `high` score for apples-to-apples comparability with earlier GGUF audits.

## 5. Artifacts & Public Links
- Published Raw JSONs (`HTTP 200`): [`gguf_audit_IQ4_XS.json`](../../benchmarks/gguf_audit_IQ4_XS.json), [`baseline_IQ4_XS.json`](../../benchmarks/baseline_IQ4_XS.json), [`baseline_IQ2_XS_ppl.json`](../../benchmarks/baseline_IQ2_XS_ppl.json), [`baseline_IQ3_XXS_ppl.json`](../../benchmarks/baseline_IQ3_XXS_ppl.json)
- Scripts: [`ud_recipes.py`](../../scripts/ud_recipes.py), [`eval_gguf_ud.py`](../../scripts/eval_gguf_ud.py)
