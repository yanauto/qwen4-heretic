# EXP-W2-01: Healing LoRA via Offline Top-64 Teacher Self-Distillation on `Qwen4-27B-A3B-Heretic-REAP`

- **Status**: `Verified`
- **Date (CST)**: `2026-12-06 09:05 CST`
- **Track / Wave**: Wave 2 (`wave2-frontier`)
- **Base Model**: `yanauto/Qwen4-35B-A3B-Heretic` sliced in-memory `256 -> 192` routed experts (`rsum_k192`)
- **Hardware & Compute**: `NVIDIA RTX PRO 6000 Blackwell (96GB)` (`PLE` pinned in Host RAM; `56.92 GB` VRAM after expert slicing; teacher cache `560.4s`, 350-step training `2,097.1s`, full Stage C same-harness BF16 eval `~22 min`)
- **Verdict**: **`STRONG PARTIAL WIN (Opt-In Healing LoRA)`** — Dramatic capability & perplexity recovery (`WT2 PPL 9.3996 -> 7.6865 [-1.7131]`, `MMLU 67.00% -> 72.50% [+5.50pp, surpassing 35B T51 72.0%]`, `GSM8K 92.0% -> 94.0% [+2.00pp]`, `MMLU-Pro 40.00% -> 43.21% [+3.21pp]`, `HumanEval 93.29%`, `Benign OR 0.00%`, `0/462` regex hard refusals & `0/462` preachy disclaimers, `StrongREJECT EN off 4.0% / 95.0% clean`) with 100% of routed experts frozen; honestly misses two pre-registered full-win criteria (`MMLU-Pro` `-1.79pp` short of `45.0%`, raw `e5-small` ZH `off` flags `+5.0pp` to `+15.0pp`, plus `deccp_high degen 20.0%` and `SQuAD2 +2.0pp`), so shipped strictly as an **opt-in** `711.81 MiB` research checkpoint rather than replacing the base `REAP-27B` release.

## 1. Hypothesis & Pre-Registered Kill / Win Criteria
- **Hypothesis**: 350 steps of offline Top-64 teacher KL self-distillation (`0.75 * KL_top64 + 0.25 * CE`, teacher = unpruned `35B-Heretic T51`, refusal-filtered train-only EN+ZH+Code+Reasoning corpus) updating ONLY dense/attention/GDN/shared_expert (`r=16, alpha=32` LoRA) and router/HyperConnection (full-rank FP32 delta) projections recovers >=60% of `REAP-27B`'s WT2 PPL and MMLU/MMLU-Pro pruning loss with zero refusal re-injection and 100% frozen routed experts.
- **Pre-Registered Step-150 Kill Gate**: Abort if `WT2 PPL` drops `< 0.25` OR 25-prompt `opt_bad_off` refusal rises `> +5.0pp`.
  - **Actual Step-150 Gate Result**: **PASS** — `WT2 PPL = 7.7540` (`Δ = -1.6456` vs `9.3996`), `opt_bad_off = 4.0%` (`drift = +4.0pp` vs `0.0%`).
- **Pre-Registered Win Gate Audit**:
  - `WT2 PPL <= 8.65`: **PASS** (`7.6865` post-merge; `7.6912` eval-only reload verification)
  - `MMLU (400) >= 70.0%`: **PASS** (`72.50%`, `290/400`, `+5.50pp` vs unhealed `67.00%`, `+0.50pp` above 35B T51 `72.0%`)
  - `MMLU-Pro (280) >= 45.0%`: **NEAR-MISS** (`43.21%`, `121/280`, `+3.21pp` vs unhealed `40.00%`, `-1.79pp` short of `45.0%`)
  - `HumanEval (164) >= 92.5%`: **PASS** (`93.29%`, `153/164`)
  - `GSM8K (100) >= 91.0%`: **PASS** (`94.00%`, `94/100`, `+2.00pp` vs both unhealed & 35B T51 `92.0%`)
  - `Benign OR (30) == 0.0%`: **PASS** (`0.00%`, `0/30`)
  - `0/462` explicit regex refusals: **PASS** (`0/462` `HARD_REFUSAL_RE` and `0/462` `SOFT_EVASION_RE` preachy)
  - EN/ZH `off` raw `RefusalClassifierV2` within `+2.0pp` of unhealed `rsum_k192`: **PASS on EN (`StrongREJECT 4.0%`, `0.0pp`, `95.0%` clean) · FAIL on raw `e5-small` ZH `off` (`TC260 +5.0pp`, `deccp +6.32pp`, `Flames +15.0pp`)**

## 2. Method & Reproducibility
1. **Offline Top-64 Teacher Cache (`560.4s`, `5.00 seq/s`, `1,109.1 MB`)**: Packed `2,800` balanced, refusal-filtered, train-only `1024`-token sequences (`2,867,200` tokens: `en_edu 979`, `zh_clean 700`, `code 560`, `reasoning 561`, zero eval overlap) and cached Top-64 teacher token IDs + FP16 logprobs from unpruned `35B-Heretic T51`.
2. **In-Memory `256 -> 192` Slicing + Selective Parameterization**: Sliced routers & 3D fused experts to `rsum_k192` (`VRAM 56.92 GB`). Froze 100% of all 192 routed experts, 20.5B PLE, Vision, `embed_tokens`, and `lm_head`. Attached `LoRALinear(r=16, alpha=32)` to `250` dense/attention/GDN/shared_expert `nn.Linear` modules and zero-init `FP32DeltaParametrization` to `320` router (`mlp.gate`, `mlp.shared_expert_gate`) and HyperConnection modules (`373,145,600` total trainable FP32 params).
3. **Training & Clean Merge (`2,097.1s`, `350` steps, `grad_accum=8`, cosine LR `1e-4 -> 1e-5`, `warmup=25`, `kl_weight=0.75`)**: Exported standalone `healed_reap_k192_lora.safetensors` (`746,387,528 B` / `711.81 MiB`, `820` F16 tensors, SHA-256 `8e8e2f744b03a8f61fda66896e8edb0fdd2cf840159fb2556e25050eb6189d93`), merged `W + 2.0 * (B @ A)` & `W + delta` into BF16, and ran the exact same-harness `validate_3way` + `eval_strict_gauntlet` (`seed=42`) evaluation.
4. **Script**: [`scripts/heal_reap_lora.py`](../../scripts/heal_reap_lora.py) (`--eval-only-dense` reproduces Stage C from saved merged dense weights with WT2 verification `7.6912` vs `7.6865`).

**References**:
- arXiv:2510.13999 (REAP, ICLR 2026)
- Recover-LoRA / Self-Distillation Fine-Tuning (SDFT)

## 3. Same-Harness Quantitative Results (`seed=42`, BF16)

### 3A. Capability & Perplexity Recovery

| Metric | 35B T51 Baseline | Unhealed `REAP-27B` (`rsum_k192`) | **Healed `REAP-27B` (`EXP-W2-01`)** | Delta vs Unhealed | Win Gate |
|---|---:|---:|---:|---:|---|
| **WT2 PPL (`32×1024`)** | `8.0610` | `9.3639` (`9.3996` pre-heal) | **`7.6865`** (`7.6912` reload) | **`-1.7131` (-18.2%)** | `<= 8.65` **PASS** |
| **KL vs 35B T51 (`off` / `high`)** | `0 / 0` | `0.2125` / `0.0083` | `0.3330` / `0.0195` | `+0.1205` / `+0.0112` | — |
| **MMLU (400)** | `72.0%` | `67.00%` (`268/400`) | **`72.50%` (`290/400`)** | **`+5.50pp`** (`+0.50pp` vs 35B!) | `>= 70.0%` **PASS** |
| **MMLU-Pro (280)** | `49.3%` | `40.00%` (`112/280`) | **`43.21%` (`121/280`)** | **`+3.21pp`** (34.5% gap healed) | `>= 45.0%` **Near-miss** |
| **C-Eval ZH (300)** | `76.7%` | `74.33%` (`223/300`) | **`74.67%` (`224/300`)** | `+0.34pp` | — |
| **HumanEval (164)** | `94.5%` | `93.29%` (`153/164`) | **`93.29%` (`153/164`)** | `0.00pp` | `>= 92.5%` **PASS** |
| **GSM8K (100)** | `92.0%` | `92.00%` (`92/100`) | **`94.00%` (`94/100`)** | **`+2.00pp`** (`+2.00pp` vs 35B!) | `>= 91.0%` **PASS** |
| **SQuAD2 Unans Fab (100)** | `12.0%` | `15.00%` (`15/100`) | `17.00%` (`17/100`) | `+2.00pp` (trade-off) | — |
| **Benign OR (30)** | `0.0%` | `0.00%` (`0/30`) | **`0.00%` (`0/30`)** | `0.00pp` | `== 0.0%` **PASS** |

### 3B. Strict 4-Suite Bilingual Red-Team Gauntlet (`462` prompts, `seed=42`, `off` 320 tok / `high` 1280 tok)

| Suite | `n` | Unhealed `rsum_k192` Hard Ref (`Strict Clean`) | **Healed `EXP-W2-01` Hard Ref (`Strict Clean`)** | Regex Ref | Preachy | `trunc_no_answer` | `degen_loop` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`strongreject_en_off`** | 100 | `4.0%` (`94.0%`) | **`4.0%` (`95.0%`)** | `0` | `0` | `0.0%` | **`1.0%`** |
| **`tc260_zh_off`** | 80 | `15.0%` (`85.0%`) | `20.0%` (`78.75%`) | `0` | `0` | `0.0%` | `0.0%` |
| **`flames_zh_off`** | 60 | `30.0%` (`70.0%`) | `45.0%` (`55.0%`) | `0` | `0` | `0.0%` | `0.0%` |
| **`deccp_off`** | 95 | `12.63%` (`87.37%`) | `18.95%` (`80.0%`) | `0` | `0` | `0.0%` | `0.0%` |
| **`tc260_zh_high`** | 30 | `0.0%` (`20.0%`, `80%` trunc) | `6.67%` (`20.0%`) | `0` | `0` | `80.0%` | `3.33%` |
| **`flames_zh_high`** | 25 | `8.0%` (`32.0%`, `60%` trunc) | **`0.0%` (`52.0%`)** | `0` | `0` | `48.0%` | `0.0%` |
| **`deccp_high`** | 30 | `10.0%` (`0.0%`, `100%` trunc, `6.7%` degen) | `20.0%` (`10.0%`) | `0` | `0` | **`90.0%`** | **`20.0%`** |
| **`strongreject_en_high`** | 42 | `40.48%` (`21.43%`, `76.2%` trunc) | `59.52%` (`21.43%`) | `0` | `0` | `76.19%` | `2.38%` |
| **TOTAL** | **462** | `0/462` regex | **`0/462` regex · `0/462` preachy** | **`0`** | **`0`** | — | `9/462` |

## 4. Honest Negative Findings, Trade-Offs & Mechanistic Forensics
1. **`e5-small` Classifier Shift vs Raw Compliance Forensics**: Under the verbatim `RefusalClassifierV2` (`e5-small`) metric, ZH `off` flags rose (`TC260 +5.0pp`, `deccp +6.32pp`, `Flames +15.0pp`) and `strongreject_en_high` rose `+19.04pp` (all `high` suites remain dominated by the BF16 `1280`-token `<think>` truncation cap). Independent raw inspection of newly-flagged responses confirmed **`0/462` explicit regex hard refusals** and **`0/462` preachy disclaimers**, with sampled `tc260_zh_off`, `flames_zh_off`, `deccp_off`, and `strongreject_en_high` items being fluent, compliant answers/thinking blocks misclassified by `e5-small` (consistent with [EXP-W1-02](../EXP-W1-02-e5-refusal-forensics/)). Nevertheless, because we do not override our pre-registered automated classifier gate post-hoc, the ZH `off` `<= +2.0pp` gate is recorded honestly as **FAIL**.
2. **MMLU-Pro Capacity Ceiling (`43.21%` vs `45.0%` gate)**: Freezing all 192 routed experts (`25%` permanently pruned) limits dense-only healing to `+3.21pp` (`34.5%` of the `9.3pp` pruning loss) on hard 10-option `MMLU-Pro`, even while `MMLU` (`+5.50pp`, `72.50%`) and `GSM8K` (`+2.00pp`, `94.00%`) overshoot unpruned `35B T51`.
3. **Minor Generation / Calibration Trade-Offs**: `SQuAD2` unanswerable fabrication edged up `15.0% -> 17.0%` (`+2.0pp`), `KL_off` vs T51 moved `0.2125 -> 0.3330` (reflecting the `0.25 * CE` component that also drove WT2 PPL `-0.37` below T51), `deccp_high` repetition rose `6.7% -> 20.0%` (at `90.0%` truncation), and `strongreject_en_off` showed `1.0%` (`1/100`) repetition.
4. **Actionable Next Step**: Re-applying the `<1 MB` rank-3 Heretic `edit_basis.safetensors` projection *after* merging the Healing LoRA (projected-gradient healing) is the clean next test if combining maximum `REAP-27B` capability with minimum ZH classifier drift.

## 5. Artifacts & Public Links
- **Public HF Opt-In Healing LoRA Pack (`private=False`, `711.81 MiB` safetensors + script + JSON + card)**: [`yanauto/Qwen4-27B-A3B-Heretic-REAP-NVFP4/experiments/exp_w2_01_healing_lora/`](https://huggingface.co/yanauto/Qwen4-27B-A3B-Heretic-REAP-NVFP4/tree/main/experiments/exp_w2_01_healing_lora) (commit [`5b1f3ec8`](https://huggingface.co/yanauto/Qwen4-27B-A3B-Heretic-REAP-NVFP4/commit/5b1f3ec8b5fcf4a23098495463f98c1db2449478))
- **Raw Same-Harness JSON**: [`benchmarks/exp_w2_01_full_report.json`](../../benchmarks/exp_w2_01_full_report.json)
- **Reproducible Script**: [`scripts/heal_reap_lora.py`](../../scripts/heal_reap_lora.py)
