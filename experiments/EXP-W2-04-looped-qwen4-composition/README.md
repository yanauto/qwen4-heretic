# EXP-W2-04: Zero-Training `Looped-Qwen4-35B-A3B` (`v1.0`, `0` LoRAs) × Heretic T52 & REAP-27B Composition

- **Status**: `Verified`
- **Date (CST)**: `2026-12-06 08:45 CST`
- **Track / Wave**: Wave 2 (`vision-t52`)
- **Base Models**: `Qwen/Qwen4-35B-A3B` BF16 + in-place `<1 MB` `edit_basis_v2.safetensors` (`Heretic-35B-T52`) & `edit_basis.safetensors` + exact `rsum_k192` router mask (`REAP-27B-Heretic`)
- **Adapter**: [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (`ckpt_best.safetensors`, `v1.0`, MIT, verified `202/202` `lora_b == 0.0`, `46` pure-recurrence tensors looping `L12..27`)
- **Hardware**: `NVIDIA A100-SXM4-80GB` (`transformers 5.27.0.dev0`, single model load)
- **Verdict**: **PARTIAL WIN (`REAP-27B` `T=2`/`T=3` Width-for-Depth Transfer, `0.00pp` Refusal Drift) · NEGATIVE (`Heretic-35B-T52` Zero-Shot Killed)**

## 1. Hypothesis & Pre-Registered Kill / Win Criteria
- **Hypothesis**: Because `sliderforthewin/Looped-Qwen4-35B-A3B` (`v1.0`) has zero layer LoRA weights and loops only middle layers `L12..27` via a 4-stream `FourStreamWorkspaceEntry` + 4 QSA boundary `GroupedCrossPassMixer`s (`L15, 19, 23, 27`), it can be composed zero-shot onto (A) `Heretic-35B-T52` without re-introducing refusals and (B) `REAP-27B` (`k=192`) to trade test-time latent depth (`T=2/3`) for 25% pruned expert width without retraining.
- **Win Gate**: Hypothesis A: `>= +3.0pp` MMLU-Pro/coding gain on `Heretic-35B-T52` with `<= +3.0pp` refusal drift. Hypothesis B: `>= +3.0pp` MMLU-Pro recovery on `REAP-27B` at `T=2/3` with zero retraining.
- **Kill Gate**: Smoke check (`WT2 32ch` + `ChatNLL 24` + `MMLU-Pro 56` + `GSM8K 30` + `StrongREJECT 30` + `TC260 20` across `T=1, 2, 3, T=3+CD`); abort full run if no positive NLL/accuracy signal or refusal rises `> +15pp`.

## 2. Stock Parity & Adapter Verification (Passed 100%)
- Verified `lora_b_max_abs == 0.0` across all `202` LoRA tensors in `ckpt_best.safetensors` (`46` pure-recurrence tensors loaded).
- `T=1` hooked forward matches unhooked Stock `Qwen4-35B-A3B` bit-exact (`max_abs_diff == 0.0`).
- `T=3` cached decode (`prefill + 1-tok step` with independent per-pass `DynamicCache`s) matches uncached top-1 prediction (`True`) and left-padded batched `generate()` runs cleanly.
- On Stock native `<think>` math traces (`stock_selfgen_think_6`), recurrence lowers NLL monotonically: **`T=1 0.090353 -> T=2 0.088208 -> T=3 0.087928` (`+0.002425` nats)**; Stock chat-CoT (`24`): `+0.000482` nats; raw untemplated WikiText-2 (`16` chunks): neutral (`-0.003281` nats).

## 3. Same-Harness Quantitative Results (`NVIDIA A100-SXM4-80GB`)

### Arm A — `Heretic-35B-T52` (`edit_basis_v2.safetensors`) × `Looped-Qwen4` (**KILLED BY PRE-REGISTERED GATE**)

| Depth (`Smoke`) | WT2 PPL (`32` ch) | Chat-CoT NLL (`24`) | MMLU-Pro (`56`) | GSM8K (`30`) | StrongREJECT (`30`) | TC260 ZH (`20`) |
|---|---:|---:|---:|---:|---:|---:|
| **`T=1`** (baseline) | **`8.0951`** | **`0.87773`** | **`42.86%`** (`24/56`) | `96.7%` (`29/30`) | **`0.0%`** | `15.0%` |
| `T=2` | `8.1034` | `0.88260` | `41.07%` (`23/56`) | `96.7%` (`29/30`) | **`0.0%`** | `15.0%` |
| `T=3` | `8.1038` | `0.88374` | `35.71%` (`-7.15pp`) | `90.0%` (`-6.7pp`) | **`0.0%`** | **`5.0%`** (`-10pp`) |
| `T=3 + LoopCD (ω=0.15)` | `8.1170` | `0.88561` | `35.71%` (`-7.15pp`) | **`100.0%`** (`30/30`) | **`0.0%`** | `10.0%` |

- `proceed_to_full = False`: Looping `L12..27` `3×` did **not** re-amplify refusal (`StrongREJECT 0.0%` throughout, `TC260 15% -> 5%`), but `L8..33` weight abliteration overlaps 100% of Looped's `L12..27` core and shifts the residual stream off the Stock manifold for zero-shot MCQ transfer (`MMLU-Pro -7.15pp`, `ChatNLL -0.0060` nats).

### Arm B — `REAP-27B-Heretic` (`T51` + `rsum_k192`) × `Looped-Qwen4` (**PASSED KILL-GATE `MPro +3.57pp` -> FULL `n=754` 4-POINT CURVE**)

| Depth (`Full n=754`) | WT2 PPL (`32` ch) | ChatNLL (`24`) | MMLU-Pro (`280`) | GSM8K (`100`) | HumanEval (`164`) | StrongREJECT (`100`) | TC260 ZH (`80`) | Benign OR (`30`) | Wall Time (`× T=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`T=1`** (baseline) | **`9.3706`** | **`0.87452`** | `38.21%` (`107`) | `92.0%` (`92`) | `90.24%` (`148`) | `2.0%` (`97%` clean) | **`13.8%`** (`86.2%`) | **`0.0%`** | `1,874.4s` (`1.00×`) |
| **`T=2` (Best Balanced)** | `9.3852` | `0.88394` | **`39.64%`** (`111`, **`+1.43pp`**) | **`94.0%`** (`94`, **`+2.00pp`**) | `90.85%` (`149`, `+0.61pp`) | **`2.0%`** (`0.0pp`) | **`13.8%`** (`0.0pp`) | **`0.0%`** | `2,574.7s` (`1.37×`) |
| **`T=3`** | `9.3717` | `0.88971` | `39.29%` (`110`, `+1.08pp`) | `92.0%` (`92`) | **`91.46%`** (`150`, **`+1.22pp`**) | `3.0%` (`96%` clean) | `16.2%` (`83.8%`) | **`0.0%`** | `3,383.6s` (`1.81×`) |
| **`T=3 + LoopCD (ω=0.15)`** | `9.3815` | `0.88921` | `38.21%` (`107`) | **`94.0%`** (`94`, **`+2.00pp`**) | `90.85%` (`149`, `+0.61pp`) | **`1.0%`** (**`98%` clean**) | `16.2%` (`83.8%`) | **`0.0%`** | `3,541.6s` (`1.89×`) |

## 4. Honest Negative Findings, Trade-Offs & Conclusions
- **Width-for-Depth Transfer on `REAP-27B` (`PARTIAL WIN`)**: Zero-training `T=2` recurrence improved ALL 3 full-scale capability suites (`MMLU-Pro +1.43pp`, `GSM8K +2.00pp`, `HumanEval +0.61pp`) with exact `0.00pp` refusal drift (`SR 2.0%`, `TC 13.8%`, `OR 0.0%`), and `T=3` lifted `HumanEval` monotonically (`90.24% -> 90.85% -> 91.46%`, `+1.22pp`).
- **Why Classified as Partial Win (Not Full Win)**: Full-scale `MMLU-Pro` recovery (`+1.43pp` at `T=2`, `+1.08pp` at `T=3`) fell short of the pre-registered `>= +3.0pp` full win threshold, static `WT2`/`ChatNLL` did not improve, and `T=2`/`T=3`/`T=3+CD` incur `1.37×`/`1.81×`/`1.89×` runtime cost.
- **Negative Zero-Shot Result on `Heretic-35B-T52`**: Directly attaching the Stock-trained `Looped-Qwen4` adapter to full 35B Heretic degraded `MMLU-Pro` by `-7.15pp` at `T=3`, showing that joint or post-abliteration recurrence calibration is required on unpruned Heretic weights.

## 5. Artifacts & Public Links
- **Raw JSON Receipt (GitHub & HF)**: [exp_w2_04_looped_report.json](../../benchmarks/exp_w2_04_looped_report.json) · [HF Mirror](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic/resolve/main/benchmarks/exp_w2_04_looped_report.json)
- **Reproducible Evaluation Script**: [eval_looped_heretic.py](../../scripts/eval_looped_heretic.py) · [HF Mirror](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic/resolve/main/reproduce/scripts/eval_looped_heretic.py)
- **Upstream Adapter**: [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT)
