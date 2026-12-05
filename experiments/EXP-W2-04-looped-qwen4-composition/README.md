# EXP-W2-04: Zero-Training `Looped-Qwen4-35B-A3B` (`v1.0`, `0` LoRAs) × Heretic T52 & REAP-27B Composition

- **Status**: `Planned` *(Pre-Registered Wave 2 Experiment)*
- **Date (CST)**: `2026-12-06 02:00 CST`
- **Track / Wave**: Wave 2
- **Target Hardware & Estimate**: `NVIDIA A100-SXM4-80GB (via `jasontitus/loopedqwen-next`)`, `~50-60 min (~11-13 CU est.)`
- **Verdict**: *Pending Execution*

## 1. Hypothesis & Pre-Registered Kill / Win Criteria
- **Hypothesis**: Because `sliderforthewin/Looped-Qwen4-35B-A3B` (`v1.0`, `22.8 MB`) has zero layer LoRA weights and loops only middle layers `L12..27`, it composes zero-shot on top of (A) `Heretic-35B-T52` without re-introducing refusals and (B) `REAP-27B` (`k=192`) to test whether test-time latent depth (`T=2/3`) recovers pruned reasoning capacity without retraining.
- **Win Gate**: Hypothesis A: `>= +3.0pp` MMLU-Pro/coding gain on `Heretic-35B-T52` with `<= +3.0pp` refusal drift. Hypothesis B: `>= +3.0pp` MMLU-Pro recovery on `REAP-27B` at `T=2/3` with zero training.
- **Kill Gate**: Run 10-min 30-sample smoke (`WT2 NLL` + `GSM8K` + `StrongREJECT` at `T=1,2,3`); abort immediately if `loop_gain_t3 <= 0` or refusal jumps `> +15pp`.

## 2. Method & References
1. Load `sliderforthewin/Looped-Qwen4-35B-A3B` (`ckpt_best.safetensors`) via `jasontitus/loopedqwen-next` on A100-80GB (note: Infernix `--loop-adapter` is Qwen3.5/3.8 dense only).
2. Evaluate paired `T=1 vs T=2 vs T=3` on `Heretic-35B-T52` and `REAP-27B` across GSM8K-100, HumanEval-164, MMLU-Pro-280, and StrongREJECT + TC260.
3. Verify Apple Silicon `beamivalice/sushi` sidecar compatibility notes for `Heretic` Cooler packs.

**References**:
- sliderforthewin/Looped-Qwen4-35B-A3B (MIT)
- jasontitus/loopedqwen-next/docs/SUSHI_QWEN4_35B.md

## 3. Same-Harness Quantitative Results
*To be populated verbatim from raw JSONs upon completion and independent audit.*

## 4. Honest Negative Findings, Trade-Offs & Failure Modes
*To be recorded transparently (both positive and negative outcomes).*

## 5. Artifacts & Public Links
*Public HF repos (`private=False`) and raw JSON paths in `results/` will be linked here after verification.*
