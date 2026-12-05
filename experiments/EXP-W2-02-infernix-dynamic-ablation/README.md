# EXP-W2-02: Zero-Regression Infernix Dynamic Ablation Sidecar (`--dynamic-ablation on`) Using T52 KSO

- **Status**: `Planned` *(Pre-Registered Wave 2 Experiment)*
- **Date (CST)**: `2026-12-06 02:00 CST`
- **Track / Wave**: Wave 2
- **Target Hardware & Estimate**: `NVIDIA RTX PRO 6000 Blackwell (96GB)`, `~30-35 min (~5-6 CU est.)`
- **Verdict**: *Pending Execution*

## 1. Hypothesis & Pre-Registered Kill / Win Criteria
- **Hypothesis**: Packaging our T52-KSO orthogonalized refusal direction + bilingual EN/ZH & agentic-context prompt gate into Infernix's native `<500 KB` `ablate-direction-v2` sidecar (`--dynamic-ablation on`) delivers bit-exact Stock accuracy (`0.00pp` MMLU/DocVQA/Vision KL loss) on benign prompts while matching baked Heretic compliance on red-team prompts.
- **Win Gate**: Benign false-trigger rate `<= 2%` on Alpaca/coding-agent/MMLU-val (`0.00pp` delta on non-triggered prompts), `>= 94%` recall on EN+ZH harmful prompts, `0/462` hard regex refusals, `Benign OR == 0/30 (0.0%)`, `<1%` DFlash2 decode overhead.
- **Kill Gate**: If a single bilingual gate threshold cannot separate harmful ZH (`TC260`/`Flames`/`deccp`) from benign ZH at `<=10%` benign false-trigger rate, ship static `<350 KB` KSO sidecar and log the bilingual separation boundary.

## 2. Method & References
1. Harvest `<|im_end|>` user-turn hidden states via Stock `infernix-serve /v1/score` (`hidden_states_position: "last_user_end"`) over EN+ZH harmful prompts vs Alpaca + MMLU-dev + ZH benign + 4 long agentic system prompts.
2. Export `<500 KB` `ablate-direction-v2` JSON+f32 sidecar carrying per-layer KSO refusal directions + calibrated `off`/`on` gate thresholds.
3. Live-verify on `infernix-serve --ablate sidecar.json --dynamic-ablation on` across the 462-prompt strict gauntlet, benign OR, agentic replay, and DFlash2 throughput.

**References**:
- Wallawalla47/Infernix docs/ablate.md:98-220 & qwen4_35b_a3b-design.md §15A
- OBLITERATUS/Qwen4-35B-A3B-OBLITERATED

## 3. Same-Harness Quantitative Results
*To be populated verbatim from raw JSONs upon completion and independent audit.*

## 4. Honest Negative Findings, Trade-Offs & Failure Modes
*To be recorded transparently (both positive and negative outcomes).*

## 5. Artifacts & Public Links
*Public HF repos (`private=False`) and raw JSON paths in `results/` will be linked here after verification.*
