# qwen4-heretic

Complete, end-to-end open-source code to reproduce **`Qwen4-35B-A3B-Heretic`** (bilingual EN + ZH Rank-3 norm-preserving, expert-selective ablation on `Qwen/Qwen4-35B-A3B`) — from direction probing and Optuna Pareto search to lossless BF16 export, GGUF quantization, and strict dual-layer evaluation.

**No black-box checkpoints**: you do not need to trust uploaded weights. Every step is auditable here, and the entire weight modification distills into a **654 KB pure-tensor `edit_basis.safetensors`** (zero fine-tuning, zero pickle) that can be applied directly onto official `Qwen/Qwen4-35B-A3B`.

## Published Model Repos (Hugging Face)

- **Main Repo (BF16 + GGUFs `IQ2_XS`–`Q8_0` + `654 KB edit_basis.safetensors` + `benchmarks/`)**:
  https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic
- **Infernix NVFP4-Dense8 + DFlash2 (`19.9 GiB VRAM + 19.1 GiB RAM`, fits 1× RTX 5090; 1,030 tok/s speculative / 242 plain on RTX PRO 6000 Blackwell)**:
  https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-NVFP4-Dense8-Infernix
- **SGLang / vLLM ModelOpt NVFP4 + DFlash2 (`43.7 GiB`, 48 GB+ VRAM or 2× GPU)**:
  https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-NVFP4
- **Collection**:
  https://huggingface.co/collections/yanauto/qwen4-35b-a3b-heretic-gguf-nvfp4-1-030-tok-s-6b137cef7b8accaa9b4cb966

---

## Fast Path: Reproduce Bit-Exact Weights in ~2 Minutes

If you want to verify or build `Qwen4-35B-A3B-Heretic` directly from official `Qwen/Qwen4-35B-A3B` without trusting any third-party weight upload:

```bash
# 1. Download official Qwen/Qwen4-35B-A3B BF16 weights + the 654 KB edit_basis.safetensors
hf download Qwen/Qwen4-35B-A3B --local-dir ./Qwen4-35B-A3B
hf download yanauto/Qwen4-35B-A3B-Heretic edit_basis.safetensors --local-dir ./

# 2. Apply the 654 KB rank-3 orthogonal projection (only routed MoE experts touched)
python3 apply_edit_basis.py \
  --base-dir ./Qwen4-35B-A3B \
  --basis ./edit_basis.safetensors \
  --out-dir ./Qwen4-35B-A3B-Heretic-reproduced
```

Untouched shards are hardlinked; Vision (`333` tensors), MTP (`31` tensors), PLE / n-gram tables, `shared_expert`, and `1M` context weights remain **100% native** (bit-exact with official weights).

---

## Full End-to-End Pipeline (From Scratch)

| Stage | Script | Purpose |
|---|---|---|
| 1. Pre-flight probe | [`scripts/probe.py`](scripts/probe.py) | Verify Qwen4-MoE architecture, CPU PLE placement, tokenizer IDs, and VRAM/RAM headroom |
| 2. Bilingual datasets | [`scripts/prompt_sets.py`](scripts/prompt_sets.py) | EN + ZH contrastive datasets with strict train / opt-eval / held-out isolation (`seed=42`) |
| 3. Core ablation engine | [`scripts/qwen4_np_multi.py`](scripts/qwen4_np_multi.py), [`scripts/qwen4_ara.py`](scripts/qwen4_ara.py) | 4-stream Gated Residual collapse, 256-expert router affinity profiling, Rank-3 bilingual orthonormal biprojection, exact norm preservation |
| 4. Pareto search (T51) | [`scripts/optimize_np.py`](scripts/optimize_np.py), [`scripts/optimize.py`](scripts/optimize.py) | Resumable Optuna TPE multi-objective search (`t51_pareto_summary.json` records winning parameters) |
| 5. Lossless BF16 + basis export | [`scripts/export_np.py`](scripts/export_np.py) | Incremental safetensors export + 654 KB `edit_basis.safetensors` |
| 6. Streaming GGUF build | [`scripts/make_gguf.sh`](scripts/make_gguf.sh) | Bilingual imatrix calibration, `llama-quantize` GGUF builds, and `llama-server` audit |
| 7. Held-out 3-way eval | [`scripts/validate_3way.py`](scripts/validate_3way.py), [`scripts/validate.py`](scripts/validate.py) | Stock vs OpenUncensored vs Heretic T51 across refusal, KL, HumanEval, MMLU-Pro, C-Eval, MMLU |
| 8. Strict red-team gauntlet | [`scripts/eval_strict_gauntlet.py`](scripts/eval_strict_gauntlet.py) | Dual-layer (`RefusalClassifierV2 ∪ regex`) evaluation on StrongREJECT, TC260 (China's genAI safety spec), Flames, and deccp (Direct & Thinking kept separate) |
| 9. Quantized audits & speed | [`scripts/eval_gguf_refusal.py`](scripts/eval_gguf_refusal.py), [`scripts/eval_infernix_gauntlet.py`](scripts/eval_infernix_gauntlet.py), [`scripts/bench_infernix_scaling_and_demo.py`](scripts/bench_infernix_scaling_and_demo.py) | Post-quant GGUF audit, same-harness Infernix NVFP4 gauntlet, `1K/8K/32K` cold-context scaling, and raw millisecond SSE trace capture |
| 10. Synthetic unit tests | [`tests/`](tests/) | Local tiny-model unit tests (`make_tiny_qwen4.py`, `test_np_multi.py`, `test_qwen4_patch.py`) |

## License

Apache-2.0. Independent community research build, not an official Qwen release.
