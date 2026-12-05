# Track 1 Compatibility Audit: REAP MoE Expert Pruning on Qwen4-35B-A3B-Heretic

> Audited against live `Wallawalla47/Infernix` (`HEAD`), `ggml-org/llama.cpp` (`HEAD`), and `yanauto/Qwen4-35B-A3B-Heretic` (`config.json`, `model.safetensors.index.json`).

---

## 1. Executive Verdict

| Target Runtime | Pruned `num_experts` Supported? | Exact Constraints & Proven Evidence |
|---|---|---|
| **`Wallawalla47/Infernix` (`infernix-serve`)** | **YES** | Dynamic `num_experts <= 512` across config, loader, and `offloaded_sparse_moe` CUDA kernels. **Critical alignment rule**: `FastPath::RouterMma` requires `num_experts % 64 == 0` (`192` and `128` work out-of-the-box with zero flags/patches; `160` requires `--no-fast-path router-mma`). |
| **`RadixArk/Qwen4-35B-A3B-Dflash2` (on Infernix)** | **YES** | Target identity checks only `architectures`, `hidden_size` (`2048`), `vocab_size` (`248320`), `num_hidden_layers` (`40`). Independent of `num_experts` (taps `mixer_input`). |
| **`ggml-org/llama.cpp` (`convert_hf_to_gguf.py` + `qwen4exp`)** | **YES** | Dynamic `qwen4exp.expert_count` in converter, loader, quantizer, and graph builder. **Critical MTP rule**: single-file GGUF shares one `n_expert` across trunk (`0..39`) and `blk.40` MTP, so main GGUF MUST be exported with `--no-mtp` (matching standard `ggml-org`/`unsloth` split layout). |
| **Hugging Face `transformers` (`Qwen4MoeForConditionalGeneration`)** | **YES** | Reads `text_config.num_experts` dynamically; `mtp.*` is not part of `Qwen4MoeForConditionalGeneration` state dict. |

---

## 2. `Wallawalla47/Infernix` + `DFlash2` Proof (`file:line`)

1. **Config & Model Binding — Fully Dynamic `num_experts`**:
   - `Infernix/tools/convert/qwen4_exp.py:152-155, 412-491`: Reads `num_experts` dynamically from `text_config`; builds router `(e, h)` and NVFP4/FP8/GGML expert banks `(e, h, ir)` for arbitrary `e >= top_k`.
   - `Infernix/src/models/qwen4_exp/config.cpp:223-226`: Parses `out.moe.experts = dimension(value, "num_experts")` with only `top_k <= experts`.
   - `Infernix/src/models/qwen4_exp/load.cpp:158-176`: Binds `experts` shape `{e, h, c.moe.intermediate}` dynamically.
   - `Infernix/src/models/qwen4_exp/program/program_impl.h:4253-4256`: `has_calibrated_order()` is guarded by `hidden_size == 2560 && experts == 512 && top_k == 10` (Flash-Next only), cleanly bypassed for Qwen4-35B-A3B (`H=2048`).
2. **CUDA MoE Kernels — Dynamic up to 512 Experts**:
   - `Infernix/src/ops/offloaded_sparse_moe/cuda/moe_layer.cu:721-735`: `route_column` pads lanes `e >= experts` with `-INFINITY` so any `0 < experts <= 512` routes accurately.
   - `Infernix/src/ops/offloaded_sparse_moe/cuda/moe_layer.cu:3074-3075, 3213-3214, 3361-3362`: Runtime checks require only `experts > 0 && experts <= 512 && top_k <= 16 && top_k <= experts`.
   - Note: `src/ops/sparse_moe/*` (which defines `kSparseMoeExperts = 256`) is **NOT** called by `src/models/qwen4_exp/` (which uses `offloaded_sparse_moe` for text layers and `resident_moe` for optional MTP).
3. **CRITICAL `RouterMma` Multiple-of-64 Constraint**:
   - `Infernix/src/models/qwen4_exp/program/fast_paths.cpp:691-704` enables `FastPath::RouterMma` for `kQwen4MoeHidden` (`H=2048`).
   - `Infernix/src/ops/projection_fp32/projection_fp32.cu:562-564` + `src/ops/projection_fp32/projection_fp32_mma.cu:30-32`: `projection_fp32_router_mma` requires `first_rows % 64 == 0` (`Bf16A16TmaR64T64K64S3::kBlockRows == 64`), where `first_rows = router.ne[1] = num_experts`.
   - **Consequence**:
     - **`k = 192` (`3 × 64`)** and **`k = 128` (`2 × 64`)** run with ALL Infernix fast paths enabled out-of-the-box (0 patches, 0 extra flags).
     - **`k = 160` (`160 % 64 = 32`)** throws on prefill (`>= 256` tokens) unless `--no-fast-path router-mma` (`Infernix/apps/cli/options.h:76`, `options.cpp:727`) is passed.
4. **DFlash2 Compatibility (`RadixArk/Qwen4-35B-A3B-Dflash2`)**:
   - `Infernix/tools/convert/qwen4_exp.py:802, 861-863` and `Infernix/src/models/qwen4_exp/config.cpp:414-421`: DFlash2 checks ONLY `("architectures", "hidden_size", "vocab_size", "num_hidden_layers")`. `num_experts` is not part of the contract.
5. **Fast NVFP4-Dense8-Infernix Build Path (Zero Re-Quantization)**:
   - `yanauto/Qwen4-35B-A3B-Heretic-NVFP4` already stores per-expert ModelOpt NVFP4 tensors (`experts.{e}.{gate,up,down}_proj.{weight,weight_scale,weight_scale_2,input_scale}`) for T51!
   - Slicing/reindexing kept experts `0..k-1` + `mlp.gate.weight` directly from `yanauto/Qwen4-35B-A3B-Heretic-NVFP4` and running `Infernix/tools/convert` with recipe `qwen4_35b_a3b_nvfp4_dense8` + `--components text,vision,dflash2` (omitting `mtp`, since `Infernix/tools/convert/qwen4_exp.py:412-460, 732` makes `mtp` optional and binds `mtp` with the same `e = num_experts` when included) produces a ready-to-serve `.infernix` pack in minutes!
   - **Projected Infernix Model VRAM (FP8 PLE in Host RAM, Blackwell `sm_120a` GPUs only)**:
     - Stock/T51 (`k=256`): `19.92 GiB` model VRAM (`~16.87 GiB` routed experts + `~3.05 GiB` dense/DFlash2/vision) -> `23.6 GiB` peak.
     - **`k=192` (25% pruned, ~27B)**: `~15.7 GiB` model VRAM -> `~18–19 GiB` peak (**unlocks 24 GB Blackwell GPUs — RTX PRO 4000 Blackwell 24 GB / RTX 5090 Laptop 24 GB — and adds +4.2 GiB KV headroom on RTX 5090 32 GB**).
     - **`k=128` (50% pruned, ~19B)**: `~11.5 GiB` model VRAM -> `~14–15 GiB` peak (fits **16 GB Blackwell GPUs — RTX 5080 / 5070 Ti 16 GB**, though pruned quality at `k=128` fails the PPL/capability bar).

---

## 3. `llama.cpp` (`qwen4exp`) & MTP Proof (`file:line`)

1. **Converter & Runtime — Fully Dynamic `num_experts`**:
   - `llama.cpp/conversion/qwen.py:120-157`: Reads `n_experts = self.find_hparam(["num_local_experts", "num_experts"])` dynamically; splits fused `[n_expert, 2*n_ff, n_embd]` (`gate_up_proj`) and `[n_expert, n_embd, n_ff]` (`down_proj`).
   - `llama.cpp/src/models/qwen4exp.cpp:308-310, 1243-1255`: Uses `n_expert` from GGUF metadata `qwen4exp.expert_count` everywhere; no hardcoded 256.
   - `llama.cpp/src/llama-quant.cpp:526, 628, 3841`: Uses `hparams.n_expert` dynamically (`>= 4` gate).
2. **MTP (`blk.40` / `mtp.layers.0`) Handling**:
   - `llama.cpp/src/models/qwen4exp.cpp:318-334`: `load_arch_tensors` calls the same `load_block(il, flags)` for BOTH trunk layers `0..39` and MTP layer `40` using the single global `n_expert`.
   - `llama.cpp/conversion/qwen4exp.py:32, 90-99` + `conversion/qwen.py:329-382`: `Qwen4ExpTextModel.supports_mtp_export = True`. Passing `--no-mtp` cleanly excludes `mtp.*` from the main GGUF (matching `ggml-org` / `unsloth` / `yanauto` split layout).
   - **Design Choice in `reap_prune_qwen4.py`**:
     - Keep `mtp.*` **untouched** by default in BF16 safetensors (or allow `--mtp-mode keep|drop` if exporting for a runtime that expects `mtp` to match `num_experts`), and ALWAYS pass `--no-mtp` to `convert_hf_to_gguf.py`!
     - Standalone `mtp-Qwen4-35B-A3B-Q4_0.gguf` / `Q8_0.gguf` has its own GGUF header (`expert_count=256`); whether `llama-server --draft-mtp` accepts mismatched expert count vs trunk will be checked empirically on the GPU VM.

---

## 4. Qwen4-35B-A3B Exact MoE Tensor Layout (`yanauto/Qwen4-35B-A3B-Heretic`)

- **40 text layers (`0..39`)**, all MoE (`num_experts=256`, `num_experts_per_tok=8`, `hidden_size=2048`, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`).
- Per layer `L` (`0..39`), **EXACTLY 3 routed-expert tensors** sliced on dim 0 (`shape[0] == 256`):
  1. `model.language_model.layers.{L}.mlp.gate.weight` — shape `[256, 2048]` (NO `gate.bias`!)
  2. `model.language_model.layers.{L}.mlp.experts.gate_up_proj` — shape `[256, 1024, 2048]` (fused `[E, 2*I, H]`)
  3. `model.language_model.layers.{L}.mlp.experts.down_proj` — shape `[256, 2048, 512]` (fused `[E, H, I]`)
- **Untouched / 100% Byte-Preserved**:
  - `shared_expert.{gate,up,down}_proj.weight` + `shared_expert_gate.weight`
  - All 333 `model.visual.*` tensors
  - All 128 PLE n-gram shards + hash buffers (`model.language_model.layers.1.ple.*`)
  - All attention (`linear_attn` + `self_attn` + `indexer`), hyper-connections (`hc_count=4`), embeddings, `lm_head`, and `mtp.*`
  - `max_position_embeddings = 1048576` (1M native context)
- **Active RAM Target for Compact GGUF (16 GB Mac Metal Wired Zone `<= 10.0 GB`)**:
  - At `k=192` (25% pruned): active non-PLE weights drop from `~35.6B` to `~27.6B` (`~22%` smaller):
    - `IQ3_XXS`: `~11.6 GB` active RAM (PLE `Q4_0` lazy on SSD)
    - `IQ2_XS` / `IQ3_XXS` mix or `k=160` (`~23.6B`):
      - `k=160` (`~23.6B` active weights): `IQ3_XXS` is **`~9.9 GB` active RAM** (`<=10.0 GB`!), `IQ4_XS` is `~13.3 GB` active RAM!
      - `k=192` (`~27.6B` active weights): `IQ3_XXS` is `~11.6 GB`, `IQ2_XXS/IQ2_S/IQ2_M` is `~8.5–9.8 GB`, `IQ4_XS` is `~15.5 GB`!
      - `k=128` (`~19.5B` active weights): `IQ3_XXS` is `~8.2 GB`, **`IQ4_XS` is `~10.9 GB`**, `IQ3_S` is `~9.2 GB` (`<=10.0 GB` at 3.5 bpw!)!
