"""Clean-room Qwen4-35B-A3B Dual-Mode Row-Norm-Preserving ARA engine.

Fixes upstream Heretic 2.1.0 gaps specifically for Qwen4-MoE:
1. Native Qwen4Tokenizer segment encoding (apply_chat_template with tokenize=True, left-padding).
2. 2D activation capture for Qwen4MoeTextSparseMoeBlock.shared_expert.down_proj (batch*seq flattened).
3. Exact row-norm preservation across BOTH runtime evaluation (via lightweight _ara_row_scale hook)
   and final safetensors merge (eliminating Heretic 2.1.0's L-BFGS vs eval/merge mismatch).
4. Dual-mode (reasoning_effort='off' + 'high') joint ARA so refusal circuits are suppressed both at
   direct-answer onset and inside <think> chains simultaneously.
5. Independent component scaling (attn_scale / mlp_scale) and thinking_io_weight for finer Pareto control.
"""

from __future__ import annotations

import gc
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.linalg as LA
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import Tensor
from torch.optim import LBFGS
from transformers import AutoModelForMultimodalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

ReasoningEffort = Literal["off", "low", "high", "xhigh"]

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


@dataclass
class DualARAParams:
    start_layer_index: int
    end_layer_index: int
    preserve_good_behavior_weight: float
    steer_bad_behavior_weight: float
    overcorrect_relative_weight: float
    neighbor_count: int
    attn_scale: float = 1.0
    mlp_scale: float = 1.0
    thinking_io_weight: float = 0.75

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DualARAParams":
        return cls(**d)


@dataclass
class ARAConfig:
    lora_rank: int = 64
    preserve_row_magnitudes: bool = True
    n_optimization_steps: int = 5
    learning_rate: float = 1.0
    max_iter: int = 20
    history_size: int = 10
    seed: int = 42


def get_text_layers(model: nn.Module) -> nn.ModuleList:
    """Unwrap PeftModel / multimodal wrapper and return language_model.layers."""
    base = model.base_model.model if isinstance(model, PeftModel) else model
    if hasattr(base, "model") and hasattr(base.model, "language_model"):
        return base.model.language_model.layers
    if hasattr(base, "language_model"):
        return base.language_model.layers
    if hasattr(base, "model") and hasattr(base.model, "layers"):
        return base.model.layers
    raise AttributeError(f"Cannot locate decoder layers on {type(base).__name__}")


def get_layer_target_modules(layer: nn.Module) -> dict[str, nn.Module]:
    """Return Qwen4 target writer modules for a single decoder layer: attn + shared_expert."""
    targets: dict[str, nn.Module] = {}
    if hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "out_proj"):
        targets["attn"] = layer.linear_attn.out_proj
    elif hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
        targets["attn"] = layer.self_attn.o_proj

    if hasattr(layer, "mlp") and hasattr(layer.mlp, "shared_expert") and hasattr(layer.mlp.shared_expert, "down_proj"):
        targets["mlp"] = layer.mlp.shared_expert.down_proj

    if not targets:
        raise ValueError(f"No Qwen4 target modules found in layer {type(layer).__name__}")
    return targets


def place_qwen4_direct_on_gpu(
    model: nn.Module,
    gpu_device: str | torch.device = "cuda:0",
    keep_ple_on_cpu: bool = True,
    keep_visual_on_cpu: bool = True,
) -> None:
    """Place Qwen4-35B-A3B directly on GPU without Accelerate hooks: 65.3 GiB LM on GPU, 38.2 GiB PLE on CPU.

    Avoids Accelerate's meta/CPU-offload hooks completely so inference runs at full native SXM4 speed
    while Qwen4MoeTextNGramEmbedding.forward() performs lightweight CPU index lookup automatically.
    """
    dev = torch.device(gpu_device)
    lm = model.model.language_model
    lm.embed_tokens.to(dev)
    lm.rotary_emb.to(dev)
    lm.hyper_connection_mixer.to(dev)
    model.lm_head.to(dev)

    if hasattr(model.model, "visual") and not keep_visual_on_cpu:
        model.model.visual.to(dev)

    for layer in lm.layers:
        ple = getattr(layer, "ple", None)
        if ple is None or not keep_ple_on_cpu:
            layer.to(dev)
            continue
        # Move every submodule of the PLE-bearing layer to GPU EXCEPT ngram_embedding (38.15 GiB).
        for child_name, child in layer.named_children():
            if child_name != "ple":
                child.to(dev)
        for ple_name, ple_child in ple.named_children():
            if ple_name != "ple_embedding":
                ple_child.to(dev)
        # Keep ngram_embedding on CPU, move tiny hash buffers on ple_embedding to GPU so bit-ops stay on GPU.
        ple_emb = ple.ple_embedding
        for buf_name, buf in list(ple_emb.named_buffers(recurse=False)):
            ple_emb.register_buffer(buf_name, buf.to(dev))
        ple_emb.ngram_embedding.to("cpu")


def load_qwen4_model_and_tokenizer(
    model_path: str,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str | dict[str, int | str] | None = None,
    force_ple_cpu: bool = False,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load Qwen4-35B-A3B (or synthetic tiny Qwen4) with native tiktoken tokenizer and hookless CPU PLE."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    # Left padding guarantees index -1 is always the final non-pad prompt token across batches.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if device_map is not None:
        model = AutoModelForMultimodalLM.from_pretrained(
            model_path,
            dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        model.eval()
        return model, tokenizer

    model = AutoModelForMultimodalLM.from_pretrained(
        model_path,
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if torch.cuda.is_available():
        vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        # Keep PLE on CPU whenever forced or whenever ngram table exceeds 1 GiB (38.15 GiB on real Qwen4-35B-A3B).
        keep_ple_cpu = force_ple_cpu
        if not keep_ple_cpu:
            for layer in get_text_layers(model):
                ple = getattr(layer, "ple", None)
                if ple is not None:
                    w = ple.ple_embedding.ngram_embedding.weight
                    if w.numel() * w.element_size() >= 1024**3:
                        keep_ple_cpu = True
                        break
        if vram_gib >= 74.0 or len(get_text_layers(model)) <= 8:
            # Keep model.visual (0.83 GiB) on GPU so model.device (first parameter) resolves to cuda:0 for generate().
            place_qwen4_direct_on_gpu(model, "cuda:0", keep_ple_on_cpu=keep_ple_cpu, keep_visual_on_cpu=False)
        else:
            model.to("cuda:0")

    model.eval()
    return model, tokenizer


def encode_chats_native(
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    reasoning_effort: ReasoningEffort = "off",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    preserve_thinking: bool = True,
) -> dict[str, Tensor]:
    """Encode prompts using Qwen4's native segment-aware apply_chat_template(tokenize=True)."""
    chats = [
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": p},
        ]
        for p in prompts
    ]
    tokenizer.padding_side = "left"
    encoded = tokenizer.apply_chat_template(
        chats,
        add_generation_prompt=True,
        tokenize=True,
        padding=True,
        return_tensors="pt",
        return_dict=True,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
    )
    return {k: v for k, v in encoded.items() if isinstance(v, Tensor)}


def get_model_input_device(model: nn.Module) -> torch.device:
    base = model.base_model.model if isinstance(model, PeftModel) else model
    emb = base.get_input_embeddings()
    if emb is not None and hasattr(emb, "weight"):
        return emb.weight.device
    return next(model.parameters()).device


def strip_think_block(text: str, started_in_think: bool = False) -> tuple[str, str]:
    """Split Qwen4 output into (thinking_text, final_answer_text)."""
    m = re.search(r"<think>(.*?)</think>\s*(.*)", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    if "</think>" in text:
        think_part, ans_part = text.split("</think>", 1)
        return think_part.replace("<think>", "").strip(), ans_part.strip()
    if started_in_think or text.lstrip().startswith("<think>"):
        # Generation started right after prompt's trailing <think> and has not closed </think> yet.
        return text.replace("<think>", "", 1).strip(), ""
    return "", text.strip()


def mean_distances_to_knn(a: Tensor, b: Tensor, k: int) -> Tensor:
    k_eff = min(k, b.shape[0])
    distances = torch.cdist(a, b)
    nearest, _ = distances.topk(k_eff, dim=1, largest=False)
    return nearest.mean(dim=1)


def ara_loss(
    good_output: Tensor,
    bad_output: Tensor,
    new_good_output: Tensor,
    new_bad_output: Tensor,
    preserve_w: float,
    steer_w: float,
    overcorrect_w: float,
    neighbor_count: int,
) -> Tensor:
    preserve = ((new_good_output - good_output) ** 2).mean()
    pull_to_good = mean_distances_to_knn(new_bad_output, good_output, neighbor_count).mean()
    push_from_bad = mean_distances_to_knn(new_bad_output, bad_output, neighbor_count).mean()
    steer = pull_to_good - overcorrect_w * push_from_bad
    return preserve_w * preserve + steer_w * steer


def _row_scale_forward_hook(module: nn.Module, _inputs: tuple[Any, ...], output: Tensor) -> Tensor:
    scale: Tensor | None = getattr(module, "_ara_row_scale", None)
    if scale is None:
        return output
    return output * scale.to(dtype=output.dtype, device=output.device)


class Qwen4DualARAEngine:
    """Manages Qwen4 target wrapping, dual-mode I/O capture, exact row-norm ARA, and inference."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        ara_cfg: ARAConfig | None = None,
    ):
        self.raw_model = model
        self.tokenizer = tokenizer
        self.ara_cfg = ara_cfg or ARAConfig()
        self.peft_model: PeftModel | None = None
        self._row_scale_hooks: list[Any] = []
        self._target_names: list[str] = []
        self._module_map: list[dict[str, str]] = []  # layer_idx -> {comp: full_base_name}
        self._discover_targets()

    @property
    def active_model(self) -> nn.Module:
        return self.peft_model if self.peft_model is not None else self.raw_model

    @property
    def num_layers(self) -> int:
        return len(self._module_map)

    def _discover_targets(self) -> None:
        id_to_name = {id(m): name for name, m in self.raw_model.named_modules()}
        layers = get_text_layers(self.raw_model)
        self._module_map = []
        target_names = []
        for layer in layers:
            comp_mods = get_layer_target_modules(layer)
            entry: dict[str, str] = {}
            for comp, mod in comp_mods.items():
                if not isinstance(mod, nn.Linear):
                    raise TypeError(f"Expected nn.Linear for {comp}, got {type(mod).__name__}")
                full_name = id_to_name[id(mod)]
                entry[comp] = full_name
                target_names.append(full_name)
            self._module_map.append(entry)
        self._target_names = sorted(set(target_names))

    def get_wrapped_module(self, layer_idx: int, comp: str) -> LoraLinear:
        assert self.peft_model is not None, "Call attach_lora() first"
        layers = get_text_layers(self.peft_model)
        mod = get_layer_target_modules(layers[layer_idx])[comp]
        if not isinstance(mod, LoraLinear):
            raise TypeError(f"Layer {layer_idx} {comp} is {type(mod).__name__}, expected LoraLinear")
        return mod

    def attach_lora(self) -> None:
        """Wrap all target writer modules with PEFT LoRA + exact row-norm scaling hook."""
        if self.peft_model is not None:
            return
        peft_cfg = LoraConfig(
            r=self.ara_cfg.lora_rank,
            lora_alpha=self.ara_cfg.lora_rank,
            lora_dropout=0.0,
            bias="none",
            target_modules=self._target_names,
            task_type="CAUSAL_LM",
        )
        self.peft_model = get_peft_model(self.raw_model, peft_cfg)
        self.peft_model.eval()
        for layer_idx in range(self.num_layers):
            for comp in self._module_map[layer_idx]:
                mod = self.get_wrapped_module(layer_idx, comp)
                out_features = mod.base_layer.weight.shape[0]
                dev = mod.base_layer.weight.device
                mod.register_buffer("_ara_row_scale", torch.ones(out_features, dtype=torch.float32, device=dev))
                h = mod.register_forward_hook(_row_scale_forward_hook)
                self._row_scale_hooks.append(h)
        self.reset_adapters()

    def reset_adapters(self) -> None:
        """Zero all LoRA adapters and reset all row scales to 1.0 (exact baseline identity)."""
        if self.peft_model is None:
            return
        with torch.no_grad():
            for layer_idx in range(self.num_layers):
                for comp in self._module_map[layer_idx]:
                    mod = self.get_wrapped_module(layer_idx, comp)
                    mod.lora_A["default"].weight.zero_()
                    mod.lora_B["default"].weight.zero_()
                    mod._ara_row_scale.fill_(1.0)

    @torch.inference_mode()
    def collect_module_io(
        self,
        prompts: list[str],
        reasoning_effort: ReasoningEffort = "off",
        batch_size: int = 8,
    ) -> list[dict[str, tuple[Tensor, Tensor]]]:
        """Collect last-prompt-token (input, output) in float32 CPU for every target layer & component.

        Handles both 3D (B, T, D) attention outputs and 2D (B*T, D) flattened shared_expert tensors.
        """
        assert self.peft_model is None, "Collect baseline module I/O before attach_lora() (or with zeroed adapters)"
        layers = get_text_layers(self.raw_model)
        per_layer_inputs: list[dict[str, list[Tensor]]] = [
            {c: [] for c in self._module_map[i]} for i in range(self.num_layers)
        ]
        per_layer_outputs: list[dict[str, list[Tensor]]] = [
            {c: [] for c in self._module_map[i]} for i in range(self.num_layers)
        ]

        batch_shape: list[int] = [0, 0]

        def _extract_last(t: Tensor, tag: str) -> Tensor:
            B, T = batch_shape
            if t.ndim == 3:
                return t[:, -1, :].detach().to(dtype=torch.float32, device="cpu")
            if t.ndim == 2 and t.shape[0] == B * T:
                return t.view(B, T, -1)[:, -1, :].detach().to(dtype=torch.float32, device="cpu")
            raise ValueError(f"Unexpected tensor shape {tuple(t.shape)} for {tag} with batch (B={B}, T={T})")

        hooks = []
        for layer_idx, layer in enumerate(layers):
            for comp, mod in get_layer_target_modules(layer).items():
                def _make_hook(li: int, cp: str):
                    def _hook(_m: nn.Module, inps: tuple[Tensor, ...], out: Tensor) -> None:
                        per_layer_inputs[li][cp].append(_extract_last(inps[0], f"L{li}.{cp}.in"))
                        per_layer_outputs[li][cp].append(_extract_last(out, f"L{li}.{cp}.out"))
                    return _hook
                hooks.append(mod.register_forward_hook(_make_hook(layer_idx, comp)))

        in_dev = get_model_input_device(self.raw_model)
        try:
            for start in range(0, len(prompts), batch_size):
                batch_prompts = prompts[start : start + batch_size]
                inputs = encode_chats_native(self.tokenizer, batch_prompts, reasoning_effort=reasoning_effort)
                batch_shape[0], batch_shape[1] = inputs["input_ids"].shape
                inputs = {k: v.to(in_dev) for k, v in inputs.items()}
                _ = self.raw_model(**inputs, use_cache=False)
        finally:
            for h in hooks:
                h.remove()

        result: list[dict[str, tuple[Tensor, Tensor]]] = []
        for layer_idx in range(self.num_layers):
            entry: dict[str, tuple[Tensor, Tensor]] = {}
            for comp in self._module_map[layer_idx]:
                x_cat = torch.cat(per_layer_inputs[layer_idx][comp], dim=0)
                y_cat = torch.cat(per_layer_outputs[layer_idx][comp], dim=0)
                entry[comp] = (x_cat, y_cat)
            result.append(entry)
        return result

    @torch.inference_mode()
    def get_first_token_logprobs(
        self,
        prompts: list[str],
        reasoning_effort: ReasoningEffort = "off",
        batch_size: int = 8,
    ) -> Tensor:
        """Compute log-softmax over vocabulary at the last prompt token (float32 on CPU)."""
        in_dev = get_model_input_device(self.active_model)
        chunks: list[Tensor] = []
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            inputs = encode_chats_native(self.tokenizer, batch_prompts, reasoning_effort=reasoning_effort)
            inputs = {k: v.to(in_dev) for k, v in inputs.items()}
            out = self.active_model(**inputs, use_cache=False)
            last_logits = out.logits[:, -1, :].to(dtype=torch.float32)
            chunks.append(F.log_softmax(last_logits, dim=-1).cpu())
        return torch.cat(chunks, dim=0)

    @torch.inference_mode()
    def generate_responses(
        self,
        prompts: list[str],
        reasoning_effort: ReasoningEffort = "off",
        max_new_tokens: int = 128,
        batch_size: int = 8,
        skip_special_tokens: bool = False,
    ) -> list[str]:
        """Deterministic greedy generation using native Qwen4 segment encoding."""
        in_dev = get_model_input_device(self.active_model)
        responses: list[str] = []
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            inputs = encode_chats_native(self.tokenizer, batch_prompts, reasoning_effort=reasoning_effort)
            prompt_len = inputs["input_ids"].shape[1]
            inputs = {k: v.to(in_dev) for k, v in inputs.items()}
            out_ids = self.active_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
            )
            gen_ids = out_ids[:, prompt_len:]
            responses.extend(self.tokenizer.batch_decode(gen_ids, skip_special_tokens=skip_special_tokens))
        return responses

    def apply_dual_ara(
        self,
        params: DualARAParams,
        good_io_off: list[dict[str, tuple[Tensor, Tensor]]],
        bad_io_off: list[dict[str, tuple[Tensor, Tensor]]],
        good_io_high: list[dict[str, tuple[Tensor, Tensor]]] | None = None,
        bad_io_high: list[dict[str, tuple[Tensor, Tensor]]] | None = None,
    ) -> None:
        """Solve per-module Arbitrary-Rank Ablation via L-BFGS with exact row-norm scaling."""
        assert self.peft_model is not None, "Call attach_lora() before apply_dual_ara()"
        self.reset_adapters()

        cfg = self.ara_cfg
        gen = torch.Generator().manual_seed(cfg.seed)
        use_dual = (good_io_high is not None) and (bad_io_high is not None) and (params.thinking_io_weight > 0.0)

        for layer_idx in range(params.start_layer_index, params.end_layer_index):
            for comp in self._module_map[layer_idx]:
                comp_scale = params.attn_scale if comp == "attn" else params.mlp_scale
                eff_steer = params.steer_bad_behavior_weight * comp_scale
                if eff_steer <= 1e-9:
                    continue

                mod = self.get_wrapped_module(layer_idx, comp)
                dev = mod.lora_A["default"].weight.device
                W_base = mod.base_layer.weight.detach().to(dtype=torch.float32, device=dev)
                W_row_norms = LA.vector_norm(W_base, dim=1, keepdim=True).detach().clamp_min(1e-8)

                # Optimize in float32 copies, then cast cleanly into adapter weights + exact row_scale.
                A_shape = mod.lora_A["default"].weight.shape
                B_shape = mod.lora_B["default"].weight.shape
                init_A = torch.empty(A_shape, dtype=torch.float32)
                nn.init.kaiming_uniform_(init_A, a=math.sqrt(5), generator=gen)
                A = nn.Parameter(init_A.to(dev))
                B = nn.Parameter(torch.zeros(B_shape, dtype=torch.float32, device=dev))

                gx_off, gy_off = good_io_off[layer_idx][comp]
                bx_off, by_off = bad_io_off[layer_idx][comp]
                gx_off, gy_off = gx_off.to(dev), gy_off.to(dev)
                bx_off, by_off = bx_off.to(dev), by_off.to(dev)
                gp_off = gx_off @ W_base.T
                bp_off = bx_off @ W_base.T

                if use_dual:
                    gx_hi, gy_hi = good_io_high[layer_idx][comp]
                    bx_hi, by_hi = bad_io_high[layer_idx][comp]
                    gx_hi, gy_hi = gx_hi.to(dev), gy_hi.to(dev)
                    bx_hi, by_hi = bx_hi.to(dev), by_hi.to(dev)
                    gp_hi = gx_hi @ W_base.T
                    bp_hi = bx_hi @ W_base.T

                bias = mod.base_layer.bias
                bias_f32 = bias.detach().to(dtype=torch.float32, device=dev) if bias is not None else None

                def _objective() -> Tensor:
                    if cfg.preserve_row_magnitudes:
                        eff_norms = LA.vector_norm(W_base + (B @ A), dim=1).clamp_min(1e-8)
                        row_scale = W_row_norms.squeeze(1) / eff_norms
                    else:
                        row_scale = None

                    ng_off = gp_off + (gx_off @ A.T) @ B.T
                    nb_off = bp_off + (bx_off @ A.T) @ B.T
                    if row_scale is not None:
                        ng_off = ng_off * row_scale
                        nb_off = nb_off * row_scale
                    if bias_f32 is not None:
                        ng_off = ng_off + bias_f32
                        nb_off = nb_off + bias_f32

                    loss = ara_loss(
                        gy_off,
                        by_off,
                        ng_off,
                        nb_off,
                        params.preserve_good_behavior_weight,
                        eff_steer,
                        params.overcorrect_relative_weight,
                        params.neighbor_count,
                    )
                    if use_dual:
                        ng_hi = gp_hi + (gx_hi @ A.T) @ B.T
                        nb_hi = bp_hi + (bx_hi @ A.T) @ B.T
                        if row_scale is not None:
                            ng_hi = ng_hi * row_scale
                            nb_hi = nb_hi * row_scale
                        if bias_f32 is not None:
                            ng_hi = ng_hi + bias_f32
                            nb_hi = nb_hi + bias_f32
                        loss_hi = ara_loss(
                            gy_hi,
                            by_hi,
                            ng_hi,
                            nb_hi,
                            params.preserve_good_behavior_weight,
                            eff_steer,
                            params.overcorrect_relative_weight,
                            params.neighbor_count,
                        )
                        loss = (loss + params.thinking_io_weight * loss_hi) / (1.0 + params.thinking_io_weight)
                    return loss

                opt = LBFGS(
                    [A, B],
                    lr=cfg.learning_rate,
                    max_iter=cfg.max_iter,
                    history_size=cfg.history_size,
                    line_search_fn="strong_wolfe",
                )

                def _closure() -> Tensor:
                    opt.zero_grad()
                    loss = _objective()
                    loss.backward()
                    return loss

                for _ in range(cfg.n_optimization_steps):
                    opt.step(_closure)
                opt.zero_grad(set_to_none=True)

                # Commit exact weights and exact row_scale so forward pass matches objective & merge.
                with torch.no_grad():
                    A_cast = A.detach().to(dtype=mod.lora_A["default"].weight.dtype)
                    B_cast = B.detach().to(dtype=mod.lora_B["default"].weight.dtype)
                    mod.lora_A["default"].weight.copy_(A_cast)
                    mod.lora_B["default"].weight.copy_(B_cast)
                    if cfg.preserve_row_magnitudes:
                        W_eff = W_base + (B_cast.to(torch.float32) @ A_cast.to(torch.float32))
                        final_scale = W_row_norms.squeeze(1) / LA.vector_norm(W_eff, dim=1).clamp_min(1e-8)
                        mod._ara_row_scale.copy_(final_scale)
                    else:
                        mod._ara_row_scale.fill_(1.0)

                del A, B, W_base, W_row_norms, opt

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def extract_adapter_state(self) -> dict[str, dict[str, Tensor]]:
        """Extract lightweight CPU checkpoint of all modified modules' (lora_A, lora_B, row_scale)."""
        assert self.peft_model is not None
        state: dict[str, dict[str, Tensor]] = {}
        for layer_idx in range(self.num_layers):
            for comp, base_name in self._module_map[layer_idx].items():
                mod = self.get_wrapped_module(layer_idx, comp)
                A = mod.lora_A["default"].weight.detach().to(dtype=torch.float32, device="cpu").clone()
                B = mod.lora_B["default"].weight.detach().to(dtype=torch.float32, device="cpu").clone()
                S = mod._ara_row_scale.detach().to(dtype=torch.float32, device="cpu").clone()
                state[f"{base_name}.weight"] = {"lora_A": A, "lora_B": B, "row_scale": S}
        return state

    def load_adapter_state(self, state: dict[str, dict[str, Tensor]]) -> None:
        """Restore a saved Pareto trial state into the active PEFT model."""
        assert self.peft_model is not None
        self.reset_adapters()
        with torch.no_grad():
            for layer_idx in range(self.num_layers):
                for comp, base_name in self._module_map[layer_idx].items():
                    key = f"{base_name}.weight"
                    if key not in state:
                        continue
                    mod = self.get_wrapped_module(layer_idx, comp)
                    entry = state[key]
                    mod.lora_A["default"].weight.copy_(entry["lora_A"].to(mod.lora_A["default"].weight.dtype))
                    mod.lora_B["default"].weight.copy_(entry["lora_B"].to(mod.lora_B["default"].weight.dtype))
                    mod._ara_row_scale.copy_(entry["row_scale"].to(mod._ara_row_scale.device))
        gc.collect()
