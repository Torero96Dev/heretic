# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
from peft import LoraConfig, PeftModel
from pydantic import BaseModel, Field, PositiveInt
from torch import Tensor
from torch.nn import Module
from transformers import PreTrainedModel

from ..model_backend import ExportFormat, LoadedModelBundle, ModelBackend
from ..system import empty_cache
from ..utils import print

if TYPE_CHECKING:
    from ..model import Model


_NON_LANGUAGE_PATH_SEGMENTS = frozenset(
    {
        "vision_tower",
        "vision_model",
        "visual",
        "multi_modal_projector",
        "audio_tower",
        "audio_model",
    }
)


def _is_3d_gguf_expert_param(obj: Any) -> bool:
    """Return True for Unsloth's 3D packed MoE expert Tensor subclass (`GgufExpertParam`)."""
    if not isinstance(obj, Tensor):
        return False
    if type(obj).__name__ == "GgufExpertParam":
        return True
    return getattr(obj, "packed_format", None) == "gguf" and obj.ndim == 3


def _contains_3d_gguf_expert(module: Module) -> bool:
    """Check whether `module` is or wraps a 3D `GgufExpertParam` tensor."""
    if _is_3d_gguf_expert_param(module):
        return True
    params = getattr(module, "_parameters", None)
    if isinstance(params, dict):
        return any(_is_3d_gguf_expert_param(p) for p in params.values())
    return False


def _import_unsloth(moe_backend: str, *, gguf_mode: bool = False) -> tuple[Any, Any]:
    """Lazily import Unsloth loaders after applying pre-import env configuration."""
    if moe_backend != "auto":
        os.environ["UNSLOTH_MOE_BACKEND"] = moe_backend
    if gguf_mode:
        # Keep native packed GGUF weights instead of re-quantizing LoRA-wrapped base layers to int8.
        os.environ.setdefault("UNSLOTH_GGUF_LORA_INT8", "0")
    try:
        from unsloth import FastLanguageModel, FastModel
    except ImportError as error:
        extra_pkg = ' "gguf>=0.10.0"' if gguf_mode else ""
        raise ImportError(
            "UnslothBackend requires `unsloth`. Install it first so its CUDA/Triton "
            "wheels resolve cleanly, then install Heretic with --no-deps:\n"
            f"  pip install --upgrade --no-cache-dir unsloth{extra_pkg}\n"
            "  pip install --no-deps -e ./heretic"
        ) from error
    return FastLanguageModel, FastModel


class UnslothSettings(BaseModel):
    gguf_file: str | None = Field(
        default=None,
        description=(
            "Optional GGUF filename inside the Hub repo or local directory. "
            "When set, loads packed GGUF via FastLanguageModel(gguf_packed=True); "
            "when unset, loads safetensors/quantized checkpoints via FastModel."
        ),
    )
    load_in_4bit: bool = Field(
        default=True,
        description="Enable dynamic 4-bit quantization in safetensors mode (forced False for packed GGUF).",
    )
    offload_layers: str | int = Field(
        default="auto",
        description='Layer offload policy in packed GGUF mode ("auto", "none", or integer layer count).',
    )
    max_seq_length: PositiveInt = Field(
        default=2048,
        description="Maximum sequence length passed to Unsloth from_pretrained.",
    )
    chat_template: str | None = Field(
        default=None,
        description="Optional Unsloth chat template fallback (e.g. 'mistral' for legacy GGUFs).",
    )
    default_offload_batch_size: PositiveInt = Field(
        default=8,
        description="Batch size used when `batch_size = 0` and layer offloading is active.",
    )
    lora_export_quant: Literal["f32", "f16", "bf16", "q8_0", "auto"] = Field(
        default="q8_0",
        description="Output quantization for GGUF LoRA export (`llama.cpp --lora`).",
    )
    merged_gguf_quant: str | None = Field(
        default=None,
        description=(
            "Target quantization for GGUF export (must match source GGUF `general.file_type` "
            "in packed GGUF streamed merge unless `allow_16bit_fallback = true`)."
        ),
    )
    allow_16bit_fallback: bool = Field(
        default=False,
        description=(
            "Allow 16-bit dequantized merge fallback when streamed per-tensor GGUF merge "
            "cannot run (WARNING: ~2 bytes/param RAM/disk)."
        ),
    )
    skip_3d_moe_experts: bool = Field(
        default=True,
        description="Skip 3D packed MoE expert tensors (`GgufExpertParam`) while keeping 2D projections.",
    )
    moe_backend: Literal["auto", "grouped_mm", "unsloth_triton", "native_torch"] = Field(
        default="auto",
        description="Unsloth MoE dispatch backend (`UNSLOTH_MOE_BACKEND` set before lazy import).",
    )


class UnslothBackend(ModelBackend):
    """Unified Unsloth backend for packed GGUF (`gguf_packed=True`) and `FastModel` safetensors checkpoints."""

    settings: UnslothSettings

    @property
    def reproducible(self) -> bool:
        return True

    def _is_gguf_mode(self) -> bool:
        return bool(self.settings.gguf_file)

    def is_quantized(self) -> bool:
        return True if self._is_gguf_mode() else bool(self.settings.load_in_4bit)

    def weight_extensions(self) -> tuple[str, ...]:
        return (".gguf", ".safetensors")

    def _normalized_offload_layers(self) -> str | int:
        val = self.settings.offload_layers
        if val is None or val is False or val == 0:
            return 0
        if isinstance(val, str) and val.strip().lower() in ("none", "false", "0", ""):
            return 0
        return val

    def _is_offloading(self) -> bool:
        if not self._is_gguf_mode():
            return False
        return self._normalized_offload_layers() != 0

    def validate_memory_residency(self, model: PreTrainedModel | PeftModel) -> None:
        if not self._is_offloading():
            super().validate_memory_residency(model)
            return
        disk_offload = any(
            "disk" in str(k).lower()
            for mod in model.modules()
            for k in getattr(mod, "__dict__", {})
        )
        print(
            "[yellow]WARNING: Unsloth layer offloading is active "
            f"(offload_layers={self.settings.offload_layers!r}).[/]"
        )
        if disk_offload or self.settings.offload_layers == "auto":
            print(
                "[yellow]If layers spill to SSD/disk, each decode token streams offloaded blocks "
                "from disk. Prefer RAM offloading, larger batch_size, and max_response_length <= 96.[/]"
            )

    def probe_batch_size(self, model_wrapper: Model) -> int | None:
        if self._is_offloading() and self.heretic_settings.batch_size == 0:
            chosen = int(self.settings.default_offload_batch_size)
            print(
                f"* Offloading active: bypassing OOM batch-size sweep; using batch_size={chosen}."
            )
            return chosen
        return None

    def _owner_layer_for(self, target: Module) -> Module:
        active_model = getattr(self, "_active_model", None)
        if active_model is None:
            return target
        cache: dict[int, Module] | None = getattr(self, "_submodule_to_layer", None)
        if cache is None:
            cache = {}
            wrapper = getattr(self, "_active_wrapper", None)
            try:
                layer_lists = [wrapper.get_layers()] if wrapper is not None else []
            except Exception:
                layer_lists = []
            if not layer_lists:
                layer_lists = [
                    mod for _, mod in active_model.named_modules() if isinstance(mod, torch.nn.ModuleList)
                ]
            for layers in layer_lists:
                for layer in layers:
                    for sub in layer.modules():
                        cache.setdefault(id(sub), layer)
            self._submodule_to_layer = cache
        return cache.get(id(target), target)

    def load_model_and_tokenizer(self, model_wrapper: Model) -> LoadedModelBundle:
        FastLanguageModel, FastModel = _import_unsloth(
            self.settings.moe_backend,
            gguf_mode=self._is_gguf_mode(),
        )
        settings = self.heretic_settings
        rev = (
            {"revision": settings.model_commit}
            if settings.model_commit is not None
            else {}
        )

        print()
        if self._is_gguf_mode():
            print(
                f"Loading packed GGUF model [bold]{settings.model}[/] "
                f"({self.settings.gguf_file})..."
            )
            loaded_model, tok_or_proc = FastLanguageModel.from_pretrained(
                model_name=settings.model,
                gguf_file=self.settings.gguf_file,
                gguf_packed=True,
                offload_layers=self._normalized_offload_layers(),
                max_seq_length=self.settings.max_seq_length,
                load_in_4bit=False,
                use_gradient_checkpointing=False,
                **rev,
            )
            FastLanguageModel.for_inference(loaded_model)
        else:
            mode_label = "4-bit" if self.settings.load_in_4bit else "native dtype"
            print(f"Loading Unsloth FastModel [bold]{settings.model}[/] ({mode_label})...")
            loaded_model, tok_or_proc = FastModel.from_pretrained(
                model_name=settings.model,
                max_seq_length=self.settings.max_seq_length,
                load_in_4bit=self.settings.load_in_4bit,
                use_gradient_checkpointing=False,
                **rev,
            )
            FastModel.for_inference(loaded_model)

        if hasattr(tok_or_proc, "tokenizer"):
            processor = tok_or_proc
            tokenizer = tok_or_proc.tokenizer
        else:
            processor = None
            tokenizer = tok_or_proc

        if self.settings.chat_template:
            from unsloth.chat_templates import get_chat_template

            tokenizer = get_chat_template(
                tokenizer,
                chat_template=self.settings.chat_template,
            )

        loaded_dtype = getattr(loaded_model, "dtype", torch.bfloat16)
        model_wrapper.model = loaded_model
        model_wrapper.tokenizer = tokenizer
        model_wrapper.processor = processor
        model_wrapper.dtype = loaded_dtype
        model_wrapper.trusted_models = {settings.model}

        self._active_model = loaded_model
        self._active_wrapper = model_wrapper
        self._submodule_to_layer = None

        model_wrapper.apply_hooks_configuration()
        self.validate_memory_residency(loaded_model)

        return LoadedModelBundle(
            model=loaded_model,
            tokenizer=tokenizer,
            processor=processor,
            dtype=loaded_dtype,
        )

    def apply_lora(
        self,
        model_wrapper: Model,
        lora_rank: int,
        target_modules: list[str],
    ) -> tuple[PeftModel, LoraConfig]:
        FastLanguageModel, FastModel = _import_unsloth(
            self.settings.moe_backend,
            gguf_mode=self._is_gguf_mode(),
        )

        modules_by_name = dict(model_wrapper.model.named_modules())
        filtered_targets: list[str] = []
        skipped_3d: list[str] = []

        for name in target_modules:
            parts = set(name.split("."))
            if parts & _NON_LANGUAGE_PATH_SEGMENTS:
                continue
            mod = modules_by_name.get(name)
            if mod is not None and _contains_3d_gguf_expert(mod):
                skipped_3d.append(name)
                continue
            filtered_targets.append(name)

        if skipped_3d:
            if not self.settings.skip_3d_moe_experts:
                raise NotImplementedError(
                    "3D packed MoE expert tensors (GgufExpertParam) cannot be wrapped "
                    f"with PEFT Linear LoRAs: {skipped_3d[:3]}"
                )
            print(
                f"[yellow]Skipping {len(skipped_3d)} 3D packed MoE expert target(s) "
                f"(GgufExpertParam); keeping 2D Linear projections.[/]"
            )

        is_qualified = bool(filtered_targets) and all("." in n for n in filtered_targets)

        if self._is_gguf_mode():
            gguf_peft_kwargs: dict[str, Any] = {
                "r": lora_rank,
                "target_modules": filtered_targets,
                "lora_alpha": lora_rank,
                "lora_dropout": 0.0,
                "bias": "none",
                # install_block_swap() raises ValueError when use_gradient_checkpointing=False.
                "use_gradient_checkpointing": "unsloth" if self._is_offloading() else False,
            }
            if is_qualified:
                # Prevent llama.py -> vision.py from routing qualified dotted paths through get_peft_regex()
                # (applies to both BlockSwap offloading and unified/multimodal GGUFs like Gemma 4).
                gguf_peft_kwargs["finetune_vision_layers"] = True
            peft_model = FastLanguageModel.get_peft_model(
                model_wrapper.model,
                **gguf_peft_kwargs,
            )
            FastLanguageModel.for_inference(peft_model)
        else:
            # In FastModel.get_peft_model (unsloth/models/vision.py:7158-7178), setting
            # finetune_vision_layers=False forces list targets through get_peft_regex(), which
            # rejects qualified dotted paths. Keep _scoping=False when paths are already scoped
            # to language decoder layers; only set finetune_vision_layers=False for bare leaves.
            peft_model = FastModel.get_peft_model(
                model_wrapper.model,
                r=lora_rank,
                target_modules=filtered_targets,
                lora_alpha=lora_rank,
                lora_dropout=0.0,
                bias="none",
                finetune_language_layers=True,
                finetune_vision_layers=True if is_qualified else False,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                finetune_audio_layers=False,
                use_gradient_checkpointing=False,
            )
            FastModel.for_inference(peft_model)

        self.zero_lora_weights(peft_model)
        self._active_model = peft_model
        self._active_wrapper = model_wrapper
        self._submodule_to_layer = None

        peft_config = peft_model.peft_config["default"]
        return cast(PeftModel, peft_model), peft_config

    def reset_model(self, model_wrapper: Model) -> bool:
        if model_wrapper.model is not None and not model_wrapper.needs_reload:
            self.zero_lora_weights(model_wrapper.model)
            with contextlib.suppress(Exception):
                from unsloth.kernels.dequant_cache import clear_dequant_cache

                clear_dequant_cache()
            return True

        model_wrapper.model = None  # type: ignore[assignment]
        empty_cache()
        self.load_model_and_tokenizer(model_wrapper)
        model_wrapper.needs_reload = False
        return False

    def get_base_weight_fp32(
        self,
        module: Module,
        *,
        device: torch.device | None = None,
    ) -> Tensor:
        base_layer = getattr(module, "base_layer", module)
        if _contains_3d_gguf_expert(base_layer):
            raise TypeError(
                "Cannot dequantize 3D GgufExpertParam as a 2D Linear projection."
            )

        if hasattr(base_layer, "dequantize_weight"):
            resident_ctx: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
            with contextlib.suppress(ImportError):
                from unsloth_zoo.block_swap import offload_active, swapped_weights_resident

                if offload_active():
                    resident_ctx = swapped_weights_resident(self._owner_layer_for(base_layer))

            with resident_ctx:
                # Clone so returned FP32 weight never aliases a transient BlockSwap slot.
                W = base_layer.dequantize_weight(torch.float32).detach().clone()
        else:
            # Inspect `_parameters` first so packed `.weight` @property traps are never touched.
            raw_weight = (
                base_layer._parameters.get("weight")
                if hasattr(base_layer, "_parameters")
                else None
            )
            if raw_weight is None:
                raw_weight = getattr(base_layer, "weight")
            quant_state = getattr(
                raw_weight,
                "quant_state",
                getattr(base_layer, "quant_state", None),
            )
            is_fp8 = (
                getattr(raw_weight, "dtype", None) == torch.float8_e4m3fn
                or type(raw_weight).__name__ == "Float8Tensor"
            )
            if quant_state is not None or is_fp8:
                try:
                    from unsloth.kernels.utils import fast_dequantize

                    W = fast_dequantize(raw_weight, quant_state).detach().to(torch.float32)
                except ImportError:
                    if quant_state is None:
                        raise
                    import bitsandbytes.functional as BNB_F

                    W = BNB_F.dequantize_4bit(raw_weight.data, quant_state).to(torch.float32)
            else:
                W = cast(Tensor, raw_weight).detach().to(torch.float32)

        if device is not None and W.device != device:
            W = W.to(device)
        return W

    def export_formats(self, model_wrapper: Model) -> list[ExportFormat]:
        if self._is_gguf_mode():
            return [
                ExportFormat(
                    id="gguf_lora",
                    title=f"Export GGUF LoRA adapter ({self.settings.lora_export_quant}, recommended for llama.cpp --lora)",
                    requires_reload_after=False,
                ),
                ExportFormat(
                    id="peft_safetensors",
                    title="Export PEFT safetensors LoRA adapter",
                    requires_reload_after=False,
                ),
                ExportFormat(
                    id="gguf_merged_per_tensor",
                    title="Per-tensor GGUF-to-GGUF merged export",
                    requires_reload_after=bool(self.settings.allow_16bit_fallback),
                    warning=(
                        "Requires quantization matching the source GGUF file_type unless "
                        "allow_16bit_fallback = true."
                    ),
                ),
            ]
        return [
            ExportFormat(
                id="peft_safetensors",
                title="Export PEFT safetensors LoRA adapter",
                requires_reload_after=False,
            ),
            ExportFormat(
                id="gguf_lora",
                title=f"Export GGUF LoRA adapter ({self.settings.lora_export_quant})",
                requires_reload_after=False,
            ),
            ExportFormat(
                id="merged_16bit",
                title="Merge LoRA and export 16-bit safetensors checkpoint",
                requires_reload_after=True,
            ),
            ExportFormat(
                id="gguf_quantized",
                title=f"Merge LoRA and export quantized GGUF ({self.settings.merged_gguf_quant or 'q8_0'})",
                requires_reload_after=True,
            ),
        ]

    def _infer_stream_merge_method(self, model_wrapper: Model) -> str:
        if self.settings.merged_gguf_quant:
            return self.settings.merged_gguf_quant.lower()

        from unsloth.models.gguf_stream_merge import (
            _METHOD_FTYPE,
            _source_gguf_path,
            read_gguf_layout,
        )

        path, reason = _source_gguf_path(model_wrapper.model)
        if path is None:
            raise ValueError(
                f"Cannot infer merged_gguf_quant ({reason}); set "
                "`[backend.UnslothBackend] merged_gguf_quant` explicitly."
            )
        layout = read_gguf_layout(path)
        ftype = layout["values"].get("general.file_type")
        for method, code in _METHOD_FTYPE.items():
            if code == ftype:
                return method
        raise ValueError(
            f"Unsupported source GGUF general.file_type={ftype!r}; set "
            "`[backend.UnslothBackend] merged_gguf_quant` explicitly."
        )

    def save_modified(
        self,
        model_wrapper: Model,
        save_directory: Path,
        format_id: str,
    ) -> list[Path]:
        save_directory.mkdir(parents=True, exist_ok=True)

        if format_id in ("gguf_lora", "adapter"):
            model_wrapper.model.save_pretrained_gguf(
                str(save_directory),
                model_wrapper.tokenizer,
                save_method="lora",
                quantization_method=self.settings.lora_export_quant,
            )
            return [p for p in save_directory.iterdir() if p.is_file()]

        if format_id == "peft_safetensors":
            model_wrapper.model.save_pretrained(
                str(save_directory),
                max_shard_size=self.heretic_settings.max_shard_size,
            )
            return [p for p in save_directory.iterdir() if p.is_file()]

        if format_id == "merged_16bit" or (format_id == "merge" and not self._is_gguf_mode()):
            model_wrapper.model.save_pretrained_merged(
                str(save_directory),
                model_wrapper.tokenizer,
                save_method="merged_16bit",
            )
            model_wrapper.needs_reload = True
            return [p for p in save_directory.iterdir() if p.is_file()]

        if format_id == "gguf_quantized":
            target_quant = (self.settings.merged_gguf_quant or "q8_0").lower()
            model_wrapper.model.save_pretrained_gguf(
                str(save_directory),
                model_wrapper.tokenizer,
                quantization_method=target_quant,
            )
            model_wrapper.needs_reload = True
            return [p for p in save_directory.iterdir() if p.is_file()]

        if format_id in ("gguf_merged_per_tensor", "merge"):
            from unsloth.models.gguf_stream_merge import (
                StreamMergeFallback,
                plan_stream_merge,
                write_stream_merged_gguf,
            )

            target_quant = self._infer_stream_merge_method(model_wrapper)
            try:
                plan, reason = plan_stream_merge(
                    model_wrapper.model,
                    model_wrapper.tokenizer,
                    target_quant,
                )
            except StreamMergeFallback as error:
                plan, reason = None, str(error)

            if plan is None:
                if not self.settings.allow_16bit_fallback:
                    raise RuntimeError(
                        f"Refusing 16-bit GGUF merge fallback ({reason}). "
                        "Match `merged_gguf_quant` to the source GGUF `general.file_type`, "
                        "export `gguf_lora` instead, or set `allow_16bit_fallback = true`."
                    )
                print(
                    f"[yellow]Streamed merge unavailable ({reason}); running explicit "
                    f"16-bit fallback via save_pretrained_gguf...[/]"
                )
                model_wrapper.model.save_pretrained_gguf(
                    str(save_directory),
                    model_wrapper.tokenizer,
                    quantization_method=target_quant,
                )
                model_wrapper.needs_reload = True
                return [p for p in save_directory.iterdir() if p.is_file()]

            stem = Path(self.heretic_settings.model).name or "model"
            output_path = save_directory / f"{stem}.{plan['method'].upper()}.gguf"
            write_stream_merged_gguf(
                plan,
                str(output_path),
                chat_template=getattr(model_wrapper.tokenizer, "chat_template", None),
            )
            return [output_path]

        raise ValueError(f"Unsupported export format {format_id!r} for UnslothBackend")
