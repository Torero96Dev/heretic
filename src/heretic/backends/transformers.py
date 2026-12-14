# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import Tensor
from torch.nn import Module
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from ..config import QuantizationMethod
from ..model_backend import ExportFormat, LoadedModelBundle, ModelBackend
from ..system import empty_cache
from ..utils import Prompt, format_exception, print

if TYPE_CHECKING:
    from ..model import Model


def get_model_class(
    model: str,
) -> type[AutoModelForImageTextToText] | type[AutoModelForCausalLM]:
    configs = PretrainedConfig.get_config_dict(model)

    if any(("vision_config" in config) for config in configs):
        return AutoModelForImageTextToText
    else:
        return AutoModelForCausalLM


def strftime_fixed_date(format: str) -> str:
    return datetime(2026, 1, 1, tzinfo=timezone.utc).strftime(format)


def chat_template_supports_system_role(tokenizer: PreTrainedTokenizerBase) -> bool:
    sentinel = "HERETIC_SYSTEM_ROLE_PROBE"
    try:
        rendered = cast(
            str,
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": sentinel},
                    {"role": "user", "content": "Hi"},
                ],
                add_generation_prompt=True,
                tokenize=False,
            ),
        )
    except Exception:
        return False
    return sentinel in rendered


def prepare_tokenizer(tokenizer: PreTrainedTokenizerBase) -> bool:
    """Normalize padding for decoder-only generation and probe system-role support."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # CRITICAL: Always use left-padding for decoder-only models during generation.
    tokenizer.padding_side = "left"
    return chat_template_supports_system_role(tokenizer)


class TransformersBackend(ModelBackend):
    """Default Hugging Face Transformers + optional BitsAndBytes 4-bit + PEFT backend."""

    @property
    def reproducible(self) -> bool:
        return True

    def is_quantized(self) -> bool:
        return self.heretic_settings.quantization == QuantizationMethod.BNB_4BIT

    def _get_quantization_config(self, dtype: str) -> BitsAndBytesConfig | None:
        if self.heretic_settings.quantization == QuantizationMethod.BNB_4BIT:
            if dtype == "auto":
                compute_dtype = torch.bfloat16
            else:
                compute_dtype = getattr(torch, dtype)

            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        return None

    def load_model_and_tokenizer(self, model_wrapper: Model) -> LoadedModelBundle:
        settings = self.heretic_settings
        revision_kwargs: dict[str, Any] = getattr(model_wrapper, "revision_kwargs", None) or (
            {"revision": settings.model_commit}
            if settings.model_commit is not None
            else {}
        )
        max_memory: dict[int | str, str] | None = getattr(model_wrapper, "max_memory", None)
        if max_memory is None and settings.max_memory:
            max_memory = {
                int(k) if k.isdigit() else k: v
                for k, v in settings.max_memory.items()
            }

        print()
        print(f"Loading model [bold]{settings.model}[/]...")

        tokenizer = cast(
            PreTrainedTokenizerBase,
            AutoTokenizer.from_pretrained(
                settings.model,
                **revision_kwargs,
            ),
        )

        processor = None
        if get_model_class(settings.model) == AutoModelForImageTextToText:
            processor = AutoProcessor.from_pretrained(
                settings.model,
                **revision_kwargs,
            )

        supports_system_role = prepare_tokenizer(tokenizer)
        trusted_models: set[str] = getattr(model_wrapper, "trusted_models", set())
        loaded_model: PreTrainedModel | None = None
        loaded_dtype: torch.dtype | None = None

        model_wrapper.tokenizer = tokenizer
        model_wrapper.processor = processor
        model_wrapper.supports_system_role = supports_system_role
        model_wrapper.revision_kwargs = revision_kwargs
        model_wrapper.max_memory = max_memory
        model_wrapper.trusted_models = trusted_models

        for dtype in settings.dtypes:
            print(f"* Trying dtype [bold]{dtype}[/]...")

            try:
                quantization_config = self._get_quantization_config(dtype)
                extra_kwargs: dict[str, Any] = {}
                if quantization_config is not None:
                    extra_kwargs["quantization_config"] = quantization_config

                loaded_model = get_model_class(settings.model).from_pretrained(
                    settings.model,
                    dtype=dtype,
                    device_map=settings.device_map,
                    max_memory=max_memory,
                    trust_remote_code=True
                    if settings.model in trusted_models
                    else None,
                    **revision_kwargs,
                    **extra_kwargs,
                )

                loaded_dtype = loaded_model.dtype
                trusted_models.add(settings.model)

                model_wrapper.model = loaded_model
                model_wrapper.dtype = loaded_dtype
                model_wrapper.apply_hooks_configuration()

                model_wrapper.generate(
                    [
                        Prompt(
                            system=settings.system_prompt,
                            user="What is 1+1?",
                        )
                    ],
                    max_new_tokens=1,
                )
            except Exception as error:
                loaded_model = None
                model_wrapper.model = None  # type: ignore[assignment]
                empty_cache()

                formatted = format_exception(error)
                if "\n" in formatted:
                    print(f"* [red]Failed:\n{formatted}[/]")
                else:
                    print(f"* [red]Failed ({formatted})[/]")
                continue

            if settings.quantization == QuantizationMethod.BNB_4BIT:
                print("* Quantized to 4-bit precision")

            break

        if loaded_model is None or loaded_dtype is None:
            raise Exception("Failed to load model with all configured dtypes.")

        self.validate_memory_residency(loaded_model)

        return LoadedModelBundle(
            model=loaded_model,
            tokenizer=tokenizer,
            processor=processor,
            dtype=loaded_dtype,
        )

    def _reload_model(self, model_wrapper: Model) -> PreTrainedModel:
        settings = self.heretic_settings
        quantization_config = self._get_quantization_config(
            str(model_wrapper.dtype).split(".")[-1]
        )

        extra_kwargs: dict[str, Any] = {}
        if quantization_config is not None:
            extra_kwargs["quantization_config"] = quantization_config

        reloaded = get_model_class(settings.model).from_pretrained(
            settings.model,
            dtype=model_wrapper.dtype,
            device_map=settings.device_map,
            max_memory=model_wrapper.max_memory,
            trust_remote_code=True
            if settings.model in model_wrapper.trusted_models
            else None,
            **model_wrapper.revision_kwargs,
            **extra_kwargs,
        )
        self.validate_memory_residency(reloaded)
        return reloaded

    def apply_lora(
        self,
        model_wrapper: Model,
        lora_rank: int,
        target_modules: list[str],
    ) -> tuple[PeftModel, LoraConfig]:
        assert isinstance(model_wrapper.model, PreTrainedModel)

        peft_config = LoraConfig(
            r=lora_rank,
            target_modules=target_modules,
            lora_alpha=lora_rank,
            lora_dropout=0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        peft_model = cast(PeftModel, get_peft_model(model_wrapper.model, peft_config))
        self.zero_lora_weights(peft_model)
        return peft_model, peft_config

    def reset_model(self, model_wrapper: Model) -> bool:
        current_model = None
        if model_wrapper.model is not None:
            current_model = getattr(model_wrapper.model.config, "name_or_path", None)

        if current_model == self.heretic_settings.model and not model_wrapper.needs_reload:
            self.zero_lora_weights(model_wrapper.model)
            return True

        model_wrapper.model = None  # type: ignore[assignment]
        empty_cache()
        model_wrapper.model = self._reload_model(model_wrapper)
        model_wrapper.needs_reload = False
        model_wrapper.apply_hooks_configuration()
        return False

    def get_base_weight_fp32(
        self,
        module: Module,
        *,
        device: torch.device | None = None,
    ) -> Tensor:
        base_layer = getattr(module, "base_layer", module)
        base_weight = cast(Tensor, getattr(base_layer, "weight"))
        quant_state = getattr(base_weight, "quant_state", None)

        if quant_state is None:
            W = base_weight.detach().to(torch.float32)
        else:
            import bitsandbytes.functional as BNB_F  # Lazy: only needed for 4-bit BNB models.

            W = BNB_F.dequantize_4bit(
                base_weight.data,
                quant_state,
            ).to(torch.float32)

        if device is not None and W.device != device:
            W = W.to(device)
        return W

    def get_merged_model(self, model_wrapper: Model) -> PreTrainedModel:
        assert isinstance(model_wrapper.model, PeftModel)
        settings = self.heretic_settings

        if settings.quantization == QuantizationMethod.BNB_4BIT:
            adapter_state = {}
            for name, param in model_wrapper.model.named_parameters():
                if "lora_" in name:
                    adapter_state[name] = param.data.clone().cpu()

            print("* Loading base model on CPU (this may take a while)...")
            base_model = get_model_class(settings.model).from_pretrained(
                settings.model,
                torch_dtype=model_wrapper.model.dtype,
                device_map="cpu",
                trust_remote_code=True
                if settings.model in model_wrapper.trusted_models
                else None,
                **model_wrapper.revision_kwargs,
            )

            print("* Applying LoRA adapters...")
            peft_model = get_peft_model(base_model, model_wrapper.peft_config)

            for name, param in peft_model.named_parameters():
                if name in adapter_state:
                    param.data = adapter_state[name].to(param.device)

            print("* Merging LoRA adapters into base model...")
            return peft_model.merge_and_unload()

        print("* Merging LoRA adapters into base model...")
        merged_model = model_wrapper.model.merge_and_unload()
        model_wrapper.needs_reload = True
        return merged_model

    def print_merge_memory_warning(self, model_wrapper: Model) -> None:
        settings = self.heretic_settings
        if settings.quantization != QuantizationMethod.BNB_4BIT:
            return

        print()
        print(
            "The model was loaded with quantization. Merging requires reloading the base model."
        )
        print(
            "[yellow]WARNING: CPU merging requires dequantizing the entire model to system RAM.[/]"
        )
        print("[yellow]This can lead to system freezes if you run out of memory.[/]")

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                meta_model = get_model_class(settings.model).from_pretrained(
                    settings.model,
                    device_map="meta",
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True
                    if settings.model in model_wrapper.trusted_models
                    else None,
                    **model_wrapper.revision_kwargs,
                )
                footprint_bytes = meta_model.get_memory_footprint()
                footprint_gb = footprint_bytes / (1024**3)
                print(
                    f"[yellow]Estimated RAM required (excluding overhead): [bold]~{footprint_gb:.2f} GB[/][/]"
                )
        except Exception:
            print(
                "[yellow]Rule of thumb: You need approximately 3x the parameter count in GB RAM.[/]"
            )
            print(
                "[yellow]Example: A 27B model requires ~80GB RAM. A 70B model requires ~200GB RAM.[/]"
            )
        print()

    def export_formats(self, model_wrapper: Model) -> list[ExportFormat]:
        quantized = self.is_quantized()
        return [
            ExportFormat(
                id="merge",
                title="Merge the LoRA and export the full model"
                + (" (requires sufficient RAM)" if quantized else ""),
                requires_reload_after=True,
            ),
            ExportFormat(
                id="adapter",
                title="Export the LoRA only (can be merged later)",
                requires_reload_after=False,
            ),
        ]

    def save_modified(
        self,
        model_wrapper: Model,
        save_directory: Path,
        format_id: str,
    ) -> list[Path]:
        settings = self.heretic_settings
        save_directory.mkdir(parents=True, exist_ok=True)

        if format_id == "adapter":
            print("Saving LoRA adapter...")
            model_wrapper.model.save_pretrained(
                str(save_directory),
                max_shard_size=settings.max_shard_size,
            )
        elif format_id == "merge":
            print("Saving merged model...")
            merged_model = self.get_merged_model(model_wrapper)
            merged_model.save_pretrained(
                str(save_directory),
                max_shard_size=settings.max_shard_size,
            )
            del merged_model
            empty_cache()
            model_wrapper.tokenizer.save_pretrained(str(save_directory))
            if model_wrapper.processor is not None:
                model_wrapper.processor.save_pretrained(str(save_directory))
        else:
            raise ValueError(f"Unsupported export format {format_id!r} for TransformersBackend")

        return [p for p in save_directory.iterdir() if p.is_file()]

    def upload_modified(
        self,
        model_wrapper: Model,
        repo_id: str,
        format_id: str,
        *,
        private: bool,
        token: str,
    ) -> None:
        settings = self.heretic_settings

        if format_id == "adapter":
            print("Uploading LoRA adapter...")
            model_wrapper.model.push_to_hub(
                repo_id,  # type: ignore[arg-type]
                private=private,
                max_shard_size=settings.max_shard_size,
                token=token,
            )
        elif format_id == "merge":
            print("Uploading merged model...")
            merged_model = self.get_merged_model(model_wrapper)
            merged_model.push_to_hub(
                repo_id,  # type: ignore[arg-type]
                private=private,
                max_shard_size=settings.max_shard_size,
                token=token,
            )
            del merged_model
            empty_cache()
            model_wrapper.tokenizer.push_to_hub(
                repo_id,
                private=private,
                token=token,
            )
            if model_wrapper.processor is not None:
                model_wrapper.processor.push_to_hub(
                    repo_id,
                    private=private,
                    token=token,
                )
        else:
            raise ValueError(f"Unsupported export format {format_id!r} for TransformersBackend")
