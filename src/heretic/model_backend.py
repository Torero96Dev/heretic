# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from peft import LoraConfig, PeftModel
from torch import Tensor
from torch.nn import Module
from transformers import PreTrainedModel, PreTrainedTokenizerBase, ProcessorMixin

from .config import Settings as HereticSettings
from .plugin import Plugin, load_plugin

if TYPE_CHECKING:
    from .config import ModelBackendConfig
    from .model import Model


DEFAULT_MODEL_BACKEND_PLUGIN = "heretic.backends.transformers.TransformersBackend"


def check_model_resident(model: PreTrainedModel | PeftModel) -> None:
    """
    Ensure that all of the model's weights are resident in memory.
    """
    offloaded = [name for name, param in model.named_parameters() if param.is_meta]

    if not offloaded:
        return

    raise Exception(
        "The model does not fit into the available device memory: "
        f"{len(offloaded)} weights (such as {', '.join(offloaded[:3])}) had to "
        "be offloaded to CPU or disk. Heretic cannot process offloaded models "
        "because it requires direct, persistent access to all weights, whereas "
        "offloaded weights only exist temporarily during forward passes.\n"
        "Possible remedies:\n"
        "* Free up memory, e.g. by closing other applications.\n"
        "* Change the device map (device_map/max_memory settings) so that all "
        "weights fit into device memory.\n"
        '* Enable 4-bit quantization (quantization = "bnb_4bit").'
    )


@dataclass
class LoadedModelBundle:
    model: PreTrainedModel | PeftModel
    tokenizer: PreTrainedTokenizerBase
    processor: ProcessorMixin | None
    dtype: torch.dtype


@dataclass(frozen=True)
class ExportFormat:
    id: str
    title: str
    requires_reload_after: bool
    warning: str | None = None


class ModelBackend(Plugin, ABC):
    """
    Abstract base class for model loading, quantization, LoRA injection, and export backends.

    Subclasses inherit `Plugin.__init__(self, *, heretic_settings, settings)` and must not
    define `__init__`.
    """

    @abstractmethod
    def load_model_and_tokenizer(self, model_wrapper: Model) -> LoadedModelBundle:
        """Load the model, tokenizer, and optional processor into `model_wrapper`."""

    def validate_memory_residency(self, model: PreTrainedModel | PeftModel) -> None:
        """Validate that the loaded model's memory residency is compatible with this backend."""
        check_model_resident(model)

    def probe_batch_size(self, model_wrapper: Model) -> int | None:
        """
        Optionally override automatic batch-size probing when `settings.batch_size == 0`.

        Return an integer batch size to skip the OOM sweep, or `None` to run the standard sweep.
        """
        return None

    @abstractmethod
    def apply_lora(
        self,
        model_wrapper: Model,
        lora_rank: int,
        target_modules: list[str],
    ) -> tuple[PeftModel, LoraConfig]:
        """Attach zero-initialized LoRA adapters to `target_modules`."""

    def zero_lora_weights(self, model: PreTrainedModel | PeftModel) -> None:
        """Reset all LoRA A and B adapter weights to zero in-place."""
        with torch.no_grad():
            for name, module in model.named_modules():
                if ("lora_A" in name or "lora_B" in name) and hasattr(module, "weight"):
                    weight = cast(Tensor, module.weight)
                    torch.nn.init.zeros_(weight)

    @abstractmethod
    def reset_model(self, model_wrapper: Model) -> bool:
        """Reset adapters or reload the base model; return True if fast-path reset was used."""

    @abstractmethod
    def get_base_weight_fp32(
        self,
        module: Module,
        *,
        device: torch.device | None = None,
    ) -> Tensor:
        """Return a float32 copy/view of `module`'s base weight matrix without touching `.weight` blindly."""

    def get_base_bias_fp32(
        self,
        module: Module,
        *,
        device: torch.device | None = None,
    ) -> Tensor | None:
        """Return a detached float32 base bias tensor if present."""
        base_layer = getattr(module, "base_layer", module)
        bias = cast(Tensor | None, getattr(base_layer, "bias", None))
        if bias is None:
            return None
        out = bias.detach().to(dtype=torch.float32)
        if device is not None and out.device != device:
            out = out.to(device)
        return out

    def get_lora_weights(self, module: Module) -> tuple[Tensor, Tensor]:
        """Return `(lora_A.weight, lora_B.weight)` for the active default adapter."""
        lora_A = cast(Any, module).lora_A["default"].weight
        lora_B = cast(Any, module).lora_B["default"].weight
        return cast(Tensor, lora_A), cast(Tensor, lora_B)

    def set_lora_weights(
        self,
        module: Module,
        lora_A: Tensor,
        lora_B: Tensor,
    ) -> None:
        """Write `lora_A` and `lora_B` into the module's adapter weights in-place."""
        weight_A, weight_B = self.get_lora_weights(module)
        with torch.no_grad():
            weight_A.data.copy_(lora_A.to(device=weight_A.device, dtype=weight_A.dtype))
            weight_B.data.copy_(lora_B.to(device=weight_B.device, dtype=weight_B.dtype))

    @abstractmethod
    def export_formats(self, model_wrapper: Model) -> list[ExportFormat]:
        """Return the export formats supported by this backend."""

    @abstractmethod
    def save_modified(
        self,
        model_wrapper: Model,
        save_directory: Path,
        format_id: str,
    ) -> list[Path]:
        """Save the modified model in `format_id` to `save_directory`."""

    def upload_modified(
        self,
        model_wrapper: Model,
        repo_id: str,
        format_id: str,
        *,
        private: bool,
        token: str,
    ) -> None:
        """Upload the modified model in `format_id` to Hugging Face Hub via a temporary folder."""
        import tempfile

        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            self.save_modified(model_wrapper, Path(tmpdir), format_id)
            api.upload_folder(
                folder_path=tmpdir,
                repo_id=repo_id,
                token=token,
            )

    def weight_extensions(self) -> tuple[str, ...]:
        """File extensions to hash when building `reproduce/SHA256SUMS.txt`."""
        return (".safetensors",)

    def is_quantized(self) -> bool:
        """Whether the loaded base weights are quantized."""
        return False


@dataclass
class ModelBackendEntry:
    backend: ModelBackend
    config: ModelBackendConfig
    is_default: bool


def load_model_backend(settings: HereticSettings) -> ModelBackendEntry:
    """Load, validate, and instantiate the configured (or default) `ModelBackend` plugin."""
    from .config import ModelBackendConfig

    is_default = settings.model_backend is None
    config = settings.model_backend or ModelBackendConfig(
        plugin=DEFAULT_MODEL_BACKEND_PLUGIN
    )
    backend_cls = load_plugin(name=config.plugin, base_class=ModelBackend)
    backend_cls.validate_contract()

    raw_settings = backend_cls.get_settings_raw(
        settings.model_extra,
        "backend",
        None,
    )
    backend_settings = backend_cls.validate_settings(raw_settings)
    backend = backend_cls(
        heretic_settings=settings,
        settings=backend_settings,
    )
    return ModelBackendEntry(
        backend=backend,
        config=config,
        is_default=is_default,
    )
