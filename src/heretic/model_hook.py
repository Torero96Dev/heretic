# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

from abc import ABC
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from torch import Tensor
from torch.nn import Module, ModuleList
from transformers import BatchEncoding

from .config import ModelHookConfig
from .config import Settings as HereticSettings
from .plugin import Plugin, load_plugin
from .utils import Prompt

if TYPE_CHECKING:
    from .model import Model, ModuleIO


class ModelHook(Plugin, ABC):
    """
    Abstract base class for architecture-specific model hooks.

    Hooks compose orthogonally with any `ModelBackend` and override only the
    methods needed by a given architecture. Subclasses must not define `__init__`.
    """

    def configure_model(self, model_wrapper: Model) -> None:
        """Run architecture-specific configuration on the freshly loaded model."""
        return

    def get_layers(
        self,
        model_wrapper: Model,
        default_fn: Callable[[], ModuleList],
    ) -> ModuleList:
        """Return the model's decoder layers, delegating to `default_fn()` by default."""
        return default_fn()

    def get_layer_modules(
        self,
        model_wrapper: Model,
        layer_index: int,
        modules: dict[str, list[Module]],
    ) -> dict[str, list[Module]]:
        """Filter or augment the modifiable modules discovered for `layer_index`."""
        return modules

    def chat_template_kwargs(self, model_wrapper: Model) -> dict[str, Any]:
        """Return extra kwargs forwarded to `tokenizer.apply_chat_template(...)`."""
        return {}

    def generate(
        self,
        model_wrapper: Model,
        prompts: list[Prompt],
        default_fn: Callable[..., tuple[BatchEncoding, Any]],
        **kwargs: Any,
    ) -> tuple[BatchEncoding, Any]:
        """Intercept or wrap `Model.generate`, delegating to `default_fn` by default."""
        return default_fn(prompts, **kwargs)

    def transform_residuals(
        self,
        model_wrapper: Model,
        residuals: Tensor,
    ) -> Tensor:
        """Transform `(batch, states, hidden_dim)` residuals before winsorization."""
        return residuals

    def get_module_io(
        self,
        model_wrapper: Model,
        prompts: list[Prompt],
        default_fn: Callable[[list[Prompt]], ModuleIO],
    ) -> ModuleIO:
        """Intercept `Model.get_module_io` (e.g. for recurrent architectures)."""
        return default_fn(prompts)


@dataclass
class ModelHookEntry:
    hook: ModelHook
    config: ModelHookConfig


def load_model_hooks(settings: HereticSettings) -> list[ModelHookEntry]:
    """Load, validate, and instantiate all configured `ModelHook` plugins."""
    hook_entries: list[ModelHookEntry] = []
    hook_keys: set[str] = set()

    for config in settings.model_hooks:
        hook_cls = load_plugin(name=config.plugin, base_class=ModelHook)
        hook_cls.validate_contract()

        instance_name = config.instance_name or None
        raw_settings = hook_cls.get_settings_raw(
            settings.model_extra,
            "model_hook",
            instance_name,
        )
        hook_settings = hook_cls.validate_settings(raw_settings)

        hook_key = (
            hook_cls.__name__
            if not instance_name
            else f"{hook_cls.__name__}_{instance_name}"
        )
        if hook_key in hook_keys:
            raise ValueError(
                f"Duplicate model hook instance name: {hook_key}. "
                "Give each instance a unique `instance_name`."
            )
        hook_keys.add(hook_key)

        hook = hook_cls(
            heretic_settings=settings,
            settings=hook_settings,
        )
        hook_entries.append(ModelHookEntry(hook=hook, config=config))

    return hook_entries
