# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import suppress
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, TypeAlias, cast

import torch
from peft import LoraConfig, PeftModel
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import FloatTensor, LongTensor, Tensor
from torch.nn import Module, ModuleList
from torch.utils.hooks import RemovableHandle
from transformers import (
    BatchEncoding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
)
from transformers.generation import GenerateDecoderOnlyOutput

from .backends.transformers import (
    TransformersBackend,
    chat_template_supports_system_role,
    get_model_class,
    prepare_tokenizer,
    strftime_fixed_date,
)
from .backends.unsloth import _contains_3d_gguf_expert
from .config import Settings, default_layer_module_targets
from .model_backend import (
    ExportFormat,
    ModelBackend,
    ModelBackendEntry,
    check_model_resident,
    load_model_backend,
)
from .model_hook import ModelHook, ModelHookEntry, load_model_hooks
from .system import empty_cache
from .utils import Prompt, batchify, print

__all__ = [
    "Model",
    "ModuleIO",
    "chat_template_supports_system_role",
    "check_model_resident",
    "get_model_class",
    "strftime_fixed_date",
]


def _collapse_flattened_residual_streams(
    hidden_states: tuple[FloatTensor, ...],
    config: Any,
) -> tuple[FloatTensor, ...]:
    """
    Average flattened multi-stream hidden states to hidden_size.

    Some models (e.g. Qwen4-Exp) flatten their residual streams into the
    component dimension instead of exposing a separate stream dimension, so
    their hidden states have shape (prompt, position, streams * hidden_size).
    The final entry is the merged model output (hidden_size) and is unchanged.
    """
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        config = get_text_config()
    hidden_size = getattr(config, "hidden_size", None)
    streams = getattr(config, "hc_count", 1)
    if hidden_size is None or streams <= 1:
        return hidden_states
    width = hidden_size * streams
    return tuple(
        h.unflatten(-1, (streams, hidden_size)).mean(-2) if h.shape[-1] == width else h
        for h in hidden_states
    )


def _select_final_token_activations(
    tensor: Tensor,
    batch_size: int,
    sequence_length: int,
) -> Tensor:
    """
    Extract the final-position activation vector for each prompt.

    Most projections receive 3D tensors of shape (prompt, position, feature).
    Some MoE projections (e.g. shared_expert.down_proj in Qwen3.5/3.6 MoE)
    receive a flattened 2D token grid of shape (prompt * position, feature).
    """
    if tensor.dim() == 3:
        return tensor[:, -1, :]
    if tensor.dim() == 2:
        expected_tokens = batch_size * sequence_length
        if tensor.shape[0] != expected_tokens:
            raise ValueError(
                f"Unexpected 2D module activation shape {tuple(tensor.shape)} "
                f"for batch_size={batch_size}, sequence_length={sequence_length} "
                f"(expected leading dimension {expected_tokens})"
            )
        return tensor.unflatten(0, (batch_size, sequence_length))[:, -1, :]
    raise ValueError(
        f"Expected 2D or 3D module activation tensor, got {tensor.dim()}D "
        f"tensor with shape {tuple(tensor.shape)}"
    )


# The list contains one element per layer.
# Each element maps from the component name to a (possibly sparse) mapping
# from the module index to an (input, output) tuple containing the I/O
# tensors of shape (prompt, component).
ModuleIO: TypeAlias = list[dict[str, dict[int, tuple[Tensor, Tensor]]]]


class Model:
    model: PreTrainedModel | PeftModel
    tokenizer: PreTrainedTokenizerBase
    processor: ProcessorMixin | None
    peft_config: LoraConfig
    dtype: torch.dtype
    supports_system_role: bool
    backend_entry: ModelBackendEntry
    backend: ModelBackend
    hook_entries: list[ModelHookEntry]
    hooks: list[ModelHook]

    def __init__(self, settings: Settings):
        self.settings = settings
        self.needs_reload = False
        self._use_residual_hooks: bool = bool(settings.use_residual_hooks)
        self.revision_kwargs: dict[str, Any] = (
            {"revision": settings.model_commit}
            if settings.model_commit is not None
            else {}
        )
        self.max_memory: dict[int | str, str] | None = (
            {int(k) if k.isdigit() else k: v for k, v in settings.max_memory.items()}
            if settings.max_memory
            else None
        )
        self.trusted_models: set[str] = set()

        self.backend_entry = load_model_backend(settings)
        self.backend = self.backend_entry.backend
        self.hook_entries = load_model_hooks(settings)
        self.hooks = [entry.hook for entry in self.hook_entries]

        bundle = self.backend.load_model_and_tokenizer(self)
        self.model = bundle.model
        self.tokenizer = bundle.tokenizer
        self.processor = bundle.processor
        self.dtype = bundle.dtype
        self.supports_system_role = prepare_tokenizer(self.tokenizer)

        print(f"* Transformer model with [bold]{len(self.get_layers())}[/] layers")

        all_components: dict[str, int] = {}
        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                if component not in all_components:
                    all_components[component] = 0
                all_components[component] += len(modules)

        print("* Modifiable components:")
        for component, count in all_components.items():
            print(f"  * [bold]{component}[/]: [bold]{count}[/] modules total")

    def _get_backend(self) -> ModelBackend:
        backend = getattr(self, "backend", None)
        if backend is None:
            # Support unit tests that allocate via `Model.__new__(Model)`.
            backend = TransformersBackend(heretic_settings=self.settings, settings=None)
            self.backend = backend
        return backend

    def _get_hooks(self) -> list[ModelHook]:
        return getattr(self, "hooks", [])

    def apply_hooks_configuration(self) -> None:
        for hook in self._get_hooks():
            hook.configure_model(self)

    def apply_lora(self, lora_rank: int) -> None:
        target_modules_set: set[str] = set()
        module_id_to_full_name = {
            id(module): module_name
            for module_name, module in self.model.named_modules()
        }

        for layer_index in range(len(self.get_layers())):
            for modules in self.get_layer_modules(layer_index).values():
                for module in modules:
                    full_name = module_id_to_full_name.get(id(module))
                    if full_name is not None:
                        target_modules_set.add(full_name)

        target_modules = sorted(target_modules_set)
        peft_model, peft_config = self._get_backend().apply_lora(
            self, lora_rank, target_modules
        )
        self.model = peft_model
        self.peft_config = peft_config

    def get_merged_model(self) -> PreTrainedModel:
        backend = self._get_backend()
        if isinstance(backend, TransformersBackend):
            return backend.get_merged_model(self)
        raise NotImplementedError(
            f"{type(backend).__name__} does not expose an in-memory merged PreTrainedModel; "
            "use save_modified / upload_modified."
        )

    def reset_model(self) -> bool:
        return self._get_backend().reset_model(self)

    def get_base_weight_fp32(
        self,
        module: Module,
        *,
        device: torch.device | None = None,
    ) -> Tensor:
        return self._get_backend().get_base_weight_fp32(module, device=device)

    def get_base_bias_fp32(
        self,
        module: Module,
        *,
        device: torch.device | None = None,
    ) -> Tensor | None:
        return self._get_backend().get_base_bias_fp32(module, device=device)

    def get_lora_weights(self, module: Module) -> tuple[Tensor, Tensor]:
        return self._get_backend().get_lora_weights(module)

    def set_lora_weights(
        self,
        module: Module,
        lora_A: Tensor,
        lora_B: Tensor,
    ) -> None:
        self._get_backend().set_lora_weights(module, lora_A, lora_B)

    def export_formats(self) -> list[ExportFormat]:
        return self._get_backend().export_formats(self)

    def save_modified(self, save_directory: Path, format_id: str) -> list[Path]:
        return self._get_backend().save_modified(self, save_directory, format_id)

    def upload_modified(
        self,
        repo_id: str,
        format_id: str,
        *,
        private: bool,
        token: str,
    ) -> None:
        self._get_backend().upload_modified(
            self, repo_id, format_id, private=private, token=token
        )

    def weight_extensions(self) -> tuple[str, ...]:
        return self._get_backend().weight_extensions()

    def write_settings_to_config(self) -> None:
        backend_entry = getattr(self, "backend_entry", None)
        if backend_entry is not None and not backend_entry.is_default:
            backend_entry.backend.write_settings_to_config("backend", None)
        for entry in getattr(self, "hook_entries", []):
            entry.hook.write_settings_to_config("model_hook", entry.config.instance_name)

    def _default_get_layers(self) -> ModuleList:
        model = self.model

        # Unwrap PeftModel (always true after apply_lora)
        if isinstance(model, PeftModel):
            model = model.base_model.model

        # Most multimodal models.
        with suppress(Exception):
            return model.model.language_model.layers  # ty: ignore[unresolved-attribute, invalid-return-type]

        # Text-only models.
        return model.model.layers  # ty: ignore[unresolved-attribute, invalid-return-type]

    def get_layers(self) -> ModuleList:
        fn: Callable[[], ModuleList] = self._default_get_layers
        for hook in self._get_hooks():
            prev = fn
            fn = lambda h=hook, p=prev: h.get_layers(self, p)
        return fn()

    @staticmethod
    def _named_selectable_layer_modules(
        layer: Module,
    ) -> Iterator[tuple[str, Module]]:
        peft_wrapper_prefixes: list[str] = []

        for name, module in layer.named_modules():
            if any(name.startswith(prefix) for prefix in peft_wrapper_prefixes):
                continue

            if isinstance(module, BaseTunerLayer):
                # Treat PEFT wrappers as leaves. Their base layer and adapter modules
                # are implementation details, not additional modifiable projections.
                peft_wrapper_prefixes.append(f"{name}." if name else "")

            yield name, module

    @staticmethod
    def _is_2d_modifiable_module(module: Module) -> bool:
        projection = getattr(module, "base_layer", module)
        # BlockSwap replaces offloaded GPU parameter storage with a 1D/empty stub while
        # 3D MoE experts are already filtered by `_contains_3d_gguf_expert()`.
        if (
            callable(getattr(projection, "dequantize_weight", None))
            and isinstance(getattr(projection, "in_features", None), int)
            and isinstance(getattr(projection, "out_features", None), int)
        ):
            return True
        params = getattr(projection, "_parameters", None)
        # Inspect `_parameters` directly first so UnslothGGUFLinear.weight `@property`
        # is never triggered during layer discovery.
        if isinstance(params, dict) and "weight_packed" in params:
            packed = params["weight_packed"]
            return isinstance(packed, Tensor) and packed.ndim == 2
        if isinstance(params, dict) and "weight" in params and isinstance(params["weight"], Tensor):
            return params["weight"].ndim == 2
        weight = getattr(projection, "weight", None)
        return isinstance(weight, Tensor) and weight.ndim == 2

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        layer = self.get_layers()[layer_index]

        cfg = getattr(self.model, "config", None)
        if cfg is not None:
            get_text_config = getattr(cfg, "get_text_config", None)
            if callable(get_text_config):
                cfg = get_text_config()
            else:
                cfg = getattr(cfg, "text_config", None) or cfg
        hidden_size = getattr(cfg, "hidden_size", None) if cfg is not None else None

        layer_targets = getattr(self.settings, "layer_module_targets", None)
        if layer_targets is None:
            layer_targets = default_layer_module_targets()

        modules: dict[str, list[Module]] = {}
        for component, patterns in layer_targets.items():
            for name, module in self._named_selectable_layer_modules(layer):
                if not any(fnmatchcase(name, pattern) for pattern in patterns):
                    continue

                projection = getattr(module, "base_layer", module)
                if _contains_3d_gguf_expert(projection):
                    print(
                        f"[yellow]Skipping 3D packed MoE expert {name!r} in layer {layer_index}.[/]"
                    )
                    continue

                if not self._is_2d_modifiable_module(module):
                    raise ValueError(
                        f"Module {name!r} in layer {layer_index} "
                        "must have a 2D weight matrix"
                    )

                out_features = getattr(projection, "out_features", None)
                if cfg is not None and (hidden_size is None or out_features != hidden_size):
                    raise ValueError(
                        f"Module {name!r} in layer {layer_index} has "
                        f"out_features={out_features!r}; expected {hidden_size!r} "
                        "(residual stream size)"
                    )

                owners = [
                    existing_component
                    for existing_component, existing_modules in modules.items()
                    if any(existing is module for existing in existing_modules)
                ]
                if owners:
                    if owners != [component]:
                        raise ValueError(
                            f"Module {name!r} in layer {layer_index} is already "
                            f"assigned to {owners}, cannot assign it to {component!r}"
                        )
                    continue
                modules.setdefault(component, []).append(module)

        for hook in self._get_hooks():
            modules = hook.get_layer_modules(self, layer_index, modules)

        if not modules:
            candidates = [
                f"{name} ({module.in_features}->{module.out_features})"
                for name, module in layer.named_modules()
                if isinstance(module, torch.nn.Linear)
            ]
            summary = ", ".join(candidates[:20]) or "none"
            if len(candidates) > 20:
                summary += ", ..."
            raise AssertionError(
                f"No modifiable modules found in layer {layer_index} "
                f"({type(layer).__name__}). Linear submodules: {summary}. "
                "Configure layer_module_targets in your TOML configuration file."
            )

        return modules

    def get_modifiable_components(self) -> list[str]:
        components: set[str] = set()

        # Scan all layers because hybrid models (e.g. Qwen3.5 MoE) have different
        # components on different layers (some have self_attn, others linear_attn).
        for layer_index in range(len(self.get_layers())):
            components.update(self.get_layer_modules(layer_index).keys())

        return sorted(components)

    def _apply_system_role(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        if getattr(self, "supports_system_role", True):
            return messages
        result: list[dict[str, str]] = []
        pending: list[str] = []
        for message in messages:
            if message["role"] == "system":
                if message["content"]:
                    pending.append(message["content"])
                continue
            if pending and message["role"] == "user":
                message = dict(message)
                message["content"] = "\n\n".join([*pending, message["content"]])
                pending = []
            result.append(message)
        if pending:
            result.append({"role": "user", "content": "\n\n".join(pending)})
        return result

    def get_chat_template_kwargs(self) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        for hook in self._get_hooks():
            extra.update(hook.chat_template_kwargs(self))
        return extra

    def _tokenize_prompts(self, prompts: list[Prompt]) -> BatchEncoding:
        chats = [
            self._apply_system_role(
                [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user},
                ]
            )
            for prompt in prompts
        ]

        template_kwargs = self.get_chat_template_kwargs()
        chat_prompts = cast(
            list[str],
            self.tokenizer.apply_chat_template(
                chats,
                add_generation_prompt=True,
                tokenize=False,
                # Overrides the function that templates call to get the current date.
                strftime_now=strftime_fixed_date,
                **template_kwargs,
            ),
        )

        if self.settings.response_prefix:
            chat_prompts = [
                prompt + self.settings.response_prefix for prompt in chat_prompts
            ]

        return self.tokenizer(
            chat_prompts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.model.device)

    def _generate_inputs(
        self,
        inputs: BatchEncoding,
        **kwargs: Any,
    ) -> GenerateDecoderOnlyOutput | LongTensor:
        return self.model.generate(
            **inputs,
            **kwargs,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=False,  # Use greedy decoding to ensure deterministic outputs.
        )  # ty:ignore[call-non-callable]

    def _default_generate(
        self,
        prompts: list[Prompt],
        **kwargs: Any,
    ) -> tuple[BatchEncoding, GenerateDecoderOnlyOutput | LongTensor]:
        inputs = self._tokenize_prompts(prompts)
        outputs = self._generate_inputs(inputs, **kwargs)
        return inputs, outputs

    def generate(
        self,
        prompts: list[Prompt],
        **kwargs: Any,
    ) -> tuple[BatchEncoding, GenerateDecoderOnlyOutput | LongTensor]:
        fn: Callable[..., tuple[BatchEncoding, Any]] = self._default_generate
        for hook in self._get_hooks():
            prev = fn
            fn = lambda p, h=hook, prv=prev, **kw: h.generate(self, p, prv, **kw)
        return fn(prompts, **kwargs)

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        inputs, outputs = self.generate(
            prompts,
            max_new_tokens=self.settings.max_response_length,
        )

        return self.tokenizer.batch_decode(
            outputs[:, cast(Tensor, inputs["input_ids"]).shape[1] :],
            skip_special_tokens=skip_special_tokens,
        )

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        responses = []

        for batch in batchify(prompts, self.settings.batch_size):
            responses.extend(
                self.get_responses(
                    batch,
                    skip_special_tokens=skip_special_tokens,
                )
            )

        return responses

    def _finalize_residuals(
        self,
        residuals: Tensor,
        winsorization_quantile: float,
    ) -> Tensor:
        residuals = residuals.to(torch.float32)

        for hook in self._get_hooks():
            residuals = hook.transform_residuals(self, residuals)

        expected_states = len(self.get_layers()) + 1
        if residuals.shape[1] != expected_states:
            raise NotImplementedError(
                f"The model produced {residuals.shape[1]} hidden states, but "
                f"{expected_states} were expected (embeddings plus one per layer). "
                "Models that invoke layers more than once per forward pass require "
                "a ModelHook.transform_residuals() mapping for residual-based operations."
            )

        if 0 <= winsorization_quantile < 1:
            abs_residuals = torch.abs(residuals)
            thresholds = torch.quantile(
                abs_residuals,
                winsorization_quantile,
                dim=2,
                keepdim=True,
            )
            residuals = torch.clamp(residuals, -thresholds, thresholds)

        if getattr(getattr(self, "settings", None), "offload_outputs_to_cpu", False):
            residuals = residuals.cpu()
            empty_cache()

        return residuals

    def _get_residuals_via_hooks(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        layers = self.get_layers()
        captured: list[Tensor] = []
        handles: list[RemovableHandle] = []

        offload_cpu = bool(
            getattr(getattr(self, "settings", None), "offload_outputs_to_cpu", False)
        )
        target_device: torch.device | None = (
            torch.device("cpu") if offload_cpu else None
        )
        model_config = getattr(self.model, "config", None)

        def _extract_last_token(tensor: Tensor) -> Tensor:
            nonlocal target_device
            h = tensor.detach()
            # Slice explicitly along sequence dim=1 so 4D (B, S, streams, H) keeps streams intact.
            if h.dim() >= 3:
                h = h[:, -1]
            if h.dim() == 3:
                h = h.mean(dim=1)
            if model_config is not None:
                h = _collapse_flattened_residual_streams(
                    (cast(FloatTensor, h),),
                    model_config,
                )[0]
            if target_device is None:
                target_device = h.device
            # Materialize a compact copy so full (B, S, H) sequence storage is released immediately.
            return h.to(device=target_device, copy=True)

        if len(layers) > 0:
            def pre_hook(_module: Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                # Gate on `not captured` so looped recurrent layer-0 passes record embedding once.
                if not captured:
                    hidden = args[0] if args else kwargs.get("hidden_states")
                    if isinstance(hidden, Tensor):
                        captured.append(_extract_last_token(hidden))

            handles.append(
                layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
            )

        for layer in layers:
            def post_hook(_module: Module, _inp: Any, out: Any) -> None:
                hidden = out[0] if isinstance(out, tuple) else out
                if isinstance(hidden, Tensor):
                    captured.append(_extract_last_token(hidden))

            handles.append(layer.register_forward_hook(post_hook))

        try:
            self.generate(
                prompts,
                max_new_tokens=1,
                output_hidden_states=False,
                use_cache=False,
            )
        finally:
            for handle in handles:
                handle.remove()

        if not captured:
            raise RuntimeError("Forward hooks captured no residual hidden states.")

        residuals = torch.stack(captured, dim=1)
        return self._finalize_residuals(residuals, winsorization_quantile)

    def get_residuals(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        use_hooks = bool(
            getattr(
                self,
                "_use_residual_hooks",
                getattr(getattr(self, "settings", None), "use_residual_hooks", False),
            )
        )
        if use_hooks:
            return self._get_residuals_via_hooks(prompts, winsorization_quantile)

        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_hidden_states=True,
            return_dict_in_generate=True,
            use_cache=False,
        )

        raw_hidden_states = getattr(outputs, "hidden_states", None)
        if not raw_hidden_states or not raw_hidden_states[0]:
            # Fallback for architectures that ignore `output_hidden_states=True`, and latch
            # so subsequent batches skip the redundant `output_hidden_states=True` pass.
            self._use_residual_hooks = True
            return self._get_residuals_via_hooks(prompts, winsorization_quantile)

        hidden_states = cast(tuple[FloatTensor, ...], raw_hidden_states[0])

        hidden_states = tuple(
            (
                cast(FloatTensor, layer_hidden_states.mean(dim=2))
                if layer_hidden_states.dim() == 4
                else layer_hidden_states
            )
            for layer_hidden_states in hidden_states
        )

        hidden_states = _collapse_flattened_residual_streams(
            hidden_states,
            self.model.config,
        )

        # Align per-layer slices to a single device before stacking (prevents
        # cross-device torch.stack errors on multi-GPU / offloaded models).
        target_device = (
            torch.device("cpu")
            if getattr(getattr(self, "settings", None), "offload_outputs_to_cpu", False)
            else hidden_states[0].device
        )
        residuals = torch.stack(
            [
                layer_hidden_states[:, -1, :].to(target_device)
                for layer_hidden_states in hidden_states
            ],
            dim=1,
        )

        return self._finalize_residuals(residuals, winsorization_quantile)

    def get_residuals_batched(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        residuals = []

        for batch in batchify(prompts, self.settings.batch_size):
            residuals.append(
                self.get_residuals(
                    batch,
                    winsorization_quantile=winsorization_quantile,
                )
            )

        return torch.cat(residuals, dim=0)

    def get_residuals_mean(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        if not prompts:
            raise ValueError("prompts must not be empty")

        running_sum = None
        total_count = 0

        for batch in batchify(prompts, self.settings.batch_size):
            batch_residuals = self.get_residuals(
                batch,
                winsorization_quantile=winsorization_quantile,
            )

            batch_sum = batch_residuals.sum(dim=0, dtype=torch.float64).cpu()

            if running_sum is None:
                running_sum = batch_sum
            else:
                running_sum += batch_sum

            total_count += batch_residuals.shape[0]

        assert running_sum is not None

        return (running_sum / total_count).to(torch.float32)

    def _default_get_module_io(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        # Pre-allocate one dict per layer so hooks can run out-of-order or loop
        # multiple times across a forward pass (e.g., Dory recurrent blocks).
        module_io_lists: list[dict[str, dict[int, list[tuple[Tensor, Tensor]]]]] = [
            {} for _ in self.get_layers()
        ]

        inputs = self._tokenize_prompts(prompts)
        input_ids = cast(Tensor, inputs["input_ids"])
        batch_size, sequence_length = input_ids.shape[0], input_ids.shape[1]

        def get_hook(
            layer_index: int,
            component: str,
            module_index: int,
        ) -> Callable[[Module, tuple[Tensor, ...], Tensor | tuple[Any, ...]], None]:
            def hook(
                module: Module,
                hook_inputs: tuple[Tensor, ...],
                outputs: Tensor | tuple[Any, ...],
            ) -> None:
                component_map = module_io_lists[layer_index].setdefault(component, {})
                invocation_list = component_map.setdefault(module_index, [])
                out_tensor = cast(
                    Tensor, outputs[0] if isinstance(outputs, tuple) else outputs
                )

                inp = (
                    _select_final_token_activations(
                        hook_inputs[0], batch_size, sequence_length
                    )
                    .detach()
                    .to(device="cpu", copy=True)
                )
                out = (
                    _select_final_token_activations(
                        out_tensor, batch_size, sequence_length
                    )
                    .detach()
                    .to(device="cpu", copy=True)
                )

                invocation_list.append((inp, out))

            return hook

        hook_handles: list[RemovableHandle] = []

        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    hook_handles.append(
                        module.register_forward_hook(
                            get_hook(layer_index, component, module_index)
                        )
                    )

        try:
            self._generate_inputs(
                inputs,
                max_new_tokens=1,
                use_cache=False,
            )
        finally:
            for hook_handle in hook_handles:
                hook_handle.remove()

        module_io: ModuleIO = [
            {
                component: {
                    module_index: (
                        torch.cat([pair[0] for pair in pairs], dim=0),
                        torch.cat([pair[1] for pair in pairs], dim=0),
                    )
                    for module_index, pairs in modules.items()
                    if pairs
                }
                for component, modules in layer_data.items()
            }
            for layer_data in module_io_lists
        ]

        return module_io

    def get_module_io(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        fn: Callable[[list[Prompt]], ModuleIO] = self._default_get_module_io
        for hook in self._get_hooks():
            prev = fn
            fn = lambda p, h=hook, prv=prev: h.get_module_io(self, p, prv)
        return fn(prompts)

    def get_module_io_batched(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        module_io_batches: list[ModuleIO] = [
            self.get_module_io(batch)
            for batch in batchify(prompts, self.settings.batch_size)
        ]

        module_io: ModuleIO = []

        for layer_index in range(len(self.get_layers())):
            module_io.append({})

            for module_io_batch in module_io_batches:
                for component, io_map in module_io_batch[layer_index].items():
                    if component not in module_io[layer_index]:
                        module_io[layer_index][component] = {}

                    for module_index in io_map:
                        if module_index not in module_io[layer_index][component]:
                            module_io[layer_index][component][module_index] = (
                                torch.empty(0),
                                torch.empty(0),
                            )

            for component, io_map in module_io[layer_index].items():
                for module_index in io_map:
                    inputs_outputs = [
                        module_io_batch[layer_index][component][module_index]
                        for module_io_batch in module_io_batches
                        if component in module_io_batch[layer_index]
                        and module_index in module_io_batch[layer_index][component]
                    ]
                    input = torch.cat(
                        [input_output[0] for input_output in inputs_outputs],
                        dim=0,
                    )
                    output = torch.cat(
                        [input_output[1] for input_output in inputs_outputs],
                        dim=0,
                    )

                    module_io[layer_index][component][module_index] = (input, output)

        return module_io

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_logits=True,
            return_dict_in_generate=True,
            use_cache=False,
        )

        outputs = cast(GenerateDecoderOnlyOutput, outputs)
        logits = cast(tuple[FloatTensor], outputs.logits)[0]

        if self.settings.offload_outputs_to_cpu:
            del outputs
            logits = logits.cpu()
            empty_cache()

        return logits

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        logits = []

        for batch in batchify(prompts, self.settings.batch_size):
            logits.append(self.get_logits(batch))

        return torch.cat(logits, dim=0)

    def stream_chat_response(self, chat: list[dict[str, str]]) -> str:
        from transformers import TextStreamer

        chat = self._apply_system_role(chat)
        chat_prompt = cast(
            str,
            self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
                **self.get_chat_template_kwargs(),
            ),
        )

        inputs = self.tokenizer(
            chat_prompt,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(self.model.device)

        streamer = TextStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        outputs = self.model.generate(
            **inputs,
            streamer=streamer,
            max_new_tokens=4096,
        )  # ty:ignore[call-non-callable]

        return cast(
            str,
            self.tokenizer.decode(
                outputs[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ),
        )
