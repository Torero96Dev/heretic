# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import Tensor, nn

from heretic.backends.unsloth import UnslothBackend
from heretic.config import (
    ModelBackendConfig,
    ModelHookConfig,
    Settings,
    default_layer_module_targets,
)
from heretic.model import Model
from heretic.model_backend import load_model_backend
from heretic.model_hook import ModelHook
from heretic.modifiers.abliteration import (
    Abliteration,
    Parameters as AbliterationParams,
    RowNormalization,
    Settings as AbliterationSettings,
    WeightDistribution,
)
from heretic.modifiers.ara import (
    ARA,
    Parameters as ARAParams,
    Settings as ARASettings,
)
from heretic.plugin import Context
from heretic.reproduce import resolve_reproduction_plugin_paths
from heretic.utils import create_reproduce_folder, generate_reproduce_json


def _make_settings(**overrides) -> Settings:
    model = overrides.pop("model", "dummy/model")
    seed = overrides.pop("seed", 42)
    with patch.object(sys, "argv", ["heretic"]):
        return Settings(model=model, seed=seed, **overrides)


class _DummyTrial:
    def __init__(self) -> None:
        self.number = 0
        self.user_attrs = {
            "index": 1,
            "parameters": {"direction_index": 0.0, "weight_distributions": {}},
            "scores": [
                {
                    "name": "Refusals",
                    "score": {"value": 0.01, "md_display": "1%", "rich_display": "1%"},
                    "baseline": {"value": 0.5, "md_display": "50%", "rich_display": "50%"},
                }
            ],
        }


class _TrapUnslothGGUFLinear(nn.Module):
    """Mimics UnslothGGUFLinear: `.weight` raises if touched; exposes `weight_packed` & `dequantize_weight`."""

    def __init__(self, dense_weight: Tensor, bias: Tensor | None = None) -> None:
        super().__init__()
        self.in_features = dense_weight.shape[1]
        self.out_features = dense_weight.shape[0]
        self._dense = dense_weight.detach().clone()
        self.weight_packed = nn.Parameter(
            torch.zeros((self.out_features, 8), dtype=torch.uint8),
            requires_grad=False,
        )
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)

    @property
    def weight(self) -> Tensor:
        raise AssertionError("UnslothGGUFLinear.weight property must never be accessed!")

    def dequantize_weight(self, dtype: torch.dtype | None = None) -> Tensor:
        return self._dense.to(dtype=dtype or torch.float32)


class _FakeLoRAWrapper(nn.Module):
    """PEFT-like Linear wrapper holding a base_layer and zero-init LoRA A/B."""

    def __init__(self, base_layer: nn.Module, rank: int = 2) -> None:
        super().__init__()
        self.base_layer = base_layer
        in_f = base_layer.in_features
        out_f = base_layer.out_features
        a_mod = nn.Module()
        a_mod.weight = nn.Parameter(torch.zeros((rank, in_f), dtype=torch.float32), requires_grad=False)
        b_mod = nn.Module()
        b_mod.weight = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.float32), requires_grad=False)
        self.lora_A = nn.ModuleDict({"default": a_mod})
        self.lora_B = nn.ModuleDict({"default": b_mod})


class GgufExpertParam(Tensor):
    """3D uint8 Tensor subclass mimicking Unsloth's `GgufExpertParam`."""

    packed_format = "gguf"

    @staticmethod
    def __new__(cls, data: Tensor):
        return Tensor._make_subclass(cls, data, False)


class _FakeMoeExpertsModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.down_proj = GgufExpertParam(torch.zeros((2, 4, 8), dtype=torch.uint8))


class _FakeDoryHook(ModelHook):
    @property
    def reproducible(self) -> bool:
        return True

    def chat_template_kwargs(self, model_wrapper: Model) -> dict:
        return {"enable_thinking": False}

    def transform_residuals(self, model_wrapper: Model, residuals: Tensor) -> Tensor:
        return residuals * 2.0


def _build_single_layer_wrapper(settings: Settings, backend: UnslothBackend, o_proj: nn.Module) -> Model:
    wrapper = Model.__new__(Model)
    wrapper.settings = settings
    wrapper.backend = backend
    wrapper.hooks = []
    wrapper.hook_entries = []
    wrapper.needs_reload = False
    wrapper.revision_kwargs = {}
    wrapper.trusted_models = set()

    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.o_proj = o_proj
    inner = nn.Module()
    inner.layers = nn.ModuleList([layer])
    wrapper.model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=4),
        model=inner,
        named_modules=inner.named_modules,
    )  # type: ignore[assignment]
    return wrapper


class BackwardCompatibilityAndPluginTests(unittest.TestCase):
    def test_default_reproduce_json_v4_omits_new_unset_fields(self) -> None:
        settings = _make_settings()
        trial = _DummyTrial()
        raw = generate_reproduce_json(
            settings,
            trial,  # type: ignore[arg-type]
            timestamp="2026-12-13T12:00:00",
            uploaded_model_hashes={"model.safetensors": "abc"},
            include_system_information=False,
        )
        data = json.loads(raw)
        self.assertEqual(data["version"], "4")
        self.assertNotIn("model_backend", data["settings"])
        self.assertNotIn("model_hooks", data["settings"])
        self.assertNotIn("layer_module_targets", data["settings"])

        custom = default_layer_module_targets()
        custom["attn.o_proj"].append("custom.o_proj")
        settings_custom = _make_settings(layer_module_targets=custom)
        data_custom = json.loads(
            generate_reproduce_json(
                settings_custom,
                trial,  # type: ignore[arg-type]
                timestamp="2026-12-13T12:00:00",
                uploaded_model_hashes={},
                include_system_information=False,
            )
        )
        self.assertEqual(data_custom["settings"]["layer_module_targets"], custom)

    def test_backend_contract_and_missing_unsloth_error(self) -> None:
        class BadBackend(UnslothBackend):
            def __init__(self, *args, **kwargs):
                pass

        with self.assertRaisesRegex(TypeError, "must not define __init__"):
            BadBackend.validate_contract()

        settings = _make_settings(
            model_backend=ModelBackendConfig(plugin="heretic.backends.unsloth.UnslothBackend"),
            backend={"UnslothBackend": {"gguf_file": "miqu.Q5_K_M.gguf"}},
        )
        backend_entry = load_model_backend(settings)
        self.assertIs(backend_entry.backend.heretic_settings, settings)
        self.assertEqual(backend_entry.backend.settings.gguf_file, "miqu.Q5_K_M.gguf")

        wrapper = Model.__new__(Model)
        wrapper.settings = settings
        with patch.dict(sys.modules, {"unsloth": None}):  # type: ignore[dict-item]
            with self.assertRaisesRegex(ImportError, "pip install --no-deps -e \\./heretic"):
                backend_entry.backend.load_model_and_tokenizer(wrapper)

    def test_reproduce_bundles_external_plugins_warns_and_resolves_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_dir = root / "ext"
            ext_dir.mkdir()
            hook_file = ext_dir / "custom_hook.py"
            hook_file.write_text(
                "import some_external_pkg\n"
                "from heretic.model_hook import ModelHook\n"
                "class CustomHook(ModelHook):\n"
                "    @property\n"
                "    def reproducible(self) -> bool:\n"
                "        return True\n",
                encoding="utf-8",
            )
            local_model_dir = root / "local_model"
            local_model_dir.mkdir()
            settings = _make_settings(
                model=str(local_model_dir),
                model_hooks=[ModelHookConfig(plugin=f"{hook_file}:CustomHook")],
            )
            trial = _DummyTrial()
            with patch("heretic.utils.print") as mock_print:
                create_reproduce_folder(
                    root,
                    settings,
                    dataset_specifications=[],
                    checkpoint_path=root / "missing.jsonl",
                    trial=trial,  # type: ignore[arg-type]
                    uploaded_model_hashes={},
                    include_system_information=False,
                )

            printed = "\n".join(" ".join(str(a) for a in c.args) for c in mock_print.call_args_list)
            self.assertIn("some_external_pkg", printed)

            self.assertTrue((root / "reproduce" / "plugins" / "custom_hook.py").is_file())
            repro_json = json.loads((root / "reproduce" / "reproduce.json").read_text(encoding="utf-8"))
            self.assertEqual(
                repro_json["settings"]["model_hooks"][0]["plugin"],
                "reproduce/plugins/custom_hook.py:CustomHook",
            )

            resolve_reproduction_plugin_paths(repro_json, str(root / "reproduce" / "reproduce.json"))
            resolved_spec = repro_json["settings"]["model_hooks"][0]["plugin"]
            self.assertTrue(resolved_spec.endswith(":CustomHook"))
            self.assertTrue(Path(resolved_spec.rsplit(":", 1)[0]).is_file())


class UnslothBackendGGUFAndSafetensorsTests(unittest.TestCase):
    def _make_backend(self, **backend_overrides) -> tuple[Settings, UnslothBackend]:
        settings = _make_settings(
            model_backend=ModelBackendConfig(plugin="heretic.backends.unsloth.UnslothBackend"),
            backend={"UnslothBackend": backend_overrides},
        )
        return settings, load_model_backend(settings).backend  # type: ignore[return-value]

    def test_quant_match_guard_refuses_16bit_fallback_unless_opted_in(self) -> None:
        settings, backend = self._make_backend(
            gguf_file="model.Q4_K_M.gguf",
            merged_gguf_quant="q8_0",
            allow_16bit_fallback=False,
        )
        save_calls: list[dict] = []

        class _FakeModel:
            def save_pretrained_gguf(self, *args, **kwargs):
                save_calls.append(kwargs)

        wrapper = Model.__new__(Model)
        wrapper.settings = settings
        wrapper.needs_reload = False
        wrapper.tokenizer = SimpleNamespace(chat_template=None)  # type: ignore[assignment]
        wrapper.model = _FakeModel()  # type: ignore[assignment]

        fake_stream_merge = types.ModuleType("unsloth.models.gguf_stream_merge")

        class StreamMergeFallback(RuntimeError):
            pass

        fake_stream_merge.StreamMergeFallback = StreamMergeFallback
        fake_stream_merge.plan_stream_merge = lambda *a, **kw: (None, "q8_0 differs from the source's file type")
        fake_stream_merge.write_stream_merged_gguf = lambda *a, **kw: None
        fake_stream_merge.read_gguf_layout = lambda *a, **kw: {}
        fake_stream_merge._METHOD_FTYPE = {"q4_k_m": 15}
        fake_stream_merge._source_gguf_path = lambda m: (None, "mock")

        with patch.dict(
            sys.modules,
            {
                "unsloth": types.ModuleType("unsloth"),
                "unsloth.models": types.ModuleType("unsloth.models"),
                "unsloth.models.gguf_stream_merge": fake_stream_merge,
            },
        ):
            formats = {f.id: f for f in backend.export_formats(wrapper)}
            self.assertFalse(formats["gguf_lora"].requires_reload_after)
            self.assertFalse(formats["peft_safetensors"].requires_reload_after)
            self.assertFalse(formats["gguf_merged_per_tensor"].requires_reload_after)

            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(RuntimeError, "Refusing 16-bit GGUF merge fallback"):
                    backend.save_modified(wrapper, Path(tmp), "gguf_merged_per_tensor")
                self.assertEqual(save_calls, [])

                _, backend_fb = self._make_backend(
                    gguf_file="model.Q4_K_M.gguf",
                    merged_gguf_quant="q8_0",
                    allow_16bit_fallback=True,
                )
                formats_fb = {f.id: f for f in backend_fb.export_formats(wrapper)}
                self.assertTrue(formats_fb["gguf_merged_per_tensor"].requires_reload_after)
                backend_fb.save_modified(wrapper, Path(tmp), "gguf_merged_per_tensor")
                self.assertEqual(len(save_calls), 1)
                self.assertTrue(wrapper.needs_reload)

    def test_probe_batch_size_bypasses_when_gguf_offloading(self) -> None:
        settings, backend = self._make_backend(
            gguf_file="model.Q4_K_M.gguf",
            offload_layers="auto",
            default_offload_batch_size=6,
        )
        wrapper = Model.__new__(Model)
        wrapper.settings = settings
        wrapper.get_responses = lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("get_responses must not be swept when offloading")
        )  # type: ignore[method-assign]

        self.assertEqual(backend.probe_batch_size(wrapper), 6)

        _, backend_no_offload = self._make_backend(
            gguf_file="model.Q4_K_M.gguf",
            offload_layers="none",
        )
        self.assertIsNone(backend_no_offload.probe_batch_size(wrapper))

        # Safetensors mode never uses packed GGUF layer offloading.
        _, backend_st = self._make_backend(offload_layers="auto")
        self.assertIsNone(backend_st.probe_batch_size(wrapper))

    def test_cross_device_get_residuals_inplace_lora_and_weight_property_never_touched(self) -> None:
        settings, backend = self._make_backend(gguf_file="model.Q4_K_M.gguf", offload_layers="auto")
        lora_mod = _FakeLoRAWrapper(_TrapUnslothGGUFLinear(torch.randn((4, 6))), rank=2)
        ptr_a = lora_mod.lora_A["default"].weight.data_ptr()
        ptr_b = lora_mod.lora_B["default"].weight.data_ptr()
        wrapper = _build_single_layer_wrapper(settings, backend, lora_mod)
        wrapper.hooks = [_FakeDoryHook(heretic_settings=settings, settings=None)]
        wrapper.peft_config = SimpleNamespace(r=2)  # type: ignore[assignment]

        h0 = torch.ones((2, 3, 4), dtype=torch.float16)
        h1 = torch.ones((2, 3, 4), dtype=torch.bfloat16) * 3.0
        wrapper.generate = lambda prompts, **kw: (None, SimpleNamespace(hidden_states=((h0, h1),)))  # type: ignore[method-assign]
        res = wrapper.get_residuals([])
        self.assertEqual(res.shape, (2, 2, 4))
        self.assertTrue(torch.allclose(res[:, 0, :], torch.full((2, 4), 2.0)))
        self.assertTrue(torch.allclose(res[:, 1, :], torch.full((2, 4), 6.0)))

        discovered = wrapper.get_layer_modules(0)
        self.assertIn("attn.o_proj", discovered)

        ablit = Abliteration(
            heretic_settings=settings,
            settings=AbliterationSettings(row_normalization=RowNormalization.NONE),
        )
        ablit.residual_directions = torch.nn.functional.normalize(torch.ones((3, 4)), p=2, dim=1)
        params = AbliterationParams(
            direction_index=0.0,
            weight_distributions={
                "attn.o_proj": WeightDistribution(
                    max_weight=1.0,
                    max_weight_position=0.0,
                    min_weight=1.0,
                    min_weight_distance=1.0,
                )
            },
        )
        ablit.modify_model(Context(settings=settings, model=wrapper), params)
        self.assertEqual(lora_mod.lora_A["default"].weight.data_ptr(), ptr_a)
        self.assertEqual(lora_mod.lora_B["default"].weight.data_ptr(), ptr_b)
        self.assertGreater(lora_mod.lora_B["default"].weight.abs().sum().item(), 0.0)

    def test_3d_moe_expert_guard_skips_3d_keeps_2d(self) -> None:
        custom_targets = default_layer_module_targets()
        custom_targets["mlp.down_proj"].append("mlp.down_proj")
        settings = _make_settings(layer_module_targets=custom_targets)

        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.o_proj = _TrapUnslothGGUFLinear(torch.randn((4, 4)))
        layer.mlp = _FakeMoeExpertsModule()

        wrapper = Model.__new__(Model)
        wrapper.settings = settings
        inner = nn.Module()
        inner.layers = nn.ModuleList([layer])
        wrapper.model = SimpleNamespace(config=SimpleNamespace(hidden_size=4), model=inner)  # type: ignore[assignment]

        with patch("heretic.model.print"):
            mods = wrapper.get_layer_modules(0)
        self.assertIn("attn.o_proj", mods)
        self.assertNotIn("mlp.down_proj", mods)

    def test_ara_succeeds_from_zero_lora_under_no_grad(self) -> None:
        settings, backend = self._make_backend(gguf_file="model.Q4_K_M.gguf", offload_layers="none")
        torch.manual_seed(0)
        trap_base = _TrapUnslothGGUFLinear(torch.randn((4, 6)), bias=torch.randn((4,)))
        lora_mod = _FakeLoRAWrapper(trap_base, rank=2)
        wrapper = _build_single_layer_wrapper(settings, backend, lora_mod)

        ara = ARA(
            heretic_settings=settings,
            settings=ARASettings(lora_rank=2, n_optimization_steps=2, max_iter=5),
        )
        good_in = torch.randn((5, 6))
        bad_in = torch.randn((5, 6)) + 1.0
        ara.good_module_io = [{"attn.o_proj": {0: (good_in, good_in @ trap_base._dense.T + trap_base.bias)}}]
        ara.bad_module_io = [{"attn.o_proj": {0: (bad_in, bad_in @ trap_base._dense.T + trap_base.bias)}}]

        params = ARAParams(
            start_layer_index=0,
            end_layer_index=1,
            preserve_good_behavior_weight=0.5,
            steer_bad_behavior_weight=0.5,
            overcorrect_relative_weight=0.5,
            neighbor_count=2,
        )
        with torch.no_grad():
            ara.modify_model(Context(settings=settings, model=wrapper), params)

        self.assertGreater(lora_mod.lora_A["default"].weight.abs().sum().item(), 0.0)
        self.assertGreater(lora_mod.lora_B["default"].weight.abs().sum().item(), 0.0)

    def test_safetensors_fastmodel_vlm_unwrap_moe_env_and_exports(self) -> None:
        settings, backend = self._make_backend(
            load_in_4bit=True,
            moe_backend="unsloth_triton",
            merged_gguf_quant="q5_k_m",
        )
        self.assertTrue(backend.is_quantized())
        self.assertFalse(backend._is_gguf_mode())

        from_pretrained_calls: list[dict] = []
        get_peft_calls: list[dict] = []
        for_inference_calls: list[str] = []

        fake_tokenizer = SimpleNamespace(name="inner_tokenizer")
        fake_processor = SimpleNamespace(tokenizer=fake_tokenizer, name="vlm_processor")
        fake_loaded_model = nn.Module()
        fake_loaded_model.dtype = torch.bfloat16  # type: ignore[attr-defined]
        fake_loaded_model.save_pretrained = lambda *a, **kw: None  # type: ignore[attr-defined]

        merged_calls: list[tuple[tuple, dict]] = []
        gguf_calls: list[tuple[tuple, dict]] = []
        fake_peft_model = nn.Module()
        fake_peft_model.dtype = torch.bfloat16  # type: ignore[attr-defined]
        fake_peft_model.peft_config = {"default": SimpleNamespace(r=4)}  # type: ignore[attr-defined]
        fake_peft_model.save_pretrained_merged = lambda *a, **kw: merged_calls.append((a, kw))  # type: ignore[attr-defined]
        fake_peft_model.save_pretrained_gguf = lambda *a, **kw: gguf_calls.append((a, kw))  # type: ignore[attr-defined]

        class _FakeFastModel:
            @staticmethod
            def from_pretrained(**kwargs):
                from_pretrained_calls.append(kwargs)
                return fake_loaded_model, fake_processor

            @staticmethod
            def get_peft_model(model, **kwargs):
                get_peft_calls.append(kwargs)
                return fake_peft_model

            @staticmethod
            def for_inference(model):
                for_inference_calls.append("FastModel")
                return model

        class _FakeFastLanguageModel:
            @staticmethod
            def for_inference(model):
                for_inference_calls.append("FastLanguageModel")
                return model

        fake_unsloth = types.ModuleType("unsloth")
        fake_unsloth.FastModel = _FakeFastModel  # type: ignore[attr-defined]
        fake_unsloth.FastLanguageModel = _FakeFastLanguageModel  # type: ignore[attr-defined]

        wrapper = Model.__new__(Model)
        wrapper.settings = settings
        wrapper.backend = backend
        wrapper.hooks = []
        wrapper.hook_entries = []
        wrapper.needs_reload = False

        env_backup = os.environ.pop("UNSLOTH_MOE_BACKEND", None)
        try:
            with patch.dict(sys.modules, {"unsloth": fake_unsloth}):
                bundle = backend.load_model_and_tokenizer(wrapper)
                self.assertEqual(os.environ.get("UNSLOTH_MOE_BACKEND"), "unsloth_triton")
                self.assertIs(bundle.processor, fake_processor)
                self.assertIs(bundle.tokenizer, fake_tokenizer)
                self.assertEqual(from_pretrained_calls[0]["load_in_4bit"], True)
                self.assertEqual(from_pretrained_calls[0]["use_gradient_checkpointing"], False)

                # Qualified language targets should filter out vision_tower/audio_tower and keep
                # finetune_vision_layers=True so Unsloth does not crash in get_peft_regex.
                backend.apply_lora(
                    wrapper,
                    lora_rank=4,
                    target_modules=[
                        "model.language_model.layers.0.self_attn.o_proj",
                        "model.vision_tower.encoder.layers.0.self_attn.o_proj",
                        "model.audio_tower.layers.0.self_attn.o_proj",
                    ],
                )
                self.assertEqual(
                    get_peft_calls[0]["target_modules"],
                    ["model.language_model.layers.0.self_attn.o_proj"],
                )
                self.assertEqual(get_peft_calls[0]["finetune_vision_layers"], True)
                self.assertEqual(get_peft_calls[0]["finetune_audio_layers"], False)
                self.assertEqual(get_peft_calls[0]["use_gradient_checkpointing"], False)

                # Bare leaf targets should set finetune_vision_layers=False.
                backend.apply_lora(wrapper, lora_rank=4, target_modules=["o_proj", "down_proj"])
                self.assertEqual(get_peft_calls[1]["finetune_vision_layers"], False)
        finally:
            if env_backup is None:
                os.environ.pop("UNSLOTH_MOE_BACKEND", None)
            else:
                os.environ["UNSLOTH_MOE_BACKEND"] = env_backup

        # Mode-aware export formats in safetensors mode.
        wrapper.model = fake_peft_model  # type: ignore[assignment]
        formats = {f.id: f for f in backend.export_formats(wrapper)}
        self.assertEqual(
            set(formats.keys()),
            {"peft_safetensors", "gguf_lora", "merged_16bit", "gguf_quantized"},
        )
        self.assertFalse(formats["peft_safetensors"].requires_reload_after)
        self.assertFalse(formats["gguf_lora"].requires_reload_after)
        self.assertTrue(formats["merged_16bit"].requires_reload_after)
        self.assertTrue(formats["gguf_quantized"].requires_reload_after)

        with tempfile.TemporaryDirectory() as tmp:
            wrapper.needs_reload = False
            backend.save_modified(wrapper, Path(tmp) / "m16", "merged_16bit")
            self.assertEqual(merged_calls[0][1]["save_method"], "merged_16bit")
            self.assertTrue(wrapper.needs_reload)

            wrapper.needs_reload = False
            backend.save_modified(wrapper, Path(tmp) / "gguf", "gguf_quantized")
            self.assertEqual(gguf_calls[0][1]["quantization_method"], "q5_k_m")
            self.assertTrue(wrapper.needs_reload)

    def test_fast_dequantize_dispatch_for_quantized_safetensors(self) -> None:
        _, backend = self._make_backend(load_in_4bit=True)
        mod = nn.Module()
        q_weight = nn.Parameter(torch.zeros((4, 3), dtype=torch.uint8), requires_grad=False)
        q_weight.quant_state = {"mock": "nvfp4"}  # type: ignore[attr-defined]
        mod.register_parameter("weight", q_weight)

        expected = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        calls: list[tuple] = []
        fake_ku = types.ModuleType("unsloth.kernels.utils")
        fake_ku.fast_dequantize = lambda W, qs=None: (calls.append((W, qs)), expected.to(torch.bfloat16))[1]

        with patch.dict(
            sys.modules,
            {
                "unsloth": types.ModuleType("unsloth"),
                "unsloth.kernels": types.ModuleType("unsloth.kernels"),
                "unsloth.kernels.utils": fake_ku,
            },
        ):
            out = backend.get_base_weight_fp32(mod)

        self.assertEqual(len(calls), 1)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.allclose(out, expected))

    def test_gguf_offload_none_int8_env_blockswap_apply_lora_and_1d_stub_discovery(self) -> None:
        # 1. Missing unsloth in GGUF mode hints gguf>=0.10.0
        settings_none, backend_none = self._make_backend(
            gguf_file="model.Q4_K_M.gguf",
            offload_layers="none",
        )
        wrapper = Model.__new__(Model)
        wrapper.settings = settings_none
        wrapper.hooks = []
        wrapper.hook_entries = []
        wrapper.needs_reload = False

        with patch.dict(sys.modules, {"unsloth": None}):  # type: ignore[dict-item]
            with self.assertRaisesRegex(ImportError, "gguf>=0\\.10\\.0"):
                backend_none.load_model_and_tokenizer(wrapper)

        # 2. offload_layers="none" -> 0 and UNSLOTH_GGUF_LORA_INT8="0" defaulted in GGUF mode
        from_calls: list[dict] = []
        peft_calls: list[dict] = []
        fake_tok = SimpleNamespace(name="tok")
        fake_loaded = nn.Module()
        fake_loaded.dtype = torch.bfloat16  # type: ignore[attr-defined]
        fake_peft = nn.Module()
        fake_peft.dtype = torch.bfloat16  # type: ignore[attr-defined]
        fake_peft.peft_config = {"default": SimpleNamespace(r=4)}  # type: ignore[attr-defined]

        class _FakeFLM:
            @staticmethod
            def from_pretrained(**kwargs):
                from_calls.append(kwargs)
                return fake_loaded, fake_tok

            @staticmethod
            def get_peft_model(model, **kwargs):
                peft_calls.append(kwargs)
                return fake_peft

            @staticmethod
            def for_inference(model):
                return model

        fake_unsloth = types.ModuleType("unsloth")
        fake_unsloth.FastLanguageModel = _FakeFLM  # type: ignore[attr-defined]
        fake_unsloth.FastModel = _FakeFLM  # type: ignore[attr-defined]

        env_backup = os.environ.pop("UNSLOTH_GGUF_LORA_INT8", None)
        try:
            with patch.dict(sys.modules, {"unsloth": fake_unsloth}):
                backend_none.load_model_and_tokenizer(wrapper)
                self.assertEqual(from_calls[0]["offload_layers"], 0)
                self.assertEqual(os.environ.get("UNSLOTH_GGUF_LORA_INT8"), "0")

                # Non-offloaded GGUF apply_lora uses use_gradient_checkpointing=False and still passes
                # finetune_vision_layers=True for qualified dotted targets (e.g. Gemma 4 GGUF).
                backend_none.apply_lora(
                    wrapper,
                    lora_rank=4,
                    target_modules=["model.layers.0.self_attn.o_proj"],
                )
                self.assertEqual(peft_calls[0]["use_gradient_checkpointing"], False)
                self.assertEqual(peft_calls[0]["finetune_vision_layers"], True)

                # 3. Offloaded GGUF apply_lora passes finetune_vision_layers=True (dotted targets)
                #    and use_gradient_checkpointing="unsloth"
                settings_off, backend_off = self._make_backend(
                    gguf_file="model.Q4_K_M.gguf",
                    offload_layers=14,
                )
                wrapper_off = Model.__new__(Model)
                wrapper_off.settings = settings_off
                wrapper_off.hooks = []
                wrapper_off.hook_entries = []
                wrapper_off.model = fake_loaded  # type: ignore[assignment]
                backend_off.apply_lora(
                    wrapper_off,
                    lora_rank=4,
                    target_modules=["model.layers.0.self_attn.o_proj"],
                )
                self.assertEqual(peft_calls[1]["use_gradient_checkpointing"], "unsloth")
                self.assertEqual(peft_calls[1]["finetune_vision_layers"], True)
        finally:
            if env_backup is None:
                os.environ.pop("UNSLOTH_GGUF_LORA_INT8", None)
            else:
                os.environ["UNSLOTH_GGUF_LORA_INT8"] = env_backup

        # 4. Model._is_2d_modifiable_module() accepts BlockSwap 1D/empty stub with dequantize_weight
        class _BlockSwapOffloadedStub(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.in_features = 16
                self.out_features = 16
                self.weight_packed = nn.Parameter(torch.empty((0,), dtype=torch.uint8), requires_grad=False)

            @property
            def weight(self) -> Tensor:
                raise AssertionError(".weight must not be touched on offloaded stub")

            def dequantize_weight(self, dtype: torch.dtype | None = None) -> Tensor:
                return torch.zeros((16, 16), dtype=dtype or torch.float32)

        self.assertTrue(Model._is_2d_modifiable_module(_BlockSwapOffloadedStub()))


if __name__ == "__main__":
    unittest.main()
