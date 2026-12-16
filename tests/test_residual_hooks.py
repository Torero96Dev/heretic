# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import Tensor, nn

from heretic.config import Settings
from heretic.model import Model
from heretic.model_hook import ModelHook
from heretic.utils import generate_reproduce_json


def _make_settings(**overrides) -> Settings:
    model = overrides.pop("model", "dummy/model")
    seed = overrides.pop("seed", 42)
    with patch.object(sys, "argv", ["heretic"]):
        return Settings(model=model, seed=seed, **overrides)


class _DummyLayer(nn.Module):
    def __init__(self, delta: float, *, as_tuple: bool = False) -> None:
        super().__init__()
        self.delta = delta
        self.as_tuple = as_tuple

    def forward(self, hidden_states: Tensor | None = None, **kwargs):
        if hidden_states is None:
            hidden_states = kwargs["hidden_states"]
        out = hidden_states + self.delta
        return (out, None) if self.as_tuple else out


def _make_hook_wrapper(
    settings: Settings,
    layers: nn.ModuleList,
    *,
    hooks: list[ModelHook] | None = None,
) -> Model:
    wrapper = Model.__new__(Model)
    wrapper.settings = settings
    wrapper.hooks = hooks or []
    wrapper.hook_entries = []
    inner = nn.Module()
    inner.layers = layers
    wrapper.model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=4),
        model=inner,
    )  # type: ignore[assignment]
    wrapper.get_layers = lambda: layers  # type: ignore[method-assign]
    return wrapper


class ResidualHookTests(unittest.TestCase):
    def test_reproduce_json_omits_false_and_preserves_true_use_residual_hooks(self) -> None:
        trial = SimpleNamespace(user_attrs={"parameters": {}, "scores": []})
        raw_default = generate_reproduce_json(
            _make_settings(use_residual_hooks=False),
            trial,  # type: ignore[arg-type]
            timestamp="2026-12-16T12:00:00",
            uploaded_model_hashes={},
            include_system_information=False,
        )
        self.assertNotIn("use_residual_hooks", json.loads(raw_default)["settings"])

        raw_enabled = generate_reproduce_json(
            _make_settings(use_residual_hooks=True),
            trial,  # type: ignore[arg-type]
            timestamp="2026-12-16T12:00:00",
            uploaded_model_hashes={},
            include_system_information=False,
        )
        self.assertTrue(json.loads(raw_enabled)["settings"]["use_residual_hooks"])

    def test_auto_fallback_on_none_hidden_states_and_latching(self) -> None:
        layers = nn.ModuleList([_DummyLayer(1.0), _DummyLayer(2.0, as_tuple=True)])
        wrapper = _make_hook_wrapper(_make_settings(offload_outputs_to_cpu=True), layers)

        calls: list[dict] = []

        def fake_generate(prompts, **kwargs):
            calls.append(kwargs)
            x = torch.ones((2, 3, 4), dtype=torch.float16)
            if kwargs.get("output_hidden_states"):
                return None, SimpleNamespace(hidden_states=None)
            h = layers[0](x)
            h = layers[1](h)[0]
            return None, SimpleNamespace(hidden_states=None)

        wrapper.generate = fake_generate  # type: ignore[method-assign]

        # Batch 0 triggers fallback and re-runs once via hooks (so batch 0 is not dropped).
        res0 = wrapper.get_residuals([])
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0]["output_hidden_states"])
        self.assertFalse(calls[1]["output_hidden_states"])
        self.assertEqual(res0.shape, (2, 3, 4))
        self.assertTrue(torch.allclose(res0[:, 0, :], torch.full((2, 4), 1.0)))
        self.assertTrue(torch.allclose(res0[:, 1, :], torch.full((2, 4), 2.0)))
        self.assertTrue(torch.allclose(res0[:, 2, :], torch.full((2, 4), 4.0)))

        # Batch 1 uses latched `_use_residual_hooks = True` immediately (only 1 generate call).
        res1 = wrapper.get_residuals([])
        self.assertEqual(len(calls), 3)
        self.assertFalse(calls[2]["output_hidden_states"])
        self.assertEqual(res1.shape, (2, 3, 4))

    def test_explicit_use_residual_hooks_opt_in(self) -> None:
        layers = nn.ModuleList([_DummyLayer(5.0)])
        wrapper = _make_hook_wrapper(_make_settings(use_residual_hooks=True), layers)
        calls: list[dict] = []

        def fake_generate(prompts, **kwargs):
            calls.append(kwargs)
            layers[0](torch.ones((1, 2, 4)))
            return None, SimpleNamespace(hidden_states=None)

        wrapper.generate = fake_generate  # type: ignore[method-assign]
        res = wrapper.get_residuals([])
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0]["output_hidden_states"])
        self.assertEqual(res.shape, (1, 2, 4))
        self.assertTrue(torch.allclose(res[:, 1, :], torch.full((1, 4), 6.0)))

    def test_kwargs_only_layer0_looped_layers_and_transform_residuals(self) -> None:
        class _ScaleHook(ModelHook):
            @property
            def reproducible(self) -> bool:
                return True

            def transform_residuals(self, model_wrapper: Model, residuals: Tensor) -> Tensor:
                assert residuals.shape[1] == 4
                collapsed = torch.stack(
                    [
                        residuals[:, 0],
                        0.5 * (residuals[:, 1] + residuals[:, 3]),
                        residuals[:, 2],
                    ],
                    dim=1,
                )
                return collapsed * 2.0

        layers = nn.ModuleList([_DummyLayer(1.0), _DummyLayer(2.0)])
        settings = _make_settings(use_residual_hooks=True)
        wrapper = _make_hook_wrapper(settings, layers, hooks=[_ScaleHook(heretic_settings=settings, settings=None)])

        def fake_looped_kwargs_generate(prompts, **kwargs):
            # Pass hidden_states via kwargs only, and invoke layer 0 twice (Dory-style loop).
            h = torch.ones((2, 3, 4), dtype=torch.float32)
            h = layers[0](hidden_states=h)
            h = layers[1](hidden_states=h)
            layers[0](hidden_states=h)
            return None, SimpleNamespace()

        wrapper.generate = fake_looped_kwargs_generate  # type: ignore[method-assign]
        res = wrapper.get_residuals([])
        # Embedding recorded ONCE (not twice on loop 2) + 3 layer executions -> collapsed to 3 states.
        self.assertEqual(res.shape, (2, 3, 4))
        self.assertTrue(torch.allclose(res[:, 0, :], torch.full((2, 4), 2.0)))
        self.assertTrue(torch.allclose(res[:, 1, :], torch.full((2, 4), 7.0)))
        self.assertTrue(torch.allclose(res[:, 2, :], torch.full((2, 4), 8.0)))

    def test_unmapped_looped_layers_rejected_via_hooks(self) -> None:
        layers = nn.ModuleList([_DummyLayer(1.0), _DummyLayer(2.0)])
        settings = _make_settings(use_residual_hooks=True)
        wrapper = _make_hook_wrapper(settings, layers, hooks=[])

        def fake_looped_kwargs_generate(prompts, **kwargs):
            h = torch.ones((2, 3, 4), dtype=torch.float32)
            h = layers[0](hidden_states=h)
            h = layers[1](hidden_states=h)
            layers[0](hidden_states=h)
            return None, SimpleNamespace()

        wrapper.generate = fake_looped_kwargs_generate  # type: ignore[method-assign]
        with self.assertRaisesRegex(
            NotImplementedError, "4 hidden states, but 3 were expected"
        ):
            wrapper.get_residuals([])

    def test_in_hook_slice_releases_storage_and_handles_4d_streams(self) -> None:
        layers = nn.ModuleList([_DummyLayer(0.0)])
        wrapper = _make_hook_wrapper(
            _make_settings(use_residual_hooks=True, offload_outputs_to_cpu=False),
            layers,
        )
        full_4d = torch.arange(2 * 6 * 3 * 4, dtype=torch.float32).reshape(2, 6, 3, 4)

        def fake_4d_generate(prompts, **kwargs):
            layers[0](full_4d)
            return None, SimpleNamespace()

        wrapper.generate = fake_4d_generate  # type: ignore[method-assign]
        res = wrapper.get_residuals([])
        expected = full_4d[:, -1].mean(dim=1)
        self.assertEqual(res.shape, (2, 2, 4))
        self.assertTrue(torch.allclose(res[:, 0, :], expected))
        self.assertLess(res.untyped_storage().nbytes(), full_4d.untyped_storage().nbytes())
        self.assertNotEqual(res.data_ptr(), full_4d.data_ptr())

    def test_hook_cleanup_on_exception(self) -> None:
        layers = nn.ModuleList([_DummyLayer(1.0), _DummyLayer(2.0)])
        wrapper = _make_hook_wrapper(_make_settings(use_residual_hooks=True), layers)

        def failing_generate(prompts, **kwargs):
            raise RuntimeError("boom")

        wrapper.generate = failing_generate  # type: ignore[method-assign]
        with self.assertRaisesRegex(RuntimeError, "boom"):
            wrapper.get_residuals([])

        self.assertEqual(len(layers[0]._forward_pre_hooks), 0)
        for layer in layers:
            self.assertEqual(len(layer._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
