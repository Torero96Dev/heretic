# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
from torch import Tensor
from torch.nn import Linear, Module, ModuleList

from heretic.model import Model
from heretic.model_hook import ModelHook

HIDDEN_SIZE = 4
POSITIONS = 3


class FakeModel(Model):
    """
    A Model whose "transformer" is a stack of linear layers that are invoked
    in a configurable order, bypassing model loading entirely.
    """

    def __init__(
        self,
        n_layers: int,
        invocation_order: list[int],
        batch_size: int,
        *,
        use_residual_hooks: bool = False,
        hooks: list[ModelHook] | None = None,
        flatten_layers: set[int] | None = None,
        extra_unrouted_module: bool = False,
    ) -> None:
        # Deliberately does not call super().__init__(), which loads a real model.
        torch.manual_seed(0)
        self.layers = ModuleList(
            Linear(HIDDEN_SIZE, HIDDEN_SIZE) for _ in range(n_layers)
        )
        self.unused_proj = (
            Linear(HIDDEN_SIZE, HIDDEN_SIZE) if extra_unrouted_module else None
        )
        self.invocation_order = invocation_order
        self.flatten_layers = flatten_layers or set()
        self.extra_unrouted_module = extra_unrouted_module
        self.settings = cast(
            Any,
            SimpleNamespace(
                batch_size=batch_size,
                offload_outputs_to_cpu=False,
                use_residual_hooks=use_residual_hooks,
            ),
        )
        self._use_residual_hooks = use_residual_hooks
        self.hooks = hooks or []
        self.hook_entries = []
        self.model = cast(
            Any,
            SimpleNamespace(
                config=SimpleNamespace(hidden_size=HIDDEN_SIZE),
                model=SimpleNamespace(layers=self.layers),
            ),
        )
        # The (layer index, input, output) of every layer invocation,
        # at the last position, recorded independently of any hooks.
        self.trace: list[tuple[int, Tensor, Tensor]] = []
        self.last_full_activation_bytes: int = 0

    def get_layers(self) -> ModuleList:
        return self.layers

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        if self.extra_unrouted_module and layer_index == 0 and self.unused_proj is not None:
            return {"mlp.down_proj": [self.layers[layer_index], self.unused_proj]}
        return {"proj": [self.layers[layer_index]]}

    def _tokenize_prompts(self, prompts: Any) -> Any:
        # Preserve float prompt values in shape (batch_size, POSITIONS) so
        # _default_get_module_io reads batch_size and sequence_length cleanly.
        ids = (
            torch.tensor(prompts, dtype=torch.float32)
            .reshape(-1, 1)
            .expand(-1, POSITIONS)
            .clone()
        )
        return {"input_ids": ids}

    def _generate_inputs(self, inputs: Any, **kwargs: Any) -> Any:
        prompt_vals = cast(Tensor, inputs["input_ids"])[:, :1].unsqueeze(-1)
        hidden = prompt_vals + torch.randn(1, POSITIONS, HIDDEN_SIZE)
        self.last_full_activation_bytes = hidden.untyped_storage().nbytes()
        hidden_states = [hidden]

        with torch.no_grad():
            for layer_index in self.invocation_order:
                if layer_index in self.flatten_layers:
                    bsz, seq_len, hdim = hidden.shape
                    output_2d = self.layers[layer_index](hidden.reshape(-1, hdim))
                    output = output_2d.reshape(bsz, seq_len, hdim)
                else:
                    output = self.layers[layer_index](hidden)
                self.trace.append(
                    (
                        layer_index,
                        hidden[:, -1].detach().clone(),
                        output[:, -1].detach().clone(),
                    )
                )
                hidden = output
                hidden_states.append(hidden)

        if kwargs.get("output_hidden_states"):
            return SimpleNamespace(hidden_states=(tuple(hidden_states),))
        return SimpleNamespace(hidden_states=None)

    def generate(self, prompts: Any, **kwargs: Any) -> Any:
        inputs = self._tokenize_prompts(prompts)
        outputs = self._generate_inputs(inputs, **kwargs)
        return inputs, outputs


def expected_io(model: FakeModel, layer_index: int) -> tuple[Tensor, Tensor]:
    # Every invocation of the layer across batches, concatenated in invocation order.
    invocations = [entry for entry in model.trace if entry[0] == layer_index]
    return (
        torch.cat([inp for _, inp, _ in invocations], dim=0),
        torch.cat([out for _, _, out in invocations], dim=0),
    )


class ModuleIOTests(unittest.TestCase):
    def _check(self, n_layers: int, invocation_order: list[int]) -> None:
        prompts = cast(Any, [0.0, 1.0, 2.0])
        model = FakeModel(n_layers, invocation_order, batch_size=8)

        module_io = model.get_module_io(prompts)

        self.assertEqual(len(module_io), n_layers)
        for layer_index in range(n_layers):
            self.assertEqual(list(module_io[layer_index]), ["proj"])
            self.assertEqual(list(module_io[layer_index]["proj"]), [0])
            inp, out = module_io[layer_index]["proj"][0]
            expected_input, expected_output = expected_io(model, layer_index)
            # Every invocation must be captured, in invocation order.
            self.assertEqual(
                inp.shape[0], len(prompts) * invocation_order.count(layer_index)
            )
            self.assertTrue(torch.equal(inp, expected_input))
            self.assertTrue(torch.equal(out, expected_output))
            # Each captured pair must be a genuine sample of the module's behavior.
            self.assertTrue(torch.allclose(model.layers[layer_index](inp), out))

        # The hooks must not outlive the call.
        for layer in model.layers:
            self.assertEqual(len(layer._forward_hooks), 0)

    def test_sequential_layers(self) -> None:
        self._check(4, [0, 1, 2, 3])

    def test_looped_layers(self) -> None:
        # The layout used by Dory: input layers, looped layers, output layers.
        self._check(4, [0, 1, 2, 1, 2, 3])

    def test_three_loops(self) -> None:
        self._check(3, [0, 1, 1, 1, 2])

    def test_looped_first_and_last_layers(self) -> None:
        self._check(2, [0, 1, 0, 1])

    def test_batched_looped_layers(self) -> None:
        # 5 prompts with batch size 2 gives batches of 2, 2, and 1 prompts.
        prompts = cast(Any, [0.0, 1.0, 2.0, 3.0, 4.0])
        model = FakeModel(4, [0, 1, 2, 1, 2, 3], batch_size=2)

        module_io = model.get_module_io_batched(prompts)

        self.assertEqual(len(module_io), 4)
        for layer_index, invocations in enumerate([1, 2, 2, 1]):
            inp, out = module_io[layer_index]["proj"][0]
            expected_input, expected_output = expected_io(model, layer_index)
            self.assertEqual(inp.shape[0], len(prompts) * invocations)
            self.assertTrue(torch.equal(inp, expected_input))
            self.assertTrue(torch.equal(out, expected_output))

    def test_looped_2d_flattened_moe_projection(self) -> None:
        prompts = cast(Any, [0.0, 1.0, 2.0])
        model = FakeModel(
            3,
            [0, 1, 1, 2],
            batch_size=8,
            flatten_layers={1},
        )

        module_io = model.get_module_io(prompts)

        inp, out = module_io[1]["proj"][0]
        expected_input, expected_output = expected_io(model, 1)
        self.assertEqual(inp.shape, (len(prompts) * 2, HIDDEN_SIZE))
        self.assertTrue(torch.equal(inp, expected_input))
        self.assertTrue(torch.equal(out, expected_output))
        self.assertTrue(torch.allclose(model.layers[1](inp), out))

    def test_unrouted_module_in_sparse_layer_omitted_without_empty_cat(self) -> None:
        prompts = cast(Any, [0.0, 1.0])
        model = FakeModel(
            2,
            [0, 1, 0, 1],
            batch_size=8,
            extra_unrouted_module=True,
        )

        module_io = model.get_module_io(prompts)

        self.assertEqual(list(module_io[0]["mlp.down_proj"].keys()), [0])
        inp, out = module_io[0]["mlp.down_proj"][0]
        self.assertEqual(inp.shape[0], len(prompts) * 2)
        self.assertEqual(out.shape[0], len(prompts) * 2)

    def test_compact_storage_release_and_hook_cleanup_on_exception(self) -> None:
        prompts = cast(Any, [0.0, 1.0])
        # Single pass so captured tensor is 1 slice (no torch.cat), directly testing copy=True release.
        model = FakeModel(2, [0, 1], batch_size=8)
        module_io = model.get_module_io(prompts)
        inp, out = module_io[0]["proj"][0]
        self.assertLess(inp.untyped_storage().nbytes(), model.last_full_activation_bytes)
        self.assertLess(out.untyped_storage().nbytes(), model.last_full_activation_bytes)

        def failing_generate_inputs(inputs: Any, **kwargs: Any) -> Any:
            raise RuntimeError("boom")

        model._generate_inputs = failing_generate_inputs  # type: ignore[method-assign]
        with self.assertRaisesRegex(RuntimeError, "boom"):
            model.get_module_io(prompts)

        for layer in model.layers:
            self.assertEqual(len(layer._forward_hooks), 0)


class ResidualTests(unittest.TestCase):
    def test_sequential_layers(self) -> None:
        prompts = cast(Any, [0.0, 1.0, 2.0])
        model = FakeModel(4, [0, 1, 2, 3], batch_size=8)

        residuals = model.get_residuals(prompts)

        # (prompt, embeddings + layers, component)
        self.assertEqual(residuals.shape, (3, 5, HIDDEN_SIZE))
        for layer_index in range(4):
            self.assertTrue(
                torch.equal(residuals[:, layer_index + 1], model.trace[layer_index][2])
            )

    def test_looped_layers_are_rejected(self) -> None:
        # Unmapped looped models produce one residual state per layer execution, which
        # would silently misalign layers and residuals unless a ModelHook maps them.
        for use_hooks in (False, True):
            with self.subTest(use_residual_hooks=use_hooks):
                model = FakeModel(
                    4,
                    [0, 1, 2, 1, 2, 3],
                    batch_size=8,
                    use_residual_hooks=use_hooks,
                )
                with self.assertRaisesRegex(
                    NotImplementedError, "7 hidden states, but 5 were expected"
                ):
                    model.get_residuals(cast(Any, [0.0, 1.0, 2.0]))

    def test_looped_layers_succeed_with_transform_residuals_hook(self) -> None:
        class _PoolLoopedHook(ModelHook):
            @property
            def reproducible(self) -> bool:
                return True

            def transform_residuals(
                self,
                model_wrapper: Model,
                residuals: Tensor,
            ) -> Tensor:
                self.seen_shape = residuals.shape
                return torch.stack(
                    [
                        residuals[:, 0],  # emb
                        residuals[:, 1],  # layer 0
                        0.5 * (residuals[:, 2] + residuals[:, 4]),  # pooled layer 1
                        0.5 * (residuals[:, 3] + residuals[:, 5]),  # pooled layer 2
                        residuals[:, 6],  # layer 3
                    ],
                    dim=1,
                )

        for use_hooks in (False, True):
            with self.subTest(use_residual_hooks=use_hooks):
                hook = _PoolLoopedHook(heretic_settings=cast(Any, SimpleNamespace()), settings=None)
                model = FakeModel(
                    4,
                    [0, 1, 2, 1, 2, 3],
                    batch_size=8,
                    use_residual_hooks=use_hooks,
                    hooks=[hook],
                )
                residuals = model.get_residuals(cast(Any, [0.0, 1.0, 2.0]))
                self.assertEqual(residuals.shape, (3, 5, HIDDEN_SIZE))


if __name__ == "__main__":
    unittest.main()
