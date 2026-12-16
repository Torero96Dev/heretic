# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from heretic import main as heretic_main


class PredefinedActionExitTests(unittest.TestCase):
    def test_predefined_model_action_failure_exits_nonzero(self) -> None:
        grad_before = torch.is_grad_enabled()
        with tempfile.TemporaryDirectory() as tmp:
            repro_info = {
                "version": "4",
                "settings": {
                    "model": "dummy/model",
                    "batch_size": 1,
                    "response_prefix": "",
                    "study_checkpoint_dir": tmp,
                    "trial_index": 0,
                    "model_action": "save",
                    "save_directory": str(Path(tmp) / "out"),
                    "export_strategy": "adapter",
                },
                "parameters": {},
                "scores": [],
            }

            class _FakeModifier:
                parameters_class = SimpleNamespace(from_dict=lambda d: d)

                def render_trial_parameters(self, trial):
                    return {}

                def reset_model(self, ctx):
                    return None

                def modify_model(self, ctx, params):
                    return None

            fake_model = SimpleNamespace(
                dtype=torch.float32,
                export_formats=lambda: [
                    SimpleNamespace(
                        id="adapter",
                        title="Adapter",
                        requires_reload_after=False,
                        warning=None,
                    )
                ],
                save_modified=lambda *a, **kw: (_ for _ in ()).throw(
                    RuntimeError("simulated disk full")
                ),
            )
            fake_mod_entry = SimpleNamespace(
                modifier=_FakeModifier(),
                config=SimpleNamespace(plugin="dummy:Mod", instance_name=None),
                name="FakeMod",
            )
            repro_path = str(Path(tmp) / "reproduce.json")

            try:
                with (
                    patch.object(
                        sys,
                        "argv",
                        ["heretic", "--reproduce", repro_path],
                    ),
                    patch.object(heretic_main, "load_reproduction_information", return_value=repro_info),
                    patch.object(heretic_main, "resolve_reproduction_plugin_paths"),
                    patch.object(heretic_main, "check_environment", return_value=True),
                    patch.object(heretic_main, "Model", return_value=fake_model),
                    patch.object(heretic_main, "load_and_init_modifiers", return_value=[fake_mod_entry]),
                    patch.object(
                        heretic_main,
                        "Evaluator",
                        return_value=SimpleNamespace(
                            get_objective_names=lambda: [],
                            get_objective_directions=lambda: [],
                        ),
                    ),
                    patch.object(heretic_main, "obtain_export_format", return_value=SimpleNamespace(id="adapter", requires_reload_after=False)),
                    patch.object(heretic_main, "print"),
                ):
                    with self.assertRaises(SystemExit) as cm:
                        heretic_main.run()
                    self.assertEqual(cm.exception.code, 1)
            finally:
                torch.set_grad_enabled(grad_before)


if __name__ == "__main__":
    unittest.main()
