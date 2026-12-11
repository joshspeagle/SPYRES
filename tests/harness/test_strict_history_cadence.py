# SPDX-License-Identifier: GPL-3.0-or-later
"""Strict harness runs never set the every-step history override.

The Rust ``history_interval_override`` writes a history row on every step.
It is a diagnostic of the trace instrument with no upstream counterpart:
MESA ``26.4.1`` writes a row only when ``do_one_check_model`` latches
``need_to_update_history_now`` (``star/private/do_one_utils.f90:534``).
The override is set exactly when ``respect_intervals`` is false
(``StarLogsOptions::from_target``), so every strict harness and
``case-run`` path must pass ``respect_intervals=True``.
"""

from __future__ import annotations

import ast
import pathlib
import re

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
HARNESS_DIR = REPO_ROOT / "src" / "spyres" / "testing" / "harness"
HARNESS_CLI = HARNESS_DIR / "cli" / "harness.py"
HARNESS_RUNNER = HARNESS_DIR / "harness_runner.py"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


def _function(path: pathlib.Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {path.name}")


def _calls(tree: ast.AST, name: str) -> list[ast.Call]:
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        callee = func.attr if isinstance(func, ast.Attribute) else None
        if isinstance(func, ast.Name):
            callee = func.id
        if callee == name:
            out.append(node)
    return out


def test_harness_cli_calls_pass_respect_intervals_true_literal() -> None:
    tree = ast.parse(HARNESS_CLI.read_text(encoding="utf-8"))
    for name in ("run_case_with_diagnostic", "evaluate_case_record"):
        calls = _calls(tree, name)
        assert calls, f"no call to {name} in the harness CLI"
        for call in calls:
            kw = {k.arg: k.value for k in call.keywords}
            value = kw.get("respect_intervals")
            assert isinstance(value, ast.Constant), (name, call.lineno)
            assert value.value is True, (name, call.lineno)


def test_harness_cli_exposes_no_every_step_history_option() -> None:
    text = HARNESS_CLI.read_text(encoding="utf-8")
    assert "--respect-intervals" not in text
    assert "--no-respect-intervals" not in text


def test_run_case_with_diagnostic_defaults_to_respecting_intervals() -> None:
    fn = _function(HARNESS_RUNNER, "run_case_with_diagnostic")
    names = [a.arg for a in fn.args.kwonlyargs]
    default = fn.args.kw_defaults[names.index("respect_intervals")]
    assert isinstance(default, ast.Constant)
    assert default.value is True


def test_traced_worker_forwards_respect_intervals_flag() -> None:
    fn = _function(HARNESS_RUNNER, "_run_traced_worker")
    src = ast.get_source_segment(HARNESS_RUNNER.read_text(encoding="utf-8"), fn)
    assert src is not None
    assert re.search(
        r"if respect_intervals:\s*\n\s*cmd\.append\(\"--respect-intervals\"\)",
        src,
    )


def test_case_run_harness_mode_uses_strict_harness_command() -> None:
    text = (WORKFLOWS / "case-run.yml").read_text(encoding="utf-8")
    block = text.split("harness)\n", 1)[1].split(";;", 1)[0]
    assert "spyres harness run" in block
    assert "--numerics-mode strict" in block


def test_case_run_trace_mode_respects_intervals_by_default() -> None:
    text = (WORKFLOWS / "case-run.yml").read_text(encoding="utf-8")
    inputs = text.split("respect_intervals:\n", 1)[1].split("\n\n", 1)[0]
    assert re.search(r"^\s*default:\s*true\s*$", inputs, re.MULTILINE)
