# SPDX-License-Identifier: GPL-3.0-or-later
"""Single-condition tests for ``spyres.cli``, ``__init__``, and dispatch."""

from __future__ import annotations

import builtins
import pathlib
import sys

import jax.numpy as jnp
import numpy as np
import pytest

import spyres
from spyres import _dispatch, cli


def test_diff_arg_parser_unknown_subcommand_exits_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rejecting an unknown ``spyres diff`` subcommand exits with code 1."""
    with pytest.raises(SystemExit) as exc:
        cli.main(["diff", "unknown-cmd"])
    assert exc.value.code == 1
    assert "spyres diff" in capsys.readouterr().err


@pytest.mark.parametrize("subcmd", ["harness", "dashboard"])
def test_dev_subcommand_without_testing_extra_exits_one_with_hint(
    subcmd: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing ``[dev]`` extra prints install guidance and returns code 1."""
    real_import = builtins.__import__

    def fake_import(
        name: str,
        globals_ns: dict[str, object] | None = None,
        locals_ns: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name.startswith("spyres.testing"):
            raise ImportError("no testing extra")
        return real_import(name, globals_ns, locals_ns, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    rc = cli.main([subcmd, "--help"])
    assert rc == 1
    assert (
        f"'spyres {subcmd}' requires the [dev] extra" in capsys.readouterr().err
    )


def test_harness_without_checkout_manifest_exits_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """FileNotFoundError from harness maps to exit code 1 with hint."""
    from spyres.testing.harness.cli import harness as cli_harness

    def raise_missing(_argv: list[str]) -> int:
        raise FileNotFoundError("missing checkout")

    monkeypatch.setattr(cli_harness, "harness_main", raise_missing)
    assert cli.main(["harness", "list"]) == 1
    assert "requires a SPYRES checkout manifest" in capsys.readouterr().err


def test_dashboard_without_checkout_exits_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """FileNotFoundError from dashboard maps to exit code 1 with hint."""
    from spyres.testing.dashboard import dashboard

    def raise_missing(_argv: list[str]) -> int:
        raise FileNotFoundError("missing checkout")

    monkeypatch.setattr(dashboard, "dashboard_main", raise_missing)
    assert cli.main(["dashboard", "check"]) == 1
    assert "requires a SPYRES checkout" in capsys.readouterr().err


def test_cli_version_flag_prints_reference_summary_and_exits_zero(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--version`` prints upstream reference summary and exits 0."""
    from spyres.data import fetch

    monkeypatch.setattr(
        fetch,
        "load_upstream_reference",
        lambda: type("Ref", (), {"summary_line": lambda self: "MESA 26.4.1"})(),
    )
    assert cli.main(["--version"]) == 0
    assert "MESA 26.4.1" in capsys.readouterr().out


def test_cli_trace_subcommand_forwards_args_to_trace_main(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``spyres trace <args>`` delegates remaining argv to trace_main."""
    from spyres.testing.harness.cli import trace as cli_trace

    captured_args: list[list[str]] = []

    def fake_trace(args: list[str]) -> int:
        captured_args.append(args)
        return 0

    monkeypatch.setattr(cli_trace, "trace_main", fake_trace)
    assert cli.main(["trace", "star"]) == 0
    assert captured_args == [["star"]]


def test_cli_with_no_subcommand_prints_help_and_exits_two(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Bare ``spyres`` invocation writes top-level help and exits 2."""
    assert cli.main([]) == 2
    assert "SPYRES command-line utilities" in capsys.readouterr().err


def test_spyres_getattr_known_symbol_returns_export() -> None:
    """PEP 562 lookup resolves lazy top-level API attributes."""
    assert (
        spyres.__getattr__("get_numerics_mode") is _dispatch.get_numerics_mode
    )


def test_spyres_getattr_unknown_symbol_raises_attribute_error() -> None:
    """PEP 562 lookup raises AttributeError for nonexistent exports."""
    with pytest.raises(AttributeError, match="has no attribute"):
        spyres.__getattr__("not_a_real_spyres_member")


def test_validate_numerics_mode_with_invalid_name_raises_value_error() -> None:
    """Unsupported numerics mode raises ValueError."""
    with pytest.raises(ValueError, match="must be 'strict' or 'fast'"):
        _dispatch.validate_numerics_mode("turbo")


def test_contains_jax_value_with_cyclic_and_object_arrays_returns_false() -> (
    None
):
    """Cycle guard and object-array traversal terminate safely with False."""

    class _Obj:
        pass

    arr = np.array([_Obj()], dtype=object)
    assert _dispatch._contains_jax_value(arr) is False
    cyc: list[object] = []
    cyc.append(cyc)
    assert _dispatch._contains_jax_value(cyc) is False


def test_is_jax_input_with_jax_array_returns_true() -> None:
    """JAX DeviceArray inputs are detected as JAX values."""
    assert _dispatch.is_jax_input(jnp.asarray([1.0])) is True


def test_as_c_f64_flattens_nested_list_in_c_contiguous_order() -> None:
    """as_c_f64 converts nested lists into contiguous float64 buffer."""
    assert _dispatch.as_c_f64([[1, 2], [3, 4]]).tolist() == [
        1.0,
        2.0,
        3.0,
        4.0,
    ]


def test_resolve_backend_with_unknown_backend_raises_value_error() -> None:
    """resolve_backend rejects unrecognized backend strings."""
    with pytest.raises(ValueError, match="Invalid backend"):
        _dispatch.resolve_backend("invalid", 1.0)  # type: ignore[arg-type]


def test_numerics_mode_context_restores_strict_mode_on_exit() -> None:
    """Context manager sets fast mode inside block and restores strict mode."""
    with _dispatch.numerics_mode_context("fast") as mode:
        assert mode == "fast"
        assert _dispatch.get_numerics_mode() == "fast"
    assert _dispatch.get_numerics_mode() == "strict"


def test_cli_module_exposes_valid_file_path_when_argv_set(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI module exposes valid __file__ without stderr output on import."""
    old_argv = sys.argv
    try:
        sys.argv = ["spyres"]
        assert isinstance(pathlib.Path(cli.__file__), pathlib.Path)
        assert capsys.readouterr().err == ""
    finally:
        sys.argv = old_argv
