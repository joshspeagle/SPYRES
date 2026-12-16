# SPDX-License-Identifier: GPL-3.0-or-later
"""Condition-outcome tests for ``spyres.cli``, ``__init__``, and dispatch."""

from __future__ import annotations

import builtins
import io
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
    captured = capsys.readouterr()
    assert "spyres diff" in captured.err


def test_dev_extra_unavailable_reports_install_hint_and_exits_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing ``[dev]`` extra prints guidance for subcommands."""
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
    for subcmd in ("harness", "dashboard"):
        rc = cli.main([subcmd, "--help"])
        assert rc == 1
        err = capsys.readouterr().err
        assert f"'spyres {subcmd}' requires the [dev] extra" in err


def test_harness_and_dashboard_file_not_found_return_exit_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing checkout raises ``FileNotFoundError`` mapped to exit 1."""
    from spyres.testing.dashboard import dashboard
    from spyres.testing.harness.cli import harness as cli_harness

    def raise_missing(_argv: list[str]) -> int:
        raise FileNotFoundError("missing checkout")

    monkeypatch.setattr(cli_harness, "harness_main", raise_missing)
    monkeypatch.setattr(dashboard, "dashboard_main", raise_missing)

    assert cli.main(["harness", "list"]) == 1
    assert "requires a SPYRES checkout manifest" in capsys.readouterr().err

    assert cli.main(["dashboard", "check"]) == 1
    assert "requires a SPYRES checkout" in capsys.readouterr().err


def test_cli_version_trace_and_no_subcommand_paths(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check ``--version``, ``trace`` delegation, and bare invocation help."""
    from spyres.data import fetch
    from spyres.testing.harness.cli import trace as cli_trace

    monkeypatch.setattr(
        fetch,
        "load_upstream_reference",
        lambda: type("Ref", (), {"summary_line": lambda self: "MESA 26.4.1"})(),
    )
    assert cli.main(["--version"]) == 0
    assert "MESA 26.4.1" in capsys.readouterr().out

    captured_args: list[list[str]] = []

    def fake_trace(args: list[str]) -> int:
        captured_args.append(args)
        return 0

    monkeypatch.setattr(cli_trace, "trace_main", fake_trace)
    assert cli.main(["trace", "star"]) == 0
    assert captured_args == [["star"]]

    assert cli.main([]) == 2
    assert "SPYRES command-line utilities" in capsys.readouterr().err


def test_top_level_module_getattr_and_dispatch_validation() -> None:
    """Verify PEP 562 lazy lookup and ``_dispatch`` helpers/errors."""
    assert (
        spyres.__getattr__("get_numerics_mode") is _dispatch.get_numerics_mode
    )
    with pytest.raises(AttributeError, match="has no attribute"):
        spyres.__getattr__("not_a_real_spyres_member")

    with pytest.raises(ValueError, match="must be 'strict' or 'fast'"):
        _dispatch.validate_numerics_mode("turbo")

    class _Cycle:
        pass

    obj = _Cycle()
    arr = np.array([obj], dtype=object)
    assert _dispatch._contains_jax_value(arr) is False
    cyc: list[object] = []
    cyc.append(cyc)
    assert _dispatch._contains_jax_value(cyc) is False
    assert _dispatch.is_jax_input(jnp.asarray([1.0])) is True
    assert _dispatch.as_c_f64([[1, 2], [3, 4]]).tolist() == [1.0, 2.0, 3.0, 4.0]
    with pytest.raises(ValueError, match="Invalid backend"):
        _dispatch.resolve_backend("invalid", 1.0)  # type: ignore[arg-type]
    with _dispatch.numerics_mode_context("fast") as mode:
        assert mode == "fast"
        assert _dispatch.get_numerics_mode() == "fast"
    assert _dispatch.get_numerics_mode() == "strict"

    stream = io.StringIO()
    old_argv = sys.argv
    try:
        sys.argv = ["spyres"]
        assert isinstance(pathlib.Path(cli.__file__), pathlib.Path)
        assert stream.getvalue() == ""
    finally:
        sys.argv = old_argv
