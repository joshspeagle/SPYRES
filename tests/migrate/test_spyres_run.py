# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the user-facing ``spyres run <config_or_work_dir>`` CLI (#1828)."""

from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
import sys
import textwrap
import types
from typing import Any

import pytest

from spyres import cli
from spyres import run as run_cli
from spyres.extras import hook_is_active

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]


def _write_file(path: pathlib.Path, content: str) -> pathlib.Path:
    """Write UTF-8 text to ``path``, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")
    return path


def _base_config_toml(
    *,
    suite: str = "star",
    arithmetic: str = "strict",
    extras_block: str = "",
    policy_block: str = "",
    extra_sections: str = "",
) -> str:
    """Build a minimal valid ``spyres-config/1`` TOML document."""
    return (
        'schema = "spyres-config/1"\n\n'
        "[run]\n"
        f'suite = "{suite}"\n'
        'physics = "mesa-26.4.1"\n'
        f'arithmetic = "{arithmetic}"\n'
        'backend = "rust"\n\n'
        f"{extras_block}{policy_block}{extra_sections}"
    )


def _sample_run_record() -> dict[str, Any]:
    """Return a minimal 15-key ``spyres-run-record/1`` dict with findings."""
    return {
        "schema": "spyres-run-record/1",
        "spyres_version": "0.2.0",
        "mesa_release": "26.4.1",
        "strict_numerics": True,
        "config_digest_sha256": "0" * 64,
        "policy": {
            "mode": "warn",
            "strict_config": False,
            "strict_notes": False,
            "acknowledged_ids": [],
            "config_path": None,
        },
        "inputs": [],
        "triggered_warnings": [
            {
                "id": "CFG-RTW-002:controls.varcontrol_target",
                "rule": "CFG-RTW-002",
                "subject": "controls.varcontrol_target",
                "class": "runtime_write",
                "severity": "warn",
                "stage": "stage_1",
                "message": "override applied during run",
                "sources": [
                    {
                        "file": "extras:hook",
                        "line": 12,
                        "namelist": "controls",
                    }
                ],
                "details": {"actor": "extras:test", "model_number": 3},
                "acknowledged": False,
            },
            {
                "id": "CFG-RTW-003:controls.max_timestep@evolve_init",
                "rule": "CFG-RTW-003",
                "subject": "controls.max_timestep@evolve_init",
                "class": "runtime_write",
                "severity": "note",
                "stage": "stage_1",
                "message": "internal write noted",
                "sources": [],
                "details": {"count": 2, "site_id": "evolve:init"},
                "acknowledged": False,
            },
        ],
        "warnings_emitted": [],
        "warnings_acknowledged": [],
        "stale_acknowledgements": [],
        "runtime_overrides": [],
        "internal_write_notes": [],
        "errors": [],
        "provenance": {},
    }


def test_spyres_run_cli_never_imports_spyres_testing(
    tmp_path: pathlib.Path,
) -> None:
    """``src/spyres/run.py`` has zero static or runtime spyres.testing refs."""
    import ast

    run_src = (REPO_ROOT / "src" / "spyres" / "run.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(run_src, filename="src/spyres/run.py")
    static_bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "spyres.testing" or alias.name.startswith(
                    "spyres.testing."
                ):
                    static_bad.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "spyres.testing" or mod.startswith("spyres.testing."):
                static_bad.append(mod)
    assert not static_bad, f"forbidden static imports: {static_bad}"

    cfg = _write_file(
        tmp_path / "spyres.toml",
        _base_config_toml(
            extras_block=(
                '[extras]\nlanguage = "rust"\nhandler = "my_crate::MyExtras"\n'
            )
        ),
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    probe = textwrap.dedent(
        f"""
        import sys
        from spyres import cli
        rc_help = 0
        try:
            cli.main(["run", "--help"])
        except SystemExit as exc:
            rc_help = int(exc.code or 0)
        rc_err = cli.main(["run", {str(cfg)!r}])
        bad = sorted(
            name for name in sys.modules
            if name == "spyres.testing" or name.startswith("spyres.testing.")
        )
        assert rc_help == 0, rc_help
        assert rc_err == 1, rc_err
        assert not bad, f"forbidden spyres.testing imports: {{bad}}"
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_broken_python_handler_spec_cli_fails_closed(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Deliberately broken ``pkg.mod:factory`` exits 1 before engine import."""
    monkeypatch.setattr(
        run_cli,
        "_import_rust_module",
        lambda: (_ for _ in ()).throw(AssertionError("must abort pre-run")),
    )
    cfg = _write_file(
        tmp_path / "broken" / "spyres.toml",
        _base_config_toml(
            suite="rsp",
            extras_block=(
                "[extras]\n"
                'language = "python"\n'
                'handler = "missing_pkg.missing_mod:missing_factory"\n'
            ),
        ),
    )
    rc = cli.main(["run", str(cfg)])
    err = capsys.readouterr().err
    assert rc == 1
    assert str(cfg) in err
    assert "missing_pkg.missing_mod:missing_factory" in err
    assert "failed to import module" in err


def test_unported_fortran_stub_top_level_and_stage_refuse_before_engine(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Refuse top-level and per-stage ``unported_fortran_stub`` configs."""

    def _boom() -> Any:
        raise AssertionError("spyres._rust must not be imported on refusal")

    monkeypatch.setattr(run_cli, "_import_rust_module", _boom)

    top_cfg = _write_file(
        tmp_path / "top" / "spyres.toml",
        _base_config_toml(
            extras_block=(
                "[extras]\n"
                'language = "rust"\n'
                'status = "unported_fortran_stub"\n'
                'fortran_source = "src/run_star_extras.f90"\n'
                'detected_hooks = ["extras_check_model", "other_wind"]\n'
                'stub_path = "extras/star_extras_stub.rs"\n'
            )
        ),
    )
    rc = cli.main(["run", str(top_cfg)])
    err = capsys.readouterr().err
    assert rc == 1
    assert str(top_cfg) in err
    assert "[extras]" in err
    assert "src/run_star_extras.f90" in err
    assert "extras_check_model" in err
    assert "other_wind" in err
    assert "extras/star_extras_stub.rs" in err

    stage_cfg = _write_file(
        tmp_path / "stage" / "spyres.toml",
        _base_config_toml(
            extra_sections=(
                "[[stages]]\n"
                'name = "stage_1"\n'
                'handoff = "fresh"\n\n'
                "[stages.extras]\n"
                'language = "rust"\n'
                'status = "unported_fortran_stub"\n'
                'fortran_source = "src/custom_extras.f90"\n'
                'detected_hooks = ["other_torque"]\n'
                'stub_path = "extras/torque_stub.rs"\n'
            )
        ),
    )
    rc = cli.main(["run", str(stage_cfg)])
    err = capsys.readouterr().err
    assert rc == 1
    assert str(stage_cfg) in err
    assert "[[stages]][0].extras" in err
    assert "src/custom_extras.f90" in err
    assert "other_torque" in err
    assert "extras/torque_stub.rs" in err


def test_missing_rust_handler_refuses_with_required_diagnostic_fields(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing Rust handler aborts with path, table, handler, and build step."""
    monkeypatch.setattr(
        run_cli,
        "_import_rust_module",
        lambda: (_ for _ in ()).throw(AssertionError("must abort pre-run")),
    )
    cfg = _write_file(
        tmp_path / "rust_cfg" / "spyres.toml",
        _base_config_toml(
            extras_block=(
                "[extras]\n"
                'language = "rust"\n'
                'handler = "my_project::CoreDragExtras"\n'
            )
        ),
    )
    rc = cli.main(["run", str(cfg)])
    err = capsys.readouterr().err
    assert rc == 1
    assert str(cfg) in err
    assert "[extras]" in err
    assert "my_project::CoreDragExtras" in err
    assert "spyres._rust does not load external Rust crates dynamically" in err
    assert "cargo build --release" in err
    assert "language = 'python'" in err

    stage_cfg = _write_file(
        tmp_path / "rust_stage" / "spyres.toml",
        _base_config_toml(
            extra_sections=(
                "[[stages]]\n"
                'name = "s1"\n'
                'handoff = "fresh"\n\n'
                "[stages.extras]\n"
                'language = "rust"\n'
                'status = "active"\n'
                'handler = "user_crate::StageHook"\n'
            )
        ),
    )
    rc = cli.main(["run", str(stage_cfg)])
    err = capsys.readouterr().err
    assert rc == 1
    assert str(stage_cfg) in err
    assert "[[stages]][0].extras" in err
    assert "user_crate::StageHook" in err


def test_python_extras_loader_uses_direct_handler_and_checks_errors(
    tmp_path: pathlib.Path,
) -> None:
    """Valid Python handlers pass directly using hook_is_active probing."""
    pkg = tmp_path / "user_extras_pkg"
    _write_file(pkg / "__init__.py", "")
    _write_file(
        pkg / "hooks.py",
        """
        from spyres.extras import AsteroExtras, BinaryExtras, StarExtras

        class MyStarExtras(StarExtras):
            wants_star_model = True

            def __init__(self):
                self.seen = 0

            def extras_finish_step(self, model):
                self.seen += 1
                return None

        class MyBinaryExtras(BinaryExtras):
            def finish_step(self, binary_system):
                return "keep_going"

        class MyAsteroExtras(AsteroExtras):
            def set_param(self, model, name, val):
                return None

            def set_constraint_value(self, model, name):
                return 0.0

        class AsteroCheckModelExtras(AsteroExtras):
            def extras_check_model(self, model):
                return "keep_going"

        class UnwiredStarExtras(StarExtras):
            def other_neu(self, model):
                return None

        class UnwiredAsteroInheritedExtras(AsteroExtras):
            def set_param(self, model, name, val):
                return None

            def set_constraint_value(self, model, name):
                return 0.0

            def other_neu(self, model):
                return None

        class BadSigStarExtras(StarExtras):
            def extras_finish_step(self, model, extra_required):
                return None

        class IncompleteAsteroExtras(AsteroExtras):
            def set_param(self, model, name, val):
                return None

        def make_star():
            return MyStarExtras()

        def make_binary():
            return MyBinaryExtras()

        def make_astero():
            return MyAsteroExtras()

        def make_astero_check_model():
            return AsteroCheckModelExtras()

        def make_unwired():
            return UnwiredStarExtras()

        def make_unwired_astero():
            return UnwiredAsteroInheritedExtras()

        def make_bad_sig():
            return BadSigStarExtras()

        def make_incomplete_astero():
            return IncompleteAsteroExtras()

        def make_wrong_type():
            return object()

        NOT_CALLABLE = 123
        """,
    )

    cfg_path = tmp_path / "spyres.toml"
    star_loaded = run_cli.validate_config_extras(
        {
            "run": {"suite": "rsp"},
            "extras": {
                "language": "python",
                "handler": "user_extras_pkg.hooks:make_star",
            },
        },
        cfg_path,
        search_paths=[tmp_path],
    )
    assert star_loaded is not None
    assert star_loaded.suite == "star"
    assert not hasattr(star_loaded, "proxy")
    assert hook_is_active(star_loaded.handler, "extras_finish_step")
    assert hook_is_active(star_loaded.handler, "wants_star_model")
    assert not hook_is_active(star_loaded.handler, "extras_controls")
    assert not hook_is_active(star_loaded.handler, "other_cgrav")
    assert star_loaded.handler.extras_finish_step({}) is None  # type: ignore[union-attr]

    bin_loaded = run_cli.validate_config_extras(
        {
            "run": {"suite": "binary"},
            "extras": {
                "language": "python",
                "handler": "user_extras_pkg.hooks:make_binary",
            },
        },
        cfg_path,
        search_paths=[tmp_path],
    )
    assert bin_loaded is not None
    assert bin_loaded.suite == "binary"
    assert hook_is_active(bin_loaded.handler, "finish_step")
    assert not hook_is_active(bin_loaded.handler, "check_model")

    astero_loaded = run_cli.validate_config_extras(
        {
            "run": {"suite": "astero"},
            "extras": {
                "language": "python",
                "handler": "user_extras_pkg.hooks:make_astero",
            },
        },
        cfg_path,
        search_paths=[tmp_path],
    )
    assert astero_loaded is not None
    assert astero_loaded.suite == "astero"
    assert hook_is_active(astero_loaded.handler, "set_param")
    assert hook_is_active(astero_loaded.handler, "set_constraint_value")
    assert not hook_is_active(astero_loaded.handler, "extras_controls")

    astero_cm_loaded = run_cli.validate_config_extras(
        {
            "run": {"suite": "astero"},
            "star_job": {"astero_just_call_my_extras_check_model": True},
            "extras": {
                "language": "python",
                "handler": "user_extras_pkg.hooks:make_astero_check_model",
            },
        },
        cfg_path,
        search_paths=[tmp_path],
    )
    assert astero_cm_loaded is not None
    assert astero_cm_loaded.suite == "astero"
    assert not hook_is_active(astero_cm_loaded.handler, "set_param")
    assert hook_is_active(astero_cm_loaded.handler, "extras_check_model")

    for suite, spec, expected_substr in [
        ("star", "no_such_module_xyz:make_star", "failed to import module"),
        ("star", "user_extras_pkg.hooks:missing_fn", "has no attribute"),
        ("star", "user_extras_pkg.hooks:NOT_CALLABLE", "is not callable"),
        ("star", "user_extras_pkg.hooks:make_wrong_type", "factory returned"),
        ("binary", "user_extras_pkg.hooks:make_star", "BinaryExtras"),
        ("star", "user_extras_pkg.hooks:make_bad_sig", "incompatible"),
        (
            "astero",
            "user_extras_pkg.hooks:make_incomplete_astero",
            "set_constraint_value",
        ),
        ("star", "user_extras_pkg.hooks:make_unwired", "other_neu"),
        ("astero", "user_extras_pkg.hooks:make_unwired_astero", "other_neu"),
    ]:
        with pytest.raises(run_cli.RunConfigError, match=expected_substr):
            run_cli.validate_config_extras(
                {
                    "run": {"suite": suite},
                    "extras": {"language": "python", "handler": spec},
                },
                cfg_path,
                search_paths=[tmp_path],
            )

    with pytest.raises(run_cli.RunConfigError, match="conflicting active"):
        run_cli.validate_config_extras(
            {
                "run": {"suite": "star"},
                "extras": {
                    "language": "python",
                    "handler": "user_extras_pkg.hooks:make_star",
                },
                "stages": [
                    {
                        "name": "s1",
                        "extras": {
                            "language": "python",
                            "handler": "user_extras_pkg.hooks:make_binary",
                        },
                    }
                ],
            },
            cfg_path,
            search_paths=[tmp_path],
        )


def test_run_config_dispatches_all_suites_and_enforces_policy(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dispatch calls run_*_config with expected kwargs and updates record."""
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def _make_fake(label: str) -> Any:
        def _fake(*args: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append((label, args, kwargs))
            out_dir = pathlib.Path(args[1])
            rec = _sample_run_record()
            rec_path = out_dir / "run_record.json"
            rec_path.write_text(json.dumps(rec), encoding="utf-8")
            return {
                "passed": True,
                "termination_code": "max_age",
                "total_steps": 4,
                "run_record_path": str(rec_path),
                "run_record_json": json.dumps(rec),
            }

        return _fake

    fake_rust = types.SimpleNamespace(
        run_star_config=_make_fake("star"),
        run_binary_config=_make_fake("binary"),
        run_astero_config=_make_fake("astero"),
    )
    monkeypatch.setattr(run_cli, "_import_rust_module", lambda: fake_rust)

    # Directory containing spyres.toml runs directly without converting.
    star_dir = tmp_path / "star_work"
    _write_file(
        star_dir / "spyres.toml",
        _base_config_toml(
            suite="star",
            arithmetic="fast",
            policy_block=(
                "[policy]\n"
                'mode = "warn"\n'
                'acknowledge = ["CFG-RTW-002:controls.varcontrol_target"]\n'
            ),
        ),
    )
    star_out = tmp_path / "star_out"
    stderr_buf = io.StringIO()
    report, rc = run_cli.run_config(
        star_dir,
        out_dir=star_out,
        max_steps=5,
        write_profiles=False,
        verbose_notes=True,
        stderr=stderr_buf,
    )
    assert rc == 0
    assert report["converted"] is False
    assert report["numerics_mode"] == "fast"
    assert calls[-1][0] == "star"
    assert calls[-1][2]["inputs_base_dir"] == str(star_dir.resolve())
    assert calls[-1][2]["numerics_mode"] == "fast"
    assert calls[-1][2]["write_profiles"] is False
    saved = json.loads((star_out / "run_record.json").read_text("utf-8"))
    assert len(saved["warnings_acknowledged"]) == 1
    assert saved["triggered_warnings"][0]["details"]["actor"] == "extras:test"
    assert "CFG-RTW-003" in stderr_buf.getvalue()

    # Strict mode fails on unacknowledged warn; --quiet-warnings hides banner.
    quiet_buf = io.StringIO()
    _rep2, rc2 = run_cli.run_config(
        star_dir / "spyres.toml",
        out_dir=tmp_path / "star_strict",
        strict_config=True,
        acknowledge=["CFG-OVR-002:controls.nope"],
        quiet_warnings=True,
        stderr=quiet_buf,
    )
    assert rc2 == 1
    assert quiet_buf.getvalue() == ""
    strict_rec = json.loads(
        (tmp_path / "star_strict" / "run_record.json").read_text("utf-8")
    )
    assert strict_rec["stale_acknowledgements"] == ["CFG-OVR-002:controls.nope"]

    # Strict notes fails on unacknowledged CFG-RTW-003 even when warn is acked.
    _rep3, rc3 = run_cli.run_config(
        star_dir / "spyres.toml",
        out_dir=tmp_path / "star_notes",
        strict_notes=True,
        stderr=io.StringIO(),
    )
    assert rc3 == 1

    # Binary and astero dispatch correctly.
    bin_cfg = _write_file(
        tmp_path / "bin" / "spyres.toml", _base_config_toml(suite="binary")
    )
    _rep_b, rc_b = run_cli.run_config(
        bin_cfg,
        out_dir=tmp_path / "bin_out",
        max_steps=3,
        stderr=io.StringIO(),
    )
    assert rc_b == 0
    assert calls[-1][0] == "binary"
    assert calls[-1][2]["max_steps"] == 3

    ast_cfg = _write_file(
        tmp_path / "ast" / "spyres.toml", _base_config_toml(suite="astero")
    )
    _rep_a, rc_a = run_cli.run_config(
        ast_cfg,
        out_dir=tmp_path / "ast_out",
        stderr=io.StringIO(),
    )
    assert rc_a == 0
    assert calls[-1][0] == "astero"
    from spyres.extras.astero import DefaultAsteroWorkExtras

    assert isinstance(calls[-1][2]["extras"], DefaultAsteroWorkExtras)
    ast_rec = json.loads(
        (tmp_path / "ast_out" / "run_record.json").read_text("utf-8")
    )
    assert ast_rec["extras"] == {"language": "none", "handler": None}


def test_raw_mesa_work_dir_auto_converts_and_refuses_custom_fortran_extras(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw directories convert via convert_case; custom extras refuse run."""
    work_dir = tmp_path / "raw_case"
    work_dir.mkdir()
    _write_file(
        work_dir / "inlist",
        """
        &star_job
        /
        &controls
          max_model_number = 2
        /
        """,
    )
    called: list[str] = []

    def _fake_star(*args: Any, **kwargs: Any) -> dict[str, Any]:
        called.append(args[0])
        out_dir = pathlib.Path(args[1])
        rec = _sample_run_record()
        rec["triggered_warnings"] = []
        rec_path = out_dir / "run_record.json"
        rec_path.write_text(json.dumps(rec), encoding="utf-8")
        return {
            "passed": True,
            "termination_code": "max_model_number",
            "total_steps": 2,
            "run_record_path": str(rec_path),
            "run_record_json": json.dumps(rec),
        }

    monkeypatch.setattr(
        run_cli,
        "_import_rust_module",
        lambda: types.SimpleNamespace(run_star_config=_fake_star),
    )

    out_dir = tmp_path / "raw_out"
    report, rc = run_cli.run_config(
        work_dir,
        out_dir=out_dir,
        suite="star",
        stderr=io.StringIO(),
    )
    assert rc == 0
    assert report["converted"] is True
    assert (out_dir / "spyres.toml").is_file()
    assert (out_dir / "spyres.provenance.toml").is_file()
    assert len(called) == 1

    # Raw directory with custom Fortran extras refuses before Rust runs.
    stub_dir = tmp_path / "raw_with_extras"
    _write_file(stub_dir / "inlist", "&star_job\n/\n&controls\n/\n")
    _write_file(
        stub_dir / "src" / "run_star_extras.f90",
        """
        module run_star_extras
          implicit none
          contains
          subroutine my_custom_hook(id, ierr)
            integer, intent(in) :: id
            integer, intent(out) :: ierr
            ierr = 0
          end subroutine my_custom_hook
        end module run_star_extras
        """,
    )
    with pytest.raises(run_cli.RunConfigError, match=r"unmigrated|unported"):
        run_cli.run_config(
            stub_dir,
            out_dir=tmp_path / "stub_out",
            suite="star",
            stderr=io.StringIO(),
        )
    assert len(called) == 1


def test_capped_abnormal_termination_still_exits_nonzero(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--max-steps`` does not mask abnormal termination codes."""
    cfg = _write_file(tmp_path / "spyres.toml", _base_config_toml())
    rec = _sample_run_record()
    rec["triggered_warnings"] = []

    def _fail_run(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "passed": False,
            "termination_code": "min_timestep_limit",
            "total_steps": 1,
            "run_record_path": None,
            "run_record_json": json.dumps(rec),
        }

    monkeypatch.setattr(
        run_cli,
        "_import_rust_module",
        lambda: types.SimpleNamespace(run_star_config=_fail_run),
    )
    _rep, rc = run_cli.run_config(
        cfg,
        out_dir=tmp_path / "out",
        max_steps=5,
        stderr=io.StringIO(),
    )
    assert rc == 1


def test_policy_rejects_wildcard_acknowledgement(
    tmp_path: pathlib.Path,
) -> None:
    """Wildcard acknowledgements in ``[policy]`` or CLI fail loudly."""
    cfg = _write_file(
        tmp_path / "spyres.toml",
        _base_config_toml(policy_block='[policy]\nacknowledge = ["CFG-*"]\n'),
    )
    with pytest.raises(run_cli.RunConfigError, match=r"wildcard|CFG-"):
        run_cli.run_config(cfg, out_dir=tmp_path / "out")


def test_default_astero_work_extras_all_branches() -> None:
    """``DefaultAsteroWorkExtras`` covers all stock ``astero/work`` hooks."""
    import math

    from spyres.extras.astero import (
        STAR_GET_HISTORY_OUTPUT,
        DefaultAsteroWorkExtras,
    )

    handler = DefaultAsteroWorkExtras()
    assert hook_is_active(handler, "set_param")
    assert hook_is_active(handler, "set_constraint_value")
    assert not hook_is_active(handler, "extras_controls")

    snap: dict[str, Any] = {
        "Y_frac_he3": 1.0e-4,
        "Z_div_X_solar": 0.02293,
        "Y_depends_on_Z": False,
        "dYdZ": 1.4,
        "Y0": 0.248,
        "f0_ov_div_f_ov": 0.5,
        "initial_he3": 2.7e-5,
    }
    assert handler.set_param(snap, "initial_mass", 1.1) == {
        "new_mass": 1.1,
        "relax_initial_mass": True,
        "initial_mass": 1.1,
    }
    y_upd = handler.set_param(snap, "initial_Y", 0.28)
    assert y_upd is not None
    assert y_upd["initial_he3"] == pytest.approx(2.8e-5)
    assert y_upd["initial_he4"] == pytest.approx(0.28 - 2.8e-5)
    assert y_upd["set_uniform_initial_composition"] is True

    feh_fixed = handler.set_param(snap, "initial_FeH", 0.0)
    assert feh_fixed is not None
    assert feh_fixed["initial_h1"] == pytest.approx(
        (1.0 - 0.27) / (1.0 + 0.02293)
    )
    assert feh_fixed["initial_h2"] == 0.0
    assert "initial_he3" not in feh_fixed

    snap_dep = dict(snap, Y_depends_on_Z=True)
    feh_dep = handler.set_param(snap_dep, "initial_FeH", 0.1)
    assert feh_dep is not None
    z_div_x = 0.02293 * math.pow(10.0, 0.1)
    c_val = 1.0 + z_div_x * (1.0 + 1.4)
    y_exp = (0.248 + z_div_x * (1.4 + 0.248)) / c_val
    assert feh_dep["initial_h1"] == pytest.approx((1.0 - 0.248) / c_val)
    assert feh_dep["initial_he3"] == pytest.approx(1.0e-4 * y_exp)
    assert feh_dep["initial_he4"] == pytest.approx(y_exp - 1.0e-4 * y_exp)

    assert handler.set_param(snap, "alpha", 1.9) == {"mixing_length_alpha": 1.9}
    assert handler.set_param(snap, "f_ov", 0.02) == {
        "overshoot_scheme(1)": "exponential",
        "overshoot_zone_type(1)": "any",
        "overshoot_zone_loc(1)": "any",
        "overshoot_bdy_loc(1)": "any",
        "overshoot_f(1)": 0.02,
        "overshoot_f0(1)": 0.01,
    }
    assert handler.set_param(snap, "f_ov", 0.0) == {
        "overshoot_scheme(1)": "",
        "overshoot_zone_type(1)": "",
        "overshoot_zone_loc(1)": "",
        "overshoot_bdy_loc(1)": "",
        "overshoot_f(1)": 0.0,
        "overshoot_f0(1)": 0.0,
    }
    with pytest.raises(ValueError, match="invalid name in set_param"):
        handler.set_param(snap, "unknown_param", 1.0)
    with pytest.raises(KeyError, match="Y_frac_he3"):
        handler.set_param({}, "initial_Y", 0.28)

    rsun = 6.957e10
    csnap: dict[str, Any] = {
        "surface_h1": 0.70,
        "surface_he3": 1.0e-4,
        "surface_he4": 0.2799,
        "Z_div_X_solar": 0.02,
        "mixing_type": [1, 1, 0, 0],
        "r": [1.0 * rsun, 0.71 * rsun, 0.69 * rsun, 0.1 * rsun],
        "Rsun": rsun,
    }
    z_over_x = 0.02 / 0.70
    assert handler.set_constraint_value(csnap, "M_H") == pytest.approx(
        math.log10(z_over_x / 0.02)
    )
    assert handler.set_constraint_value(
        csnap, "surface_Z_div_X"
    ) == pytest.approx(z_over_x)
    assert handler.set_constraint_value(csnap, "surface_He") == pytest.approx(
        0.28
    )
    assert handler.set_constraint_value(csnap, "Rcz") == pytest.approx(0.71)
    assert (
        handler.set_constraint_value(csnap, "log_L") == STAR_GET_HISTORY_OUTPUT
    )

    csnap_no_cz = dict(csnap, mixing_type=[0, 0, 0, 0])
    with pytest.raises(ValueError, match=r"no convective-zone base.*#2098"):
        handler.set_constraint_value(csnap_no_cz, "Rcz")


def test_default_astero_work_extras_requires_rust_math(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_exp10`` and ``_log10`` fail loudly without ``spyres._rust``."""
    import sys

    import spyres
    from spyres.extras.astero import DefaultAsteroWorkExtras

    monkeypatch.delitem(spyres.__dict__, "_rust", raising=False)
    monkeypatch.setitem(sys.modules, "spyres._rust", None)
    handler = DefaultAsteroWorkExtras()
    snap: dict[str, Any] = {
        "Y_frac_he3": 1.0e-4,
        "Z_div_X_solar": 0.02293,
        "Y_depends_on_Z": False,
        "initial_he3": 2.7e-5,
    }
    with pytest.raises(ImportError):
        handler.set_param(snap, "initial_FeH", 0.0)
    csnap: dict[str, Any] = {
        "surface_h1": 0.70,
        "surface_he3": 1.0e-4,
        "surface_he4": 0.2799,
        "Z_div_X_solar": 0.02,
    }
    with pytest.raises(ImportError):
        handler.set_constraint_value(csnap, "M_H")
