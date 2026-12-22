# SPDX-License-Identifier: GPL-3.0-or-later
"""Live PyO3 tests for `_rust.GyreMesa` and `GyreInMesaStarExtras` (#170)."""

from __future__ import annotations

import math
import pathlib
from typing import Any

import pytest

from spyres import _rust
from spyres.extras import FieldReadable
from spyres.testing.harness import runner_paths
from tests import case_extras
from tests.case_extras import rsp_extras, star_extras
from tests.case_extras._helpers import require_field


def test_gyre_mesa_error_paths(tmp_path: pathlib.Path) -> None:
    """`GyreMesa` raises `RuntimeError` on bad inputs or calls pre-model."""
    with pytest.raises(RuntimeError, match="failed to read GYRE input file"):
        _rust.GyreMesa(str(tmp_path / "missing_gyre.in"))

    bad_in = tmp_path / "bad_gyre.in"
    bad_in.write_text("not_a_namelist", encoding="utf-8")
    with pytest.raises(RuntimeError, match="GYRE:"):
        _rust.GyreMesa(str(bad_in))

    ms_dir = runner_paths.resolve_case_dir("star", "gyre_in_mesa_ms")
    gyre = _rust.GyreMesa(str(ms_dir / "gyre.in"))
    gyre.set_mesa_constants("mesa")
    with pytest.raises(RuntimeError, match="GYRE:"):
        gyre.get_modes(0)


def test_gyre_mesa_wd_l1_adiabatic_inverse_and_modes(
    tmp_path: pathlib.Path,
) -> None:
    """`GyreMesa` solves `l=1` `INVERSE` adiabatic g-modes on a WD handle."""
    wd_dir = runner_paths.resolve_case_dir("star", "gyre_in_mesa_wd")
    captured: dict[str, Any] = {}

    class _HandleCaptureProbe:
        wants_star_model = True

        def extras_after_evolve(self, state: dict[str, Any]) -> None:
            captured["handle"] = state["star_model"]

    _rust.trace_star_case(
        str(wd_dir),
        str(tmp_path / "wd_cap"),
        max_steps_per_stage=1,
        skip_optional=True,
        allow_unsupported_controls=False,
        extras=_HandleCaptureProbe(),
    )
    handle = captured["handle"]

    gyre = _rust.GyreMesa(str(wd_dir / "gyre.in"))
    gyre.set_mesa_constants("mesa")
    gyre.set_model(handle, False, False, False)
    modes = gyre.get_modes(1)

    assert len(modes) >= 1
    for n_pg, (freq_re, freq_im) in modes:
        assert n_pg < 0
        assert freq_re > 0.0
        assert freq_im == 0.0


def test_gyre_in_mesa_ms_live_handler_and_profile_due_flag(
    tmp_path: pathlib.Path,
) -> None:
    """`GyreInMesaStarExtras` steps cleanly and reads accurate snapshot flags.

    Verifies the `#170` fix for `steps=0`: `build_star_snapshot` always
    exposes `need_to_save_profiles_now` (`False` outside post-solve checks,
    True on step 1 finish with `profile_interval=100`, `False` on step 2),
    and `GyreInMesaStarExtras` solves `l=0` nonadiabatic modes on step 2.
    """
    ms_dir = runner_paths.resolve_case_dir("star", "gyre_in_mesa_ms")
    observed_flags: list[tuple[str, int, bool]] = []

    class _RecordingGyreExtras(star_extras.GyreInMesaStarExtras):
        def extras_startup(self, state: FieldReadable, restart: bool) -> None:
            observed_flags.append(
                (
                    "extras_startup",
                    int(require_field(state, "model_number")),
                    bool(require_field(state, "need_to_save_profiles_now")),
                )
            )
            super().extras_startup(state, restart)

        def extras_start_step(self, state: FieldReadable) -> str:
            observed_flags.append(
                (
                    "extras_start_step",
                    int(require_field(state, "model_number")),
                    bool(require_field(state, "need_to_save_profiles_now")),
                )
            )
            return "keep_going"

        def extras_check_model(self, state: FieldReadable) -> str:
            observed_flags.append(
                (
                    "extras_check_model",
                    int(require_field(state, "model_number")),
                    bool(require_field(state, "need_to_save_profiles_now")),
                )
            )
            return "keep_going"

        def extras_finish_step(self, state: FieldReadable) -> str:
            observed_flags.append(
                (
                    "extras_finish_step",
                    int(require_field(state, "model_number")),
                    bool(require_field(state, "need_to_save_profiles_now")),
                )
            )
            return super().extras_finish_step(state)

        def extras_after_evolve(self, state: FieldReadable) -> None:
            observed_flags.append(
                (
                    "extras_after_evolve",
                    int(require_field(state, "model_number")),
                    bool(require_field(state, "need_to_save_profiles_now")),
                )
            )
            super().extras_after_evolve(state)

    handler = _RecordingGyreExtras()
    rep = _rust.trace_star_case(
        str(ms_dir),
        str(tmp_path / "ms_out"),
        max_steps_per_stage=2,
        skip_optional=True,
        allow_unsupported_controls=False,
        extras=handler,
    )

    assert int(rep["total_steps"]) == 2
    assert observed_flags == [
        ("extras_startup", 0, False),
        ("extras_start_step", 0, False),
        ("extras_check_model", 1, True),
        ("extras_finish_step", 1, True),
        ("extras_start_step", 1, False),
        ("extras_check_model", 2, False),
        ("extras_finish_step", 2, False),
        ("extras_after_evolve", 2, False),
    ]
    assert handler.gyre is None
    assert len(handler.calls) == 1
    call_model, modes = handler.calls[0]
    assert call_model == 2
    assert len(modes) >= 1
    expected_written = min(len(modes), 2)
    assert handler.num_results == expected_written
    assert len(handler.ixtra1) == expected_written
    assert len(handler.xtra1) == expected_written
    assert len(handler.xtra2) == expected_written
    assert len(handler.xtra3) == expected_written
    for freq_re, freq_im in (m[1] for m in modes):
        assert freq_re > 0.0
        assert freq_im != 0.0

    with pytest.raises(NotImplementedError, match="eigenfunction"):
        handler._process_mode(
            {"x_ctrl": [2.0e-4, 1.0e99], "x_logical_ctrl": [False, True]},
            2,
            1,
            2.0e-4,
            -1.0e-9,
        )


def test_gyre_mesa_get_modes_full_eigenfunctions(
    tmp_path: pathlib.Path,
) -> None:
    """`get_modes_full` returns eigenfunctions consistent with `get_modes`."""
    wd_dir = runner_paths.resolve_case_dir("star", "gyre_in_mesa_wd")
    captured: dict[str, Any] = {}

    class _HandleCaptureProbe:
        wants_star_model = True

        def extras_after_evolve(self, state: dict[str, Any]) -> None:
            captured["handle"] = state["star_model"]

    _rust.trace_star_case(
        str(wd_dir),
        str(tmp_path / "wd_full_cap"),
        max_steps_per_stage=1,
        skip_optional=True,
        allow_unsupported_controls=False,
        extras=_HandleCaptureProbe(),
    )
    handle = captured["handle"]

    gyre_summary = _rust.GyreMesa(str(wd_dir / "gyre.in"))
    gyre_summary.set_mesa_constants("mesa")
    gyre_summary.set_model(handle, False, False, False)
    summary_modes = gyre_summary.get_modes(1)

    gyre_full = _rust.GyreMesa(str(wd_dir / "gyre.in"))
    gyre_full.set_mesa_constants("mesa")
    gyre_full.set_model(handle, False, False, False)
    full_modes = gyre_full.get_modes_full(1)

    assert [(m.n_pg, m.freq) for m in full_modes] == summary_modes
    assert len(full_modes) >= 1
    for mode in full_modes:
        n_pts = len(mode.x)
        assert n_pts >= 10
        assert len(mode.xi_r) == n_pts
        assert len(mode.xi_h) == n_pts
        assert len(mode.dw_dx) == n_pts
        assert mode.x[0] >= 0.0 and mode.x[-1] <= 1.0 + 1.0e-12
        assert all(mode.x[i] <= mode.x[i + 1] for i in range(n_pts - 1))
        assert all(math.isfinite(val) for val in mode.x)
        assert all(
            math.isfinite(xr) and math.isfinite(xi) for xr, xi in mode.xi_r
        )
        assert all(
            math.isfinite(xr) and math.isfinite(xi) for xr, xi in mode.xi_h
        )
        assert all(math.isfinite(val) for val in mode.dw_dx)


def test_rsp_gyre_live_other_rsp_linear_analysis_and_velocities(
    tmp_path: pathlib.Path,
) -> None:
    """`RspGyreExtras` resolves `rsp_gyre` and sets period and velocity."""
    rsp_dir = runner_paths.resolve_case_dir("star", "rsp_gyre")
    resolved = case_extras.resolve_case_extras("star", rsp_dir)
    assert isinstance(resolved, rsp_extras.RspGyreExtras)
    assert resolved.wants_star_model is True

    captured: dict[str, Any] = {}

    class _CapturingRspGyreExtras(rsp_extras.RspGyreExtras):
        def other_rsp_linear_analysis(
            self,
            state: FieldReadable,
            gyre_str: object,
            case_dir: object,
            log_dir: object,
        ) -> dict[str, Any]:
            res = super().other_rsp_linear_analysis(
                state, gyre_str, case_dir, log_dir
            )
            captured["handle"] = require_field(state, "star_model")
            captured["gyre_str"] = gyre_str
            # The tracer runs the case in a temporary copy that it removes
            # on return, so read the hook's outputs while it still exists.
            run_dir = pathlib.Path(str(case_dir))
            captured["gyre_data"] = (run_dir / "gyre.data").read_text()
            captured["eigfunc"] = {
                n_pg: (run_dir / f"eigfunc.{n_pg}.dat").read_text()
                for n_pg in (1, 2, 3)
            }
            captured["nz"] = int(require_field(state, "nz"))
            captured["mode_idx"] = int(
                require_field(state, "mode_for_setting_periodlin")
            )
            captured["res"] = res
            return res

    probe = _CapturingRspGyreExtras(
        emit_eight_history_columns=resolved._emit_eight_history_columns,
        write_lina_file=resolved._write_lina_file,
    )
    rep = _rust.trace_star_case(
        str(rsp_dir),
        str(tmp_path / "rsp_out"),
        max_steps_per_stage=2,
        skip_optional=True,
        allow_unsupported_controls=False,
        extras=probe,
    )

    assert int(rep["total_steps"]) == 2
    nz = captured["nz"]
    res = captured["res"]
    assert res["handled"] is True
    assert res["v"] == [0.0] * nz
    assert res["v_center"] == 0.0
    assert captured["mode_idx"] == 1
    assert res["rsp_period"] / 86400.0 == pytest.approx(2.8153, rel=1.0e-3)
    # `rsp_set_gyre_linear_analysis` never writes `s% rsp_LINA_periods` or
    # `s% rsp_LINA_growth_rates`
    # (`star/test_suite/rsp_gyre/src/run_star_extras.f90:176-191`; #1727).
    assert "lina_periods" not in res
    assert "lina_growth_rates" not in res
    gyre_check = _rust.GyreMesa(str(rsp_dir / "gyre.in"))
    gyre_check.set_mesa_constants("mesa")
    gyre_check.set_model(captured["handle"], False, False, False)
    modes_check = gyre_check.get_modes_full(0)[:3]
    assert [1.0 / (m.freq[0] * 86400.0) for m in modes_check] == pytest.approx(
        [3.9579, 2.8153, 2.1533], rel=1.0e-3
    )
    assert [
        4.0 * math.pi * m.freq[1] / m.freq[0] for m in modes_check
    ] == pytest.approx([0.02176, 0.1043, 0.05522], rel=1.0e-2)

    # `star_write_pulse_data` and `process_mode_` write `gyre.data` and
    # `eigfunc.<n_pg>.dat` for the first three modes into the run directory
    # (`star/test_suite/rsp_gyre/src/run_star_extras.f90:119-121, 244-257`).
    assert captured["gyre_data"] == captured["gyre_str"]
    for n_pg in (1, 2, 3):
        lines = captured["eigfunc"][n_pg].splitlines()
        assert lines[0].split() == [
            "x=r/R",
            "Real(xi_r/R)",
            "Imag(xi_r/R)",
            "Real(xi_h/R)",
            "Imag(xi_h/R)",
            "dW/dx",
        ]
        assert all(len(line) == 6 * 25 for line in lines)
        assert len(lines) == nz

    # The direct calls below write their outputs into a scratch copy of the
    # case's GYRE input, not into the case directory itself.
    kick_dir = tmp_path / "kick"
    kick_dir.mkdir()
    (kick_dir / "gyre.in").write_text((rsp_dir / "gyre.in").read_text())

    handle = captured["handle"]
    kick_state: dict[str, Any] = {
        "star_model": handle,
        "case_dir": str(kick_dir),
        "nz": nz,
        "x_ctrl": [0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
        "mode_for_setting_periodlin": captured["mode_idx"],
    }
    kick_res = resolved.other_rsp_linear_analysis(
        kick_state, "", str(kick_dir), None
    )
    v_kick = kick_res["v"]
    assert len(v_kick) == nz
    assert v_kick[0] == v_kick[1]
    assert abs(v_kick[1]) == pytest.approx(10.0 * 1.0e5, rel=1.0e-12)
    assert all(math.isfinite(val) for val in v_kick)

    with pytest.raises(ValueError, match=r"exceeds 1\.0"):
        resolved.other_rsp_linear_analysis(
            {**kick_state, "x_ctrl": [0.0, 0.0, 0.0, 0.7, 0.5, 1.0]},
            "",
            str(kick_dir),
            None,
        )
