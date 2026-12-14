# SPDX-License-Identifier: GPL-3.0-or-later
"""`star/ccsn_IIp` `run_star_extras` port (`CcsnIIpStarExtras`).

Upstream `star/test_suite/ccsn_IIp/src/run_star_extras.f90` installs
`alpha_mlt_routine` (`:127, 138-161`), `low_density_wind_routine`
(`:164-190`), and the `extras_startup`, `extras_start_step`,
`extras_finish_step` and `extras_after_evolve` hooks. Each is checked against
an independent transcription of the Fortran on small synthetic states; the
case is checked to be served whole by the adapter.
"""

from __future__ import annotations

import math
import pathlib
import re
from typing import Any

import pytest

from spyres import constants
from spyres.testing.harness import harness_runner, runner_paths
from tests import case_extras
from tests.case_extras import star_ccsn_iip, star_ccsn_stella
from tests.case_extras._helpers import fortran_sum

pytestmark = pytest.mark.invariant

# `star/test_suite/ccsn_IIp/src/run_star_extras.f90:44-46`.
_X_MLT_ALPHA = 21
_X_MLT_OTHER = 22
_X_MLT_H_LIM = 23

_X_CTRL_RE = re.compile(
    r"^\s*x_ctrl\((\d+)\)\s*=\s*([-+0-9.eEdD]+)", re.IGNORECASE
)


def _upstream_alpha_mlt(
    x_ctrl: list[float],
    h1: int,
    xa_h1: list[float],
    mixing_length_alpha: float,
) -> list[float]:
    """Transcribe upstream `alpha_mlt_routine`.

    Source: `star/test_suite/ccsn_IIp/src/run_star_extras.f90:138-161`.

    `set_hydro_vars` fills `alpha_mlt(1:nz)` with `mixing_length_alpha`
    before the hook (`star/private/hydro_vars.f90:571-573`), so an early
    return leaves that fill in place.

    Args:
        x_ctrl: `s% x_ctrl` in Fortran order, index `i` at `x_ctrl[i - 1]`.
        h1: `s% net_iso(ih1)`; `0` when the net has no `h1`.
        xa_h1: `s% xa(h1, 1:nz)` mass fractions `(nz,)` (dimensionless).
        mixing_length_alpha: `s% mixing_length_alpha` (dimensionless).

    Returns:
        `s% alpha_mlt(1:nz)` after the hook `(nz,)` (dimensionless).
    """
    alpha_mlt = [mixing_length_alpha] * len(xa_h1)
    alpha_h = x_ctrl[_X_MLT_ALPHA - 1]
    alpha_other = x_ctrl[_X_MLT_OTHER - 1]
    h_limit = x_ctrl[_X_MLT_H_LIM - 1]
    if alpha_h <= 0 or alpha_other <= 0 or h1 <= 0:
        return alpha_mlt
    for k in range(len(xa_h1)):
        if xa_h1[k] >= h_limit:
            alpha_mlt[k] = alpha_h
        else:
            alpha_mlt[k] = alpha_other
    return alpha_mlt


def _case_dir() -> pathlib.Path:
    return pathlib.Path(runner_paths.resolve_case_dir("star", "ccsn_IIp"))


def _inlist_common_x_ctrl() -> list[float]:
    """Read `x_ctrl(21:23)` from the case's `inlist_common:96-98`."""
    x_ctrl = [0.0] * 100
    text = (_case_dir() / "inlist_common").read_text(encoding="utf-8")
    for line in text.splitlines():
        match = _X_CTRL_RE.match(line.split("!", 1)[0])
        if match:
            raw = match.group(2).replace("d", "e").replace("D", "e")
            x_ctrl[int(match.group(1)) - 1] = float(raw)
    return x_ctrl


def _hook_result(
    state: dict[str, Any], mixing_length_alpha: float
) -> list[float]:
    """Apply the hook the way `PyOtherAlphaMltHook` does (`None` keeps the
    `mixing_length_alpha` fill).
    """
    handler = case_extras.resolve_case_extras("star", _case_dir())
    res = handler.other_alpha_mlt(state)
    if res is None:
        return [mixing_length_alpha] * int(state["nz"])
    return [float(v) for v in res]


def test_ccsn_iip_alpha_mlt_matches_upstream_loop_bit_for_bit() -> None:
    """Every cell, including `X == H_limit` and one ULP below, takes upstream's
    branch with identical bits.
    """
    x_ctrl = _inlist_common_x_ctrl()
    assert x_ctrl[_X_MLT_ALPHA - 1] > 0.0
    assert x_ctrl[_X_MLT_OTHER - 1] > 0.0
    h_limit = x_ctrl[_X_MLT_H_LIM - 1]
    below = math.nextafter(h_limit, 0.0)
    assert below < h_limit
    xa_h1 = [0.7, h_limit, below, 0.0, 1.0e-30, 0.49999, 0.5000001, 1.0]
    state: dict[str, Any] = {"x_ctrl": x_ctrl, "net_iso_h1": 2}
    state["nz"] = len(xa_h1)
    state["xa_h1"] = xa_h1
    got = _hook_result(state, 2.0)
    want = _upstream_alpha_mlt(x_ctrl, 2, xa_h1, 2.0)
    assert [v.hex() for v in got] == [v.hex() for v in want]
    assert got[1] == x_ctrl[_X_MLT_ALPHA - 1]
    assert got[2] == x_ctrl[_X_MLT_OTHER - 1]


@pytest.mark.parametrize(
    ("slot", "h1"),
    [(_X_MLT_ALPHA, 2), (_X_MLT_OTHER, 2), (None, 0)],
)
def test_ccsn_iip_alpha_mlt_early_return_keeps_mixing_length_alpha(
    slot: int | None, h1: int
) -> None:
    """`alpha_H <= 0`, `alpha_other <= 0` or no `h1` leaves the
    `mixing_length_alpha` fill
    (`star/test_suite/ccsn_IIp/src/run_star_extras.f90:153`).
    """
    x_ctrl = _inlist_common_x_ctrl()
    if slot is not None:
        x_ctrl[slot - 1] = 0.0
    xa_h1 = [0.7, 0.1]
    state: dict[str, Any] = {"x_ctrl": x_ctrl, "net_iso_h1": h1}
    state.update(nz=2, xa_h1=xa_h1)
    got = _hook_result(state, 1.8)
    assert got == _upstream_alpha_mlt(x_ctrl, h1, xa_h1, 1.8) == [1.8, 1.8]


class _RecordingAlphaMlt:
    """Expose only `other_alpha_mlt`, recording each call and result."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[tuple[dict[str, Any], list[float] | None]] = []

    def other_alpha_mlt(self, state: dict[str, Any]) -> list[float] | None:
        res: list[float] | None = self.inner.other_alpha_mlt(state)
        self.calls.append((state, res))
        return res


def test_ccsn_iip_strict_first_step_runs_with_registered_alpha_mlt_hook(
    tmp_path: pathlib.Path,
) -> None:
    """A strict one-step run of the first stage takes the registered
    `other_alpha_mlt` hook, and `set_hydro_vars` calls it, which returns
    upstream's per-cell values.
    """
    case_dir = _case_dir()
    handler = case_extras.resolve_case_extras("star", case_dir)
    rec = _RecordingAlphaMlt(handler)
    harness_runner.run_trace_inprocess(
        "star",
        case_dir,
        tmp_path / "out",
        max_steps=1,
        numerics_mode="strict",
        extras=rec,
    )
    assert rec.calls
    for state, res in rec.calls:
        assert res is not None
        want = _upstream_alpha_mlt(
            [float(v) for v in state["x_ctrl"]],
            int(state["net_iso_h1"]),
            [float(v) for v in state["xa_h1"]],
            0.0,
        )
        assert [float(v) for v in res] == want


def test_ccsn_iip_case_is_served_whole_and_ported() -> None:
    """The whole handler is attached and every custom upstream routine is
    declared, so the case classifies as `ported`.
    """
    case_dir = _case_dir()
    handler = case_extras.resolve_case_extras("star", case_dir)
    assert isinstance(handler, star_ccsn_iip.CcsnIIpStarExtras)
    assert case_extras.uncovered_routines("star", case_dir, handler) == ()
    assert case_extras.classify_case_extras("star", case_dir) == "ported"


def _step_state(**over: Any) -> dict[str, Any]:
    x_ctrl = [0.0] * 100
    state: dict[str, Any] = {
        "x_ctrl": x_ctrl,
        "x_integer_ctrl": [4] + [0] * 99,
        "x_logical_ctrl": [False] * 100,
        "model_number": 10,
        "star_age": 1.0e-3,
        "rti_c": 0.2,
        "dt": 1.0,
    }
    state.update(over)
    return state


def test_start_step_adjusts_delta_lgl_every_step_by_default() -> None:
    """With the default `x_ctrl(32) = 0`, `age_days >= x_ctrl(32)` holds and
    `adjust_delta_lgL` sets both limits to `x_ctrl(33:34)`
    (`star/test_suite/ccsn_IIp/src/run_star_extras.f90:903-905, 941-946`).
    """
    state = _step_state()
    state["x_ctrl"][32] = 0.25
    state["x_ctrl"][33] = 0.5
    res = star_ccsn_iip.CcsnIIpStarExtras().extras_start_step(state)
    assert res == (
        "keep_going",
        {"delta_lgl_limit": 0.25, "delta_lgl_hard_limit": 0.5},
    )


def test_start_step_part1_releases_max_timestep_at_model_1000() -> None:
    """`s% max_timestep = 0` in part 1 from model 1000 (`:891-892`)."""
    state = _step_state(x_integer_ctrl=[1] + [0] * 99, model_number=1000)
    state["x_ctrl"][31] = 1.0e99
    res = star_ccsn_iip.CcsnIIpStarExtras().extras_start_step(state)
    assert res == ("keep_going", {"max_timestep": 0.0})
    state["model_number"] = 999
    assert star_ccsn_iip.CcsnIIpStarExtras().extras_start_step(state) == (
        "keep_going"
    )


def test_start_step_turns_off_rti_after_x_ctrl_14_days() -> None:
    """`turn_off_rti` (`:896-899, 914-925`) once `age_days >= x_ctrl(14)`."""
    state = _step_state(star_age=10.0 / 365.25)
    state["x_ctrl"][13] = 5.0
    state["x_ctrl"][31] = 1.0e99
    res = star_ccsn_iip.CcsnIIpStarExtras().extras_start_step(state)
    assert res == (
        "keep_going",
        {
            "rti_c": 0.0,
            "rti_log_max_boost": 0.0,
            "rti_m_full_boost": -1.0,
            "rti_m_no_boost": 0.0,
            "dedt_rti_diffusion_factor": 1.0,
            "composition_rti_diffusion_factor": 1.0,
        },
    )


def test_finish_step_terminates_when_shock_reaches_stop_m() -> None:
    """`extras_finish_step` stops at `shock_mass >= x_ctrl(2)` (`:960-966`)."""
    state = _step_state(shock_mass=1.5, net_iso_ni56=0, net_iso_co56=0)
    state["x_ctrl"][1] = 1.5
    res = star_ccsn_iip.CcsnIIpStarExtras().extras_finish_step(state)
    assert res == {
        "action": "terminate",
        "message": "shock has reached target location",
        "termination_code_slot": "t_extras_finish_step",
    }
    state["shock_mass"] = math.nextafter(1.5, 0.0)
    assert (
        star_ccsn_iip.CcsnIIpStarExtras().extras_finish_step(state)
        == "keep_going"
    )


def test_do_boxcar_mixing_matches_upstream_loop_on_three_cells() -> None:
    """One pass of `do_boxcar_mixing` (`star_utils.f90:1983-2026`) with a
    4 Msun boxcar on cells of 1, 2 and 3 Msun.

    From the central cell the walk passes 4 Msun at cell 2, so cells 2:3
    take their mean; from cell 2 it reaches the surface with 3 Msun, so
    cells 1:2 take their mean and the pass ends because 3 < 4.
    """
    msun = constants.MSUN
    dm = [1.0 * msun, 2.0 * msun, 3.0 * msun]
    m_arr = [6.0 * msun, 5.0 * msun, 3.0 * msun]
    xa = [[0.1, 0.2, 0.6], [0.9, 0.8, 0.4]]
    star_ccsn_iip.do_boxcar_mixing(xa, m_arr, dm, 0.0, 100.0, 4.0, 1)
    want = []
    for x in ([0.1, 0.2, 0.6], [0.9, 0.8, 0.4]):
        a0 = ((0.0 + x[1] * dm[1]) + x[2] * dm[2]) / ((0.0 + dm[2]) + dm[1])
        b0 = ((0.0 + x[0] * dm[0]) + a0 * dm[1]) / ((0.0 + dm[1]) + dm[0])
        want.append([b0, b0, a0])
    assert [[v.hex() for v in r] for r in xa] == [
        [v.hex() for v in r] for r in want
    ]


def test_fortran_sum_accumulates_left_to_right_without_compensation() -> None:
    """`set_nico_mass` sums as gfortran does (`sum`, `dot_product`), left to
    right from 0; Python's compensated `sum` would give 1.0 here.
    """
    assert fortran_sum([1.0e16, 1.0, -1.0e16]) == 0.0


def test_find_stop_m_part3_reads_xa_edited_by_startup() -> None:
    """`find_inlist_part3_stop_m` reads `s% xa` after `extras_startup`
    smoothed it and ran `set_nico_mass`
    (`star/test_suite/ccsn_IIp/src/run_star_extras.f90:453-479, 506-518,
    603-611`): the first cell with `he4 > h1` comes from the edited
    abundances, not the snapshot's.
    """
    msun = constants.MSUN
    x_ctrl = [0.0] * 100
    state = _step_state(
        x_ctrl=x_ctrl,
        x_integer_ctrl=[3] + [0] * 99,
        nz=3,
        m=[10.0 * msun, 8.0 * msun, 6.0 * msun],
        m_center=1.0 * msun,
        star_mass=10.0,
        shock_mass=2.0,
        # Snapshot: he4 > h1 first at cell 3.
        xa_h1=[0.7, 0.6, 0.1],
        xa_he4=[0.3, 0.4, 0.9],
        net_iso={"h1": 1, "he4": 2},
    )
    extras = star_ccsn_iip.CcsnIIpStarExtras()
    _, stop_snapshot = extras.find_stop_m(state)
    assert stop_snapshot == 0.95 * (6.0 * msun) / msun + 0.05 * (10.0 - 0.1)
    # Edited: he4 > h1 first at cell 2.
    xa = [[0.7, 0.4, 0.1], [0.3, 0.6, 0.9]]
    _, stop_edited = extras.find_stop_m(state, xa)
    assert stop_edited == 0.95 * (8.0 * msun) / msun + 0.05 * (10.0 - 0.1)


def test_part_edep_photo_write_preserves_uninitialized_start_m_snan(
    tmp_path: pathlib.Path,
) -> None:
    """`extras_startup` zeroes `stop_m` (`:421`) and exits for `part == -3`
    (`:428-438`), leaving module-level `start_m` (`:95`) at `-finit-real=snan`.
    """
    extras = star_ccsn_iip.CcsnIIpStarExtras()
    state: dict[str, Any] = {
        "net_iso_o16": 1,
        "net_iso_he4": 2,
        "net_iso_h1": 3,
        "logrho_min_opal_scvh_limit": -20.0,
        "m_center": 3.0e33,
        "star_mass": 11.75,
        "time": 100.0,
        "he_core_mass": 3.39,
        "x_integer_ctrl": [-3] + [0] * 99,
        "x_ctrl": [0.0] * 100,
        "total_mass_for_inject_extra_ergs_sec": 0.0,
        "v_flag": False,
    }
    assert extras.extras_startup(state, restart=False) is None
    records = extras.other_photo_write(state)
    assert len(records) == 2
    assert records[1][:16].hex() == "000000000000f47f0000000000000000"

    # Multi-stage reuse: `start_m` from an earlier part must reset in
    # `extras_controls` before `part == -3` runs.
    extras.start_m = 1.5156
    (tmp_path / "inlist_stella").write_text(
        "&stella\n  save_stella_data_filename = 'mesa'\n/\n",
        encoding="utf-8",
    )
    extras.extras_controls({"case_dir": str(tmp_path)})
    assert extras.extras_startup(state, restart=False) is None
    records2 = extras.other_photo_write(state)
    assert records2[1][:16].hex() == "000000000000f47f0000000000000000"


def test_stella_fortran_1pe_and_read_inlist_stella(
    tmp_path: pathlib.Path,
) -> None:
    """`fortran_1pe` matches `-fno-sign-zero` and `read_inlist_stella_into`
    parses `&stella` (`star/test_suite/ccsn_IIp/src/stella/stella.inc:2-41`).
    """
    assert star_ccsn_stella.fortran_1pe(0.0, 12, 6) == "0.000000E+00"
    assert star_ccsn_stella.fortran_1pe(-0.0, 12, 6) == "0.000000E+00"
    assert star_ccsn_stella.fortran_1pe(1.0e120, 12, 6) == "1.000000+120"
    assert star_ccsn_stella.fortran_1pe(1.0, 8, 6) == "********"

    (tmp_path / "inlist_stella").write_text(
        "&stella\n"
        "  save_stella_data_filename = 'mesa'\n"
        "  save_stella_data_when_terminate = .true.\n"
        "  save_stella_data_for_model_number = 42\n"
        "  stella_skip_inner_dm = 1d-2 ! cm\n"
        "  stella_nz_extra = 2\n"
        "  stella_show_headers = .true.\n"
        "/\n",
        encoding="utf-8",
    )
    params: dict[str, Any] = {
        "save_stella_data_filename": "",
        "save_stella_data_when_terminate": False,
        "save_stella_data_for_model_number": -1,
        "stella_skip_inner_dm": 0.0,
        "stella_nz_extra": 0,
        "stella_show_headers": False,
    }
    star_ccsn_stella.read_inlist_stella_into(tmp_path, params)
    assert params["save_stella_data_filename"] == "mesa"
    assert params["save_stella_data_when_terminate"] is True
    assert params["save_stella_data_for_model_number"] == 42
    assert params["stella_skip_inner_dm"] == 1.0e-2
    assert params["stella_nz_extra"] == 2
    assert params["stella_show_headers"] is True


def test_stella_write_files_formats_hyd_abn_wind_and_fe56_quirk(
    tmp_path: pathlib.Path,
) -> None:
    """`write_stella_files` interpolates via `interp_pm`, appends CSM wind,
    sets `fe56 = 0` (`star/test_suite/ccsn_IIp/src/stella/stella.inc:396-399,
    504-505`), and writes `.hyd`/`.abn`.
    """
    msun = constants.MSUN
    nz = 20
    m = [msun * (2.0 - 0.04 * k) for k in range(nz)]
    dm = [0.04 * msun] * nz
    r = [1.0e13 * (nz - k) for k in range(nz)]
    u = [1.0e7, 5.0e6, 1.0e5] + [4.0e5] * (nz - 3)
    rho = [1.0e-8 * (k + 1) for k in range(nz)]
    lnd = [math.log(v) for v in rho]
    # `fe56` is non-zero in the net; upstream leaves `fe56 = 0`.
    iso_order = ("h1", "he4", "n14", "o16", "fe54", "fe56", "co56", "ni56")
    net_iso = {name: i + 1 for i, name in enumerate(iso_order)}
    xa_row = [0.5, 0.2, 0.05, 0.15, 0.03, 0.02, 0.02, 0.03]
    state: dict[str, Any] = {
        "case_dir": str(tmp_path),
        "nz": nz,
        "net_iso": net_iso,
        "m": m,
        "r": r,
        "tau": [0.1 * (k + 1) for k in range(nz)],
        "u": u,
        "rho": rho,
        "peos": [1.0e5 * (k + 1) for k in range(nz)],
        "t": [1.0e4 * (k + 1) for k in range(nz)],
        "energy": [1.0e12] * nz,
        "entropy": [1.0e9] * nz,
        "opacity": [0.34] * nz,
        "csound": [1.0e6] * nz,
        "lnd": lnd,
        "dm": dm,
        "xa": [list(xa_row) for _ in range(nz)],
        "m_center": 1.2 * msun,
        "r_center": 1.0e12,
    }
    star_ccsn_stella.write_stella_files(
        state,
        fname="mesa",
        min_surf_log_rho=-12.0,
        min_velocity=2.0e6,
        skip_inner_dm=0.0,
        skip_inner_v_limit=1.0e20,
        num_points=16,
        nz_extra=2,
        mdot_years_for_csm=1.0,
        mdot_for_csm=1.0e-2,
        v_csm=100.0,
        show_headers=True,
    )
    hyd = (tmp_path / "mesa.hyd").read_text(encoding="utf-8")
    abn = (tmp_path / "mesa.abn").read_text(encoding="utf-8")
    assert hyd.endswith("\n") and abn.endswith("\n")
    hyd_lines = hyd.splitlines()
    abn_lines = abn.splitlines()
    assert len(hyd_lines) == 19
    assert len(abn_lines) == 17
    assert "mass IB" in hyd_lines[0]
    assert "   16" in hyd_lines[1]
    assert "mass (Msun)" in hyd_lines[2]
    assert "co+ni" in abn_lines[0]
    # Interior zones 2..14 respect `min_velocity = 2.0e6` floor.
    zone5_cols = hyd_lines[7].split()
    assert float(zone5_cols[5]) >= 2.0e6
    # Wind zones 15..16 are populated (`u = v_csm * 1e5 = 1e7`).
    wind_cols = hyd_lines[17].split()
    assert wind_cols[0] == "15"
    assert math.isclose(float(wind_cols[5]), 1.0e7, rel_tol=1e-12)
    # `abn` has Na/Al split from `n14`, and Fe excludes `fe56` (`0.03 / 0.98`).
    abn_row1 = [float(x) for x in abn_lines[1].split()]
    expected_fe = 0.03 / 0.98
    assert math.isclose(abn_row1[17], expected_fe, rel_tol=1e-6)


def test_stella_stop_guards_and_hooks_trigger(tmp_path: pathlib.Path) -> None:
    """Verify STELLA `stop` guards
    (`star/test_suite/ccsn_IIp/src/stella/stella.inc:178-179, 406-409`) and
    `CcsnIIpStarExtras` part-5 / terminate triggers.
    """
    msun = constants.MSUN
    nz = 20
    base_state: dict[str, Any] = {
        "case_dir": str(tmp_path),
        "nz": nz,
        "net_iso": {"h1": 1, "he4": 2, "o16": 3, "co56": 4, "ni56": 5},
        "m": [msun * (2.0 - 0.04 * k) for k in range(nz)],
        "r": [1.0e13 * (nz - k) for k in range(nz)],
        "tau": [0.5] * nz,
        "u": [3.0e6] * nz,
        "rho": [1.0e-7] * nz,
        "peos": [1.0e6] * nz,
        "t": [1.0e4] * nz,
        "energy": [1.0e12] * nz,
        "entropy": [1.0e9] * nz,
        "opacity": [0.34] * nz,
        "csound": [1.0e6] * nz,
        "lnd": [math.log(1.0e-7)] * nz,
        "dm": [0.04 * msun] * nz,
        "xa": [[0.7, 0.1, 0.1, 0.05, 0.05] for _ in range(nz)],
        "m_center": 1.2 * msun,
        "r_center": 1.0e12,
    }
    bad_net = {**base_state, "net_iso": {"h1": 1}}
    with pytest.raises(RuntimeError, match="ni56 and co56"):
        star_ccsn_stella.write_stella_files(
            bad_net,
            fname="mesa",
            min_surf_log_rho=-12.0,
            min_velocity=0.0,
            skip_inner_dm=0.0,
            skip_inner_v_limit=1.0e20,
            num_points=14,
            nz_extra=0,
            mdot_years_for_csm=0.0,
            mdot_for_csm=0.0,
            v_csm=0.0,
            show_headers=False,
        )
    bad_xsum = {
        **base_state,
        "xa": [[0.2, 0.0, 0.0, 0.05, 0.05] for _ in range(nz)],
    }
    with pytest.raises(RuntimeError, match="bad raw xsum"):
        star_ccsn_stella.write_stella_files(
            bad_xsum,
            fname="mesa",
            min_surf_log_rho=-12.0,
            min_velocity=0.0,
            skip_inner_dm=0.0,
            skip_inner_v_limit=1.0e20,
            num_points=14,
            nz_extra=0,
            mdot_years_for_csm=0.0,
            mdot_for_csm=0.0,
            v_csm=0.0,
            show_headers=False,
        )

    # Hook wiring
    # (`star/test_suite/ccsn_IIp/src/run_star_extras.f90:978-982, 1007-1009`).
    (tmp_path / "inlist_stella").write_text(
        "&stella\n"
        "  save_stella_data_filename = 'hook_out'\n"
        "  save_stella_data_when_terminate = .true.\n"
        "  save_stella_data_for_model_number = 7\n"
        "  stella_num_points = 14\n"
        "  stella_nz_extra = 0\n"
        "  stella_show_headers = .false.\n"
        "/\n",
        encoding="utf-8",
    )
    extras = star_ccsn_iip.CcsnIIpStarExtras()
    hook_state = {
        **base_state,
        "model_number": 7,
        "net_iso_o16": 3,
        "net_iso_he4": 2,
        "net_iso_h1": 1,
        "net_iso_co56": 4,
        "net_iso_ni56": 5,
        "logrho_min_opal_scvh_limit": -20.0,
        "star_mass": 2.0,
        "time": 100.0,
        "he_core_mass": 0.0,
        "shock_mass": 1.5,
        "x_integer_ctrl": [5] + [0] * 99,
        "x_ctrl": [0.0, 10.0] + [0.0] * 98,
        "x_logical_ctrl": [False] * 100,
        "total_mass_for_inject_extra_ergs_sec": 0.0,
        "v_flag": False,
        "restore_nico_mass": False,
        "fe_core_mass": 0.0,
        "xa_sub_xa_old": False,
    }
    extras.extras_controls(hook_state)
    extras.extras_startup(hook_state, restart=False)
    assert extras.extras_finish_step(hook_state) == "keep_going"
    assert (tmp_path / "hook_out.hyd").is_file()
    assert (tmp_path / "hook_out.abn").is_file()
    (tmp_path / "hook_out.hyd").unlink()
    (tmp_path / "hook_out.abn").unlink()
    extras.extras_after_evolve(hook_state)
    assert (tmp_path / "hook_out.hyd").is_file()
    assert (tmp_path / "hook_out.abn").is_file()
