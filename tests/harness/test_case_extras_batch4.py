# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end PyO3 snapshot, directive, and live adapter tests for Issue #231
Batch 4 (`ADAPTER_SERVED_STAR_HANDLERS` and `ADAPTER_SERVED_BINARY_HANDLERS`
graduation).
"""

from __future__ import annotations

import csv
import math
import pathlib
import shutil
import struct
import tomllib
from typing import Any

import numpy as np
import pytest

from spyres import _rust, astero, binary, constants, star
from spyres.data import fetch
from spyres.extras import hook_is_active
from spyres.testing.harness import harness_runner, runner_paths
from tests import case_extras
from tests.case_extras import astero_extras, binary_extras, star_extras

_MINIMAL_HISTORY_COLUMNS = "model_number\nstar_age\nlog_L\nlog_Teff\n"

_GRADUATED_LIVE_CASES: tuple[tuple[str, str, int], ...] = (
    ("binary", "jdot_ls_check", 1),
    ("binary", "wind_fed_bhhmxb", 2),
    ("star", "diffusion_smoothness", 1),
    ("star", "conv_core_cpm", 1),
    ("star", "hot_cool_wind", 1),
    ("star", "semiconvection", 1),
    ("star", "conserve_angular_momentum", 2),
    ("star", "hse_riemann", 1),
    ("star", "ns_h", 1),
    ("star", "ns_he", 1),
)

_STAGED_HISTORY_COLUMN_CASES: tuple[tuple[str, int], ...] = (
    ("adjust_net", 1),
    ("make_o_ne_wd", 1),
    ("ns_c", 1),
    ("cburn_inward", 1),
    ("high_rot_darkening", 1),
)

_BATCH4_GRADUATED_STAR_CASES: tuple[str, ...] = (
    "adjust_net",
    "cburn_inward",
    "conserve_angular_momentum",
    "conv_core_cpm",
    "diffusion_smoothness",
    "high_rot_darkening",
    "hot_cool_wind",
    "hse_riemann",
    "make_o_ne_wd",
    "ns_c",
    "ns_h",
    "ns_he",
    "semiconvection",
)


@pytest.fixture(scope="module")
def zams_star_model() -> _rust.RustStarModel:
    """Build one shared solar ZAMS `RustStarModel` for snapshot unit tests."""
    model = _rust.RustStarModel.from_zams(1.0, 0.02)
    model.eval_hydro_vars()
    model.set_phot_info()
    return model


def test_star_extras_snapshot_supplies_general_fields_and_omits_absent_isos(
    zams_star_model: _rust.RustStarModel, tmp_path: pathlib.Path
) -> None:
    """`star_extras_snapshot` exposes MESA scalars, controls, report summaries,
    radial arrays, and active isotopes while omitting absent isotopes.
    """
    snap = _rust.star_extras_snapshot(
        zams_star_model, str(tmp_path), include_history=False
    )
    nz = int(snap["nz"])
    assert nz > 100
    assert int(snap["species"]) == len(snap["net_iso"])

    for scalar_key in (
        "model_number",
        "star_age",
        "time",
        "dt",
        "dt_next",
        "mstar",
        "star_mass",
        "mstar_dot",
        "star_mdot",
        "teff",
        "surface_l_lsun",
        "log_surface_luminosity",
        "total_energy",
        "total_energy_end",
        "atm_t_tau_relation",
        "log_l_upper_limit",
        "accretion_h1",
        "reimers_scaling_factor",
        "blocker_scaling_factor",
        "do_element_diffusion",
        "center_avg_value_dq",
        "he_core_boundary_h1_fraction",
        "create_pre_main_sequence_model",
        "need_to_save_profiles_now",
        "use_other_remove_surface",
        "he_core_mass",
        "co_core_mass",
        "power_h_burn",
        "power_he_burn",
        "l_by_category_icc",
        "l_phot",
        "mass_conv_core",
        "conv_mx1_top",
        "conv_mx1_bot",
        "w_div_w_crit_avg_surf",
        "omega_avg_surf",
        "v_rot_avg_surf",
        "log_center_temperature",
        "log_center_density",
        "center_omega",
        "he_core_omega",
        "center_h1",
        "center_he4",
        "total_angular_momentum",
        "surface_c12",
    ):
        assert scalar_key in snap, f"missing scalar key {scalar_key!r}"

    for radial_key in (
        "r",
        "m",
        "q",
        "dq",
        "dm",
        "dm_bar",
        "t",
        "rho",
        "lnd",
        "lnt",
        "peos",
        "energy",
        "entropy",
        "csound",
        "gamma1",
        "abar",
        "zbar",
        "tau",
        "v",
        "u",
        "omega",
        "j_rot",
        "net_nuclear_energy",
        "mixing_type",
        "brunt_n2_composition_term",
        "w_div_w_crit_roche",
        "eos_frac_opal_scvh",
        "eos_frac_helm",
        "eos_frac_skye",
        "eos_frac_pc",
        "eos_frac_free_eos",
        "eos_frac_cms",
        "eos_frac_ideal",
        "xa_h1",
        "xa_he4",
        "xa_c12",
        "alpha_mlt",
    ):
        arr = snap[radial_key]
        assert isinstance(arr, np.ndarray)
        assert arr.shape == (nz,)

    burn_iters = snap["burn_num_iters"]
    assert isinstance(burn_iters, np.ndarray)
    assert burn_iters.shape == (nz,)
    assert np.issubdtype(burn_iters.dtype, np.integer)
    assert isinstance(snap["use_other_alpha_mlt"], bool)

    # Absent isotopes in `basic.net` must stay omitted so hooks fail loudly.
    for absent_key in ("xa_c13", "xa_na24", "xa_fe56", "net_iso_fe56"):
        assert absent_key not in snap


def test_star_apply_extras_updates_controls_and_invalid_keys() -> None:
    """`star_apply_extras_updates` updates supported controls and raises
    `ValueError` on unrecognized keys or invalid `atm_t_tau_relation` values.
    """
    model = _rust.RustStarModel.from_zams(1.0, 0.02)
    with pytest.raises(ValueError, match="photosphere cache is empty"):
        _rust.star_extras_snapshot(model, include_history=True)
    with pytest.raises(ValueError, match="photosphere cache is empty"):
        _rust.star_extras_snapshot(model, include_history=False)
    model.eval_hydro_vars()
    model.set_phot_info()
    for rel in (
        "Eddington",
        "solar_Hopf",
        "Krishna_Swamy",
        "Trampedach_solar",
    ):
        _rust.star_apply_extras_updates(model, {"atm_t_tau_relation": rel})
        assert _rust.star_extras_snapshot(model)["atm_t_tau_relation"] == rel

    _rust.star_apply_extras_updates(
        model,
        {
            "reimers_scaling_factor": 0.25,
            "blocker_scaling_factor": 0.5,
            "do_element_diffusion": True,
            "mass_change": -1.0e-8,
            "mixing_length_alpha": 1.9,
            "max_timestep": 1.0e12,
            "initial_mass": 1.2,
            "log_l_upper_limit": 4.5,
            "teff_lower_limit": 3000.0,
            "dt_next": 1.0e9,
        },
    )
    snap = _rust.star_extras_snapshot(model)
    assert snap["reimers_scaling_factor"] == pytest.approx(0.25)
    assert snap["blocker_scaling_factor"] == pytest.approx(0.5)
    assert snap["do_element_diffusion"] is True
    assert snap["mass_change"] == pytest.approx(-1.0e-8)
    assert snap["mixing_length_alpha"] == pytest.approx(1.9)
    assert snap["max_timestep"] == pytest.approx(1.0e12)
    assert snap["initial_mass"] == pytest.approx(1.2)
    assert snap["log_l_upper_limit"] == pytest.approx(4.5)
    assert snap["teff_lower_limit"] == pytest.approx(3000.0)
    assert snap["dt_next"] == pytest.approx(1.0e9)

    with pytest.raises(ValueError, match="atm_t_tau_relation"):
        _rust.star_apply_extras_updates(model, {"atm_t_tau_relation": "bogus"})
    with pytest.raises(ValueError, match="unsupported star extras update key"):
        _rust.star_apply_extras_updates(model, {"not_a_real_control": 1.0})


def test_all_graduated_star_handlers_execute_on_real_star_model_snapshots(
    zams_star_model: _rust.RustStarModel, tmp_path: pathlib.Path
) -> None:
    """Every newly graduated star handler runs cleanly on real `RustStarModel`
    snapshots built by `extras_py.rs` with zero `KeyError` or `TypeError`.
    """
    snap = _rust.star_extras_snapshot(
        zams_star_model, str(tmp_path), include_history=True
    )
    nz = int(snap["nz"])

    # RCrB optional stage writes `inlist_nzhi` using radial `t` array.
    rcrb = star_extras.RCrBStarExtras()
    rcrb.extras_after_evolve(
        {**snap, "x_logical_ctrl": [True, *snap["x_logical_ctrl"][1:]]}
    )
    assert (tmp_path / "inlist_nzhi").is_file()
    assert rcrb.saved_nzhi is not None and 1 <= rcrb.saved_nzhi <= nz + 1

    an = star_extras.AdjustNetStarExtras()
    an.extras_after_evolve({**snap, "x_integer_ctrl": [2]})
    assert an.testhub_extras["num_isos"] == float(snap["species"])

    assert star_extras.MakeONeWdStarExtras().extras_finish_step(
        {**snap, "x_integer_ctrl": [2], "x_ctrl": [10.0, 1.0e5, 1.0]}
    ) in ("keep_going", "terminate")

    hcw = star_extras.HotCoolWindStarExtras()
    hcw.extras_after_evolve(snap)
    assert isinstance(hcw.within_tolerance, bool)

    ccc = star_extras.ConvCoreCpmStarExtras()
    ccc.extras_after_evolve({**snap, "x_ctrl": [0.0, 1.0]})
    assert ccc.mass_conv_core is not None

    sc = star_extras.SemiconvectionStarExtras()
    sc.extras_after_evolve(snap)
    assert isinstance(sc.checks_okay, bool)

    ds = star_extras.DiffusionSmoothnessStarExtras()
    ds.extras_after_evolve({**snap, "x_integer_ctrl": [1]})
    assert ds.avg_d2n2 is not None

    hr = star_extras.HseRiemannStarExtras()
    hr.extras_finish_step({**snap, "x_ctrl": [0.0] * 8 + [0.5]})
    hr.extras_after_evolve(snap)
    assert len(hr.compute_pmax_history_columns(snap, n=12)) == 12

    ns = star_extras.NeutronStarEnvStarExtras()
    assert len(ns.other_cgrav(snap)) == nz

    nb = star_extras.WdNovaBurstStarExtras()
    nb.extras_startup(snap, False)
    assert nb.extras_check_model(snap) == "keep_going"
    assert len(nb.extra_profile_columns(snap)[0][1]) == nz

    wa = star_extras.WdAccSmallDmStarExtras()
    wa.extras_startup(snap, False)
    assert len(wa.extra_history_columns(snap)) == 1

    hb = star_extras.Hb2MStarExtras()
    hb.extras_startup(snap, False)
    assert hb.extras_finish_step({**snap, "x_integer_ctrl": [3]}) == (
        "keep_going"
    )
    assert len(hb.extra_history_columns(snap)) == 1
    hb.extras_after_evolve(
        {**snap, "x_integer_ctrl": [3], "x_ctrl": [0.1, 0.3]}
    )
    assert "mass_conv_core_y050" in hb.testhub_extras

    pi = star_extras.PisnStarExtras()
    pi.extras_controls(snap)
    pi.extras_startup(snap, False)
    assert len(pi.extra_history_columns(snap)) == 1
    pi.extras_finish_step({**snap, "x_integer_ctrl": [7]})
    pi.extras_after_evolve({**snap, "x_integer_ctrl": [7]})
    assert "gamma1_cntr_pulse_start" in pi.testhub_extras

    tt = star_extras.TTauGradrStarExtras()
    tt.extras_startup(snap, False)
    assert tt.extras_check_model(
        {**snap, "model_number": 10, "x_ctrl": [1.0]}
    ) == ("keep_going", {"atm_t_tau_relation": "solar_Hopf"})

    cj = star_extras.ConserveAngularMomentumStarExtras()
    cj.extras_controls(snap)
    assert cj.extras_check_model(snap) == "keep_going"
    cj.extras_after_evolve(snap)

    hrd = star_extras.HighRotDarkeningStarExtras()
    assert hrd.extras_finish_step(snap) == "keep_going"
    assert hrd.last_w_div_w_crit_avg_surf is not None
    assert hrd.last_w_div_w_crit_roche_surf is not None

    sdb = star_extras.MakeSdbStarExtras()
    sdb.extras_startup(snap, False)
    assert sdb.extras_check_model(snap) == "keep_going"

    # Real upstream `.mod` files carrying heavy isotopes (`c13`, `ne20`,
    # `na23`, `na24`, `mg24`).
    cb_dir = runner_paths.resolve_case_dir("star", "cburn_inward")
    cb_mod = _rust.RustStarModel.from_mod_str(
        (cb_dir / "standard_end_core_he_burn.mod").read_text(encoding="utf-8")
    )
    cb_mod.set_phot_info()
    cb_snap = _rust.star_extras_snapshot(cb_mod, str(tmp_path), True)
    cb = star_extras.CburnInwardStarExtras()
    cb.extras_startup(cb_snap, False)
    cb.extras_finish_step({**cb_snap, "x_integer_ctrl": [2]})
    cb.extras_after_evolve({**cb_snap, "x_integer_ctrl": [2]})
    assert len(cb.extra_history_columns(cb_snap)) == 4

    c13_dir = runner_paths.resolve_case_dir("star", "c13_pocket")
    c13_mod = _rust.RustStarModel.from_mod_str(
        (c13_dir / "standard_2M_3DUP.mod").read_text(encoding="utf-8")
    )
    c13_mod.set_phot_info()
    c13_snap = _rust.star_extras_snapshot(c13_mod, str(tmp_path), True)
    c13 = star_extras.C13PocketStarExtras()
    for part in (1, 2, 4):
        part_snap = {
            **c13_snap,
            "x_integer_ctrl": [part],
            "x_ctrl": [0.075, 0.58, 4.0e-5, 2.7e-4],
        }
        c13.extras_startup(part_snap, False)
        c13.extras_finish_step(part_snap)
        c13.extras_after_evolve(part_snap)
    assert "max_c13" in c13.testhub_extras

    aic_dir = runner_paths.resolve_case_dir("star", "wd_aic")
    aic_txt = (aic_dir / "wd_aic.mod").read_text(encoding="utf-8")
    # The case's own `wd_aic.net` (which has `o20`) is resolved from the case
    # directory, as upstream `read_model` does.
    aic_mod = _rust.RustStarModel.from_mod_str(aic_txt, str(aic_dir))
    aic_mod.set_phot_info()
    aic_snap = _rust.star_extras_snapshot(aic_mod, str(tmp_path), True)
    aic = star_extras.WdAicStarExtras()
    assert aic.extras_check_model({**aic_snap, "x_integer_ctrl": [1]}) == (
        "keep_going"
    )


def test_all_graduated_binary_handlers_execute_on_real_binary_system_snapshot(
    zams_star_model: _rust.RustStarModel, tmp_path: pathlib.Path
) -> None:
    """`JdotLsCheckBinaryExtras` and `WindFedBhHmxbBinaryExtras` read real
    `binary_extras_snapshot` fields cleanly.
    """
    bin_sys = _rust.RustBinarySystem.new_point_mass(zams_star_model, 1.4, 2.0)
    bsnap = _rust.binary_extras_snapshot(bin_sys, str(tmp_path))

    jl = binary_extras.JdotLsCheckBinaryExtras()
    cols = jl.extra_star_history_columns(bsnap, 1)
    assert [name for name, _ in cols] == [
        "spin_period_days",
        "spin_period_hr",
        "spin_period_minutes",
        "spin_orital_period_ratio",
    ]

    wf = binary_extras.WindFedBhHmxbBinaryExtras()
    assert wf.extras_binary_startup(bsnap, False) == "keep_going"
    for required_key in (
        "component_mdot",
        "mdot_edd",
        "mdot_edd_eta",
        "donor_i",
        "mdot_wind_transfer",
        "step_mtransfer_rate",
        "accretion_luminosity",
        "mdot_system_transfer",
        "model_number",
        "s1_mstar_dot",
        "mtransfer_rate",
        "wind_xfer_fraction",
        "mdot_system_wind",
    ):
        assert required_key in bsnap


@pytest.mark.parametrize(("suite", "case", "cap"), _GRADUATED_LIVE_CASES)
def test_graduated_cases_run_live_through_pyo3_adapters(
    suite: str, case: str, cap: int, tmp_path: pathlib.Path
) -> None:
    """Graduated star and binary cases attach their handlers via
    `resolve_case_extras` and step cleanly through the real PyO3 adapters.
    """
    case_dir = runner_paths.resolve_case_dir(suite, case)
    assert case_extras.resolve_case_extras(suite, case_dir) is not None
    rep = harness_runner.run_trace_inprocess(
        suite,
        case_dir,
        tmp_path / f"out_{suite}_{case}",
        max_steps=cap,
        allow_unsupported_controls=True,
        extras_factory="tests.case_extras:resolve_case_extras",
    )
    assert int(rep["total_steps"]) >= cap


@pytest.mark.parametrize(("case", "cap"), _STAGED_HISTORY_COLUMN_CASES)
def test_history_column_blocked_graduated_cases_step_live_when_staged(
    case: str, cap: int, tmp_path: pathlib.Path
) -> None:
    """Graduated cases whose raw `history_columns.list` hits `#163` still step
    cleanly through `PyStarExtrasAdapter` once a valid history list is staged.
    """
    src_dir = runner_paths.resolve_case_dir("star", case)
    assert case_extras.resolve_case_extras("star", src_dir) is not None
    staged = tmp_path / f"staged_{case}"
    shutil.copytree(src_dir, staged)
    (staged / "history_columns.list").write_text(
        _MINIMAL_HISTORY_COLUMNS, encoding="utf-8"
    )
    rep = harness_runner.run_trace_inprocess(
        "star",
        staged,
        tmp_path / f"out_{case}",
        max_steps=cap,
        allow_unsupported_controls=True,
        extras_factory="tests.case_extras:resolve_case_extras",
    )
    assert int(rep["total_steps"]) >= cap


def test_core_collapse_and_split_burn_graduate_via_other_alpha_mlt(
    tmp_path: pathlib.Path,
) -> None:
    """`12M_pre_ms_to_core_collapse`, `20M_pre_ms_to_core_collapse`,
    `zams_to_cc_80`, and `split_burn_big_net` are graduated via `#231` and
    execute strictly (`allow_unsupported_controls=False`) through PyO3.
    """
    for case in (
        "12M_pre_ms_to_core_collapse",
        "20M_pre_ms_to_core_collapse",
        "zams_to_cc_80",
        "split_burn_big_net",
    ):
        case_dir = runner_paths.resolve_case_dir("star", case)
        assert case_extras.resolve_case_extras("star", case_dir) is not None
        assert case_extras.classify_case_extras("star", case_dir) == "ported"

    cc12_dir = runner_paths.resolve_case_dir(
        "star", "12M_pre_ms_to_core_collapse"
    )
    rep = harness_runner.run_trace_inprocess(
        "star",
        cc12_dir,
        tmp_path / "out_12m_strict",
        max_steps=1,
        allow_unsupported_controls=False,
        extras_factory="tests.case_extras:resolve_case_extras",
    )
    assert int(rep["total_steps"]) >= 1


def test_unserved_star_handlers_detached_and_binaries_covered() -> None:
    """Every star case still marked `unported` in `extras_status.toml` stays
    detached, all Batch-4 graduated star cases are `ported`, and zero binary
    manifest cases remain `unported`.
    """
    ledger_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "benchmarks/history_harness/extras_status.toml"
    )
    ledger = tomllib.loads(ledger_path.read_text(encoding="utf-8"))

    star_unported = [
        c["case"]
        for c in ledger["cases"]
        if c["suite"] == "star" and c["status"] == "unported"
    ]
    for case in star_unported:
        case_dir = runner_paths.resolve_case_dir("star", case)
        assert case_extras.match_case_extras("star", case_dir) is not None
        assert case_extras.resolve_case_extras("star", case_dir) is None
        assert case_extras.classify_case_extras("star", case_dir) == "unported"

    binary_unported = [
        c["case"]
        for c in ledger["cases"]
        if c["suite"] == "binary" and c["status"] == "unported"
    ]
    assert binary_unported == []

    star_ported = [
        c["case"]
        for c in ledger["cases"]
        if c["suite"] == "star" and c["status"] == "ported"
    ]
    assert len(star_ported) >= 26
    assert set(_BATCH4_GRADUATED_STAR_CASES) <= set(star_ported)


class _NonDictStartupExtras:
    """Hook object whose `extras_startup` returns a non-dict, non-None value."""

    def extras_startup(self, snapshot: dict[str, object], restart: bool) -> str:
        return "not a dict"


class _NonDictUpdatesExtras:
    """Hook object whose `extras_check_model` returns non-dict `updates`."""

    def extras_check_model(
        self, snapshot: dict[str, object]
    ) -> dict[str, object]:
        return {"action": "keep_going", "updates": ["mixing_length_alpha"]}


def _non_dict_startup_factory(suite: str, case_dir: pathlib.Path) -> object:
    return _NonDictStartupExtras()


def _non_dict_updates_factory(suite: str, case_dir: pathlib.Path) -> object:
    return _NonDictUpdatesExtras()


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        ("_non_dict_startup_factory", "must return None, a dict"),
        ("_non_dict_updates_factory", "expected a dict"),
    ],
)
def test_adapter_rejects_non_dict_hook_returns(
    factory: str, match: str, tmp_path: pathlib.Path
) -> None:
    """A hook that returns updates in any form other than a dict stops the run
    with an error instead of having the value ignored.
    """
    case_dir = runner_paths.resolve_case_dir("star", "semiconvection")
    with pytest.raises(Exception, match=match):
        harness_runner.run_trace_inprocess(
            "star",
            case_dir,
            tmp_path / f"out_{factory}",
            max_steps=1,
            allow_unsupported_controls=True,
            extras_factory=f"tests.harness.test_case_extras_batch4:{factory}",
        )


def test_astero_adipls_resolves_and_graduated_in_extras_status(
    tmp_path: pathlib.Path,
) -> None:
    """`astero_adipls` matches by Fortran source and is `ported` in ledger."""
    orig = runner_paths.resolve_case_dir("astero", "astero_adipls")
    assert isinstance(
        case_extras.match_case_extras("astero", orig),
        astero_extras.AsteroAdiplsExtras,
    )
    assert isinstance(
        case_extras.resolve_case_extras("astero", orig),
        astero_extras.AsteroAdiplsExtras,
    )
    assert case_extras.classify_case_extras("astero", orig) == "ported"

    moved = tmp_path / "renamed_astero_adipls"
    shutil.copytree(orig / "src", moved / "src")
    assert case_extras.classify_case_extras("astero", moved) == "ported"
    (moved / "src" / "run_star_extras.f90").unlink()
    assert case_extras.match_case_extras("astero", moved) is None

    ledger_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "benchmarks/history_harness/extras_status.toml"
    )
    ledger = tomllib.loads(ledger_path.read_text(encoding="utf-8"))
    by_case = {(c["suite"], c["case"]): c for c in ledger["cases"]}
    assert by_case[("astero", "astero_adipls")]["status"] == "ported"


def test_astero_adipls_pyo3_binding_and_extras_unit(
    tmp_path: pathlib.Path,
) -> None:
    """Exercise `AsteroAdipls` error checks, caching, and extras hook."""
    orig = runner_paths.resolve_case_dir("astero", "astero_adipls")

    empty_dir = tmp_path / "missing_adipls"
    empty_dir.mkdir()
    (empty_dir / "inlist_astero_search_controls").write_text(
        "&astero_search_controls\n  oscillation_code = 'adipls'\n/\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        _rust.AsteroAdipls(str(empty_dir))

    # Default `do_redistribute_mesh = .true.` requires `redistrb.c.pruned.in`.
    no_redistrb = tmp_path / "no_redistrb"
    no_redistrb.mkdir()
    shutil.copy2(
        orig / "adipls.c.pruned.in", no_redistrb / "adipls.c.pruned.in"
    )
    (no_redistrb / "inlist_astero_search_controls").write_text(
        "&astero_search_controls\n  oscillation_code = 'adipls'\n/\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        _rust.AsteroAdipls(str(no_redistrb))

    gyre_code = tmp_path / "wrong_osc_code"
    gyre_code.mkdir()
    shutil.copy2(orig / "adipls.c.pruned.in", gyre_code / "adipls.c.pruned.in")
    (gyre_code / "inlist_astero_search_controls").write_text(
        "&astero_search_controls\n"
        "  oscillation_code = 'gyre'\n"
        "  do_redistribute_mesh = .false.\n"
        "/\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        _rust.AsteroAdipls(str(gyre_code))

    # Capture a real `StarModelHandle` from a 1-step `astero_adipls` trace.
    captured: dict[str, Any] = {}

    class _HandleCaptureProbe:
        wants_star_model = True

        def extras_after_evolve(self, state: dict[str, Any]) -> None:
            captured["handle"] = state["star_model"]
            captured["photosphere_r"] = float(state["photosphere_r"])
            captured["cgrav0"] = float(state["cgrav"][0])
            captured["star_mass"] = float(state["star_mass"])

    _rust.trace_astero_case(
        str(orig),
        str(tmp_path / "cap_out"),
        max_steps_per_stage=1,
        allow_unsupported_controls=False,
        extras=_HandleCaptureProbe(),
    )
    handle = captured["handle"]
    r_cm = constants.RSUN * captured["photosphere_r"]
    g_cgs = captured["cgrav0"]
    m_g = constants.MSUN * captured["star_mass"]

    # `orig` is the shared test-inputs tree: ADIPLS writes elsewhere.
    adipls = _rust.AsteroAdipls(
        str(orig), output_root=str(tmp_path / "adipls_out")
    )
    with pytest.raises(RuntimeError, match="before store_model"):
        adipls.get_one_el_info(
            handle,
            0,
            50.0,
            1000.0,
            200,
            r_cm,
            g_cgs,
            m_g,
            True,
            False,
            True,
            False,
            False,
        )
    # Redistribution of this model is undefined upstream: the case's
    # redistrb.c.pruned.in sets nn_redist = 2001, astero allocates the new
    # mesh with that many points (astero/private/adipls_support.f90:311-312),
    # and srdist writes xn(n), an(1,n) for every one of the model's nh > 2001
    # points (srdist.c.d.f:839, 911), past the end of both arrays. The case
    # itself never redistributes: its run_star_extras.f90 passes
    # do_redistribute_mesh = .false. (:245). So the call is the explicit
    # error of #169.
    with pytest.raises(RuntimeError, match=r"outside its arrays.*#169"):
        adipls.get_one_el_info(
            handle,
            0,
            50.0,
            1000.0,
            200,
            r_cm,
            g_cgs,
            m_g,
            True,
            False,
            True,
            True,
            True,
        )
    with pytest.raises(ValueError, match="overflows i32"):
        adipls.get_one_el_info(
            handle,
            1 << 40,
            50.0,
            1000.0,
            200,
            r_cm,
            g_cgs,
            m_g,
            True,
            False,
            True,
            False,
            True,
        )

    l0_modes = adipls.get_one_el_info(
        handle,
        0,
        50.0,
        1000.0,
        200,
        r_cm,
        g_cgs,
        m_g,
        True,
        False,
        True,
        False,
        True,
    )
    assert len(l0_modes) >= 5
    assert all(m[0] == 0 and m[4] > 0.0 and m[3] > 0.0 for m in l0_modes)
    assert [m[4] for m in l0_modes] == sorted(m[4] for m in l0_modes)

    # Reuse the cached AMDL store (`store_for_adipls=False`) for `l=1`.
    l1_modes = adipls.get_one_el_info(
        handle,
        1,
        50.0,
        1000.0,
        200,
        r_cm,
        g_cgs,
        m_g,
        True,
        False,
        True,
        False,
        False,
    )
    assert len(l1_modes) >= 5
    assert all(m[0] == 1 for m in l1_modes)

    ex = astero_extras.AsteroAdiplsExtras()
    assert ex.wants_star_model is True
    ex.extras_startup({"case_dir": str(orig)}, False)
    base_state: dict[str, Any] = {
        "case_dir": str(orig),
        "star_model": handle,
        "photosphere_r": captured["photosphere_r"],
        "cgrav": [captured["cgrav0"]],
        "star_mass": captured["star_mass"],
        "x_ctrl": [375.0],
        "model_number": 49,
    }
    assert ex.extras_check_model(base_state) == "keep_going"
    assert len(ex.calls) == 0
    assert ex.extras_check_model({**base_state, "model_number": 50}) == (
        "keep_going"
    )
    assert len(ex.calls) == 1 and ex.calls[0][0] == 50

    n4_freq = next(m[4] for m in l0_modes if m[1] == 4)
    ex.extras_after_evolve({**base_state, "x_ctrl": [n4_freq]})
    assert ex.okay is True
    assert ex.actual_freq == pytest.approx(n4_freq)
    ex.extras_after_evolve({**base_state, "x_ctrl": [n4_freq * 1.1]})
    assert ex.okay is False


def test_astero_adipls_runs_strict_live_through_pyo3_adapter(
    tmp_path: pathlib.Path,
) -> None:
    """`astero/astero_adipls` runs strictly (`controls_ignored=False`) and
    executes `AsteroAdiplsExtras` at model 50 and `extras_after_evolve`.
    """
    case_dir = runner_paths.resolve_case_dir("astero", "astero_adipls")
    rep = harness_runner.run_trace_inprocess(
        "astero",
        case_dir,
        tmp_path / "out_astero_adipls",
        max_steps=50,
        allow_unsupported_controls=False,
        extras_factory="tests.case_extras:resolve_case_extras",
    )
    assert int(rep["total_steps"]) == 50


def _load_adipls_mode_oracle(
    tsv_path: pathlib.Path,
) -> list[tuple[int, int, int, float, float]]:
    """Return `(el, order, em, cyclic_freq_uhz, inertia)` from an oracle TSV."""
    rows: list[tuple[int, int, int, float, float]] = []
    for line in tsv_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("MODE\t"):
            continue
        parts = line.split("\t")
        el = int(parts[3])
        order = int(parts[4])
        em = int(parts[5])
        freq = struct.unpack(">d", bytes.fromhex(parts[6]))[0]
        inertia = struct.unpack(">d", bytes.fromhex(parts[7]))[0]
        rows.append((el, order, em, freq, inertia))
    return rows


def _load_pulse_tap_mode_oracle(
    tsv_path: pathlib.Path,
) -> dict[int, list[tuple[int, float, float]]]:
    """Return `{el: [(n_pg, freq_uhz, inertia), ...]}` from `modes.tsv`."""
    assert tsv_path.is_file(), f"Missing MESA pulse_tap oracle: {tsv_path}"
    by_el: dict[int, list[tuple[int, float, float]]] = {}
    with tsv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            el = int(row["l"])
            order = int(row["n_pg"])
            freq = struct.unpack(
                ">d", bytes.fromhex(row["freq_uHz_bits"].removeprefix("0x"))
            )[0]
            inertia = struct.unpack(
                ">d", bytes.fromhex(row["inertia_bits"].removeprefix("0x"))
            )[0]
            by_el.setdefault(el, []).append((order, freq, inertia))
    return by_el


def test_surface_effects_resolution_relocation_and_ledger(
    tmp_path: pathlib.Path,
) -> None:
    """`surface_effects` resolves regardless of dir name and ledger status."""
    orig = runner_paths.resolve_case_dir("astero", "surface_effects")
    matched = case_extras.match_case_extras("astero", orig)
    assert isinstance(matched, astero_extras.SurfaceEffectsExtras)
    resolved = case_extras.resolve_case_extras("astero", orig)
    assert isinstance(resolved, astero_extras.SurfaceEffectsExtras)
    assert not hook_is_active(resolved, "set_param")
    assert getattr(resolved, "unported_routines", ()) == ()
    assert case_extras.classify_case_extras("astero", orig) == "ported"

    relocated = tmp_path / "renamed_surface_effects_case"
    shutil.copytree(orig, relocated)
    assert isinstance(
        case_extras.resolve_case_extras("astero", relocated),
        astero_extras.SurfaceEffectsExtras,
    )

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    ledger_path = repo_root / "benchmarks/history_harness/extras_status.toml"
    ledger = tomllib.loads(ledger_path.read_text(encoding="utf-8"))
    entries = [
        row
        for row in ledger["cases"]
        if row["suite"] == "astero" and row["case"] == "surface_effects"
    ]
    assert len(entries) == 1
    assert entries[0]["status"] == "ported"
    assert "issue" not in entries[0]


def test_surface_effects_pyo3_bindings_and_error_guards(
    zams_star_model: _rust.RustStarModel, tmp_path: pathlib.Path
) -> None:
    """Test `astero_parse_search_controls`, `astero_interpolate_l0_inertia`,
    `get_astero_one_el_info`, and `SurfaceEffectsExtras` error guards.
    """
    orig = runner_paths.resolve_case_dir("astero", "surface_effects")
    ctrl = _rust.astero_parse_search_controls(str(orig))
    assert ctrl["oscillation_code"] == "adipls"
    assert ctrl["delta_nu"] == pytest.approx(135.54)
    assert ctrl["nu_max"] == pytest.approx(3090.0)
    assert ctrl["correction_scheme"] == "kjeldsen"
    assert ctrl["correction_b"] == pytest.approx(4.9)
    assert ctrl["correction_factor"] == pytest.approx(1.0)
    assert ctrl["nu_lower_factor"] == pytest.approx(0.8)
    assert ctrl["nu_upper_factor"] == pytest.approx(1.2)
    assert ctrl["iscan_factor"] == [15.0, 15.0, 15.0, 15.0]
    assert ctrl["nl"] == [23, 21, 20, 17]
    assert ctrl["l0_n_obs"] == [float(n) for n in range(6, 29)]
    assert [len(v) for v in ctrl["freq_target"]] == [23, 21, 20, 17]
    assert [len(v) for v in ctrl["freq_sigma"]] == [23, 21, 20, 17]
    assert ctrl["add_atmosphere"] is False
    assert ctrl["keep_surface_point"] is False
    assert ctrl["add_center_point"] is True
    assert ctrl["do_redistribute_mesh"] is False

    bad_dir = tmp_path / "missing_controls"
    bad_dir.mkdir()
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError, OSError)):
        _rust.astero_parse_search_controls(str(bad_dir))

    unk_dir = tmp_path / "unknown_control"
    unk_dir.mkdir()
    (unk_dir / "inlist_astero_search_controls").write_text(
        "&astero_search_controls\n  not_a_real_key_xyz = .true.\n/\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"unsupported|unknown|not_a_real_key"):
        _rust.astero_parse_search_controls(str(unk_dir), False)
    with pytest.raises(ValueError, match=r"unsupported|unknown|not_a_real_key"):
        _rust.astero_parse_search_controls(str(unk_dir), True)

    pg_ok = tmp_path / "pgstar_valid"
    pg_ok.mkdir()
    (pg_ok / "inlist").write_text(
        "&star_job\n  pgstar_flag = .true.\n/\n", encoding="utf-8"
    )
    (pg_ok / "inlist_astero_search_controls").write_text(
        "&astero_search_controls\n"
        "  oscillation_code = 'adipls'\n"
        "/\n"
        "&astero_pgstar_controls\n"
        "  echelle_win_flag = .true.\n"
        "/\n",
        encoding="utf-8",
    )
    parsed_pg = _rust.astero_parse_search_controls(str(pg_ok), False)
    assert parsed_pg["oscillation_code"] == "adipls"

    pg_bad = tmp_path / "pgstar_bogus_active"
    pg_bad.mkdir()
    (pg_bad / "inlist").write_text(
        "&star_job\n  pgstar_flag = .true.\n/\n", encoding="utf-8"
    )
    (pg_bad / "inlist_astero_search_controls").write_text(
        "&astero_search_controls\n"
        "  oscillation_code = 'adipls'\n"
        "/\n"
        "&astero_pgstar_controls\n"
        "  bogus_astero_plot_key = 1\n"
        "/\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"bogus_astero_plot_key|unknown"):
        _rust.astero_parse_search_controls(str(pg_bad), False)

    pg_inactive = tmp_path / "pgstar_bogus_inactive"
    pg_inactive.mkdir()
    (pg_inactive / "inlist").write_text(
        "&star_job\n  pgstar_flag = .false.\n/\n", encoding="utf-8"
    )
    (pg_inactive / "inlist_astero_search_controls").write_text(
        "&astero_search_controls\n"
        "  oscillation_code = 'adipls'\n"
        "/\n"
        "&astero_pgstar_controls\n"
        "  bogus_astero_plot_key = 1\n"
        "/\n",
        encoding="utf-8",
    )
    assert (
        _rust.astero_parse_search_controls(str(pg_inactive), False)[
            "oscillation_code"
        ]
        == "adipls"
    )
    assert (
        _rust.astero_parse_search_controls(str(orig), True)["oscillation_code"]
        == "adipls"
    )

    l0_f = np.array([1000.0, 1200.0, 1400.0], dtype=np.float64)
    l0_i = np.array([1.0, 3.0, 7.0], dtype=np.float64)
    assert _rust.astero_interpolate_l0_inertia(900.0, l0_f, l0_i) == (
        pytest.approx(1.0)
    )
    assert _rust.astero_interpolate_l0_inertia(1100.0, l0_f, l0_i) == (
        pytest.approx(2.0)
    )
    assert _rust.astero_interpolate_l0_inertia(1500.0, l0_f, l0_i) == (
        pytest.approx(7.0)
    )
    empty = np.array([], dtype=np.float64)
    assert _rust.astero_interpolate_l0_inertia(1100.0, empty, empty) == (
        pytest.approx(0.0)
    )
    with pytest.raises(ValueError, match="length"):
        _rust.astero_interpolate_l0_inertia(
            1100.0, l0_f, np.array([1.0, 2.0], dtype=np.float64)
        )

    snap = _rust.star_extras_snapshot(
        zams_star_model, str(tmp_path), include_history=False
    )
    del snap
    captured: dict[str, Any] = {}

    class _HandleCapture:
        wants_star_model = True

        def extras_after_evolve(self, state: dict[str, Any]) -> None:
            captured["handle"] = state["star_model"]

    case_copy = tmp_path / "surface_cap"
    shutil.copytree(orig, case_copy)
    _rust.trace_astero_case(
        str(case_copy),
        str(tmp_path / "cap_out"),
        max_steps_per_stage=1,
        allow_unsupported_controls=False,
        extras=_HandleCapture(),
    )
    handle = captured["handle"]
    adipls = _rust.AsteroAdipls(
        str(orig), output_root=str(tmp_path / "adipls_out")
    )
    with pytest.raises(RuntimeError, match="before store_model"):
        adipls.get_astero_one_el_info(handle, 0, 800.0, 4000.0, 200, 0.0, False)
    with pytest.raises(RuntimeError, match="overflows i32"):
        adipls.get_astero_one_el_info(
            handle, 1 << 40, 800.0, 4000.0, 200, 0.0, True
        )
    modes_l0 = adipls.get_astero_one_el_info(
        handle, 0, 800.0, 4200.0, 345, 0.0, True
    )
    assert len(modes_l0) >= 23
    assert all(m[0] == 0 and m[3] > 0.0 and m[4] > 0.0 for m in modes_l0)
    assert [m[4] for m in modes_l0] == sorted(m[4] for m in modes_l0)
    modes_l1 = adipls.get_astero_one_el_info(
        handle, 1, 900.0, 4200.0, 315, 135.5, False
    )
    assert len(modes_l1) >= 21
    assert all(m[0] == 1 for m in modes_l1)

    no_targets = tmp_path / "no_targets"
    shutil.copytree(orig, no_targets)
    (no_targets / "src" / "targets.inc").unlink()
    ex = astero_extras.SurfaceEffectsExtras()
    with pytest.raises(RuntimeError, match="extras_startup"):
        ex.extras_after_evolve(
            {"case_dir": str(no_targets), "star_model": handle}
        )
    with pytest.raises(FileNotFoundError):
        ex.extras_startup({"case_dir": str(no_targets)}, False)

    bad_targets = tmp_path / "bad_targets"
    shutil.copytree(orig, bad_targets)
    (bad_targets / "src" / "targets.inc").write_text(
        "target_a3 = -1.0d-18\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Missing required targets"):
        ex.extras_startup({"case_dir": str(bad_targets)}, False)


def test_surface_effects_live_strict_and_mesa_mode_oracles(
    tmp_path: pathlib.Path,
) -> None:
    """Uncapped strict run matches `SurfaceEffectsExtras` checks and MESA 26.4.1
    ADIPLS mode frequency oracles (`c000002`, `c000004`).
    """
    orig = runner_paths.resolve_case_dir("astero", "surface_effects")
    work_case = tmp_path / "surface_effects"
    shutil.copytree(orig, work_case)

    ex = astero_extras.SurfaceEffectsExtras()
    rep = _rust.trace_astero_case(
        str(work_case),
        str(tmp_path / "out_surface_effects"),
        max_steps_per_stage=None,
        allow_unsupported_controls=False,
        numerics_mode="strict",
        extras=ex,
    )
    assert rep["passed"] is True
    assert rep["assertions_passed"] is True
    assert ex.okay is True

    for key in ("a3", "b3", "b1", "p0", "p1", "s0", "s1"):
        val = ex.perfect_results[key]
        tgt = ex.targets[f"target_{key}"]
        assert abs(val / tgt - 1.0) < 1.0e-12

    a_div_r = ex.solar_results["a_div_r"]
    assert abs(a_div_r / ex.targets["target_a_div_r"] - 1.0) < 10.0
    assert a_div_r < 0.0
    assert ex.solar_results["a3"] <= 0.0
    assert ex.solar_results["b3"] <= 0.0
    assert ex.solar_results["p0"] <= 0.0
    assert ex.solar_results["s0"] <= 0.0
    assert ex.solar_results["s1"] >= 0.0
    assert ex.delta_nu_model > 100.0

    freqs_path = work_case / "freqs.dat"
    assert ex.freqs_dat_path == freqs_path
    assert freqs_path.is_file()
    dat_lines = freqs_path.read_text(encoding="utf-8").splitlines()
    assert len(dat_lines) == 82
    assert dat_lines[0].split() == ["l", "obs", "obs_sigma", "freq", "inertia"]

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    oracle_dir = repo_root / "benchmarks/fortran_mesa/adipls_oracles/data"
    oracle_l1 = _load_adipls_mode_oracle(
        oracle_dir / "astero__surface_effects__c000002.modes.tsv"
    )
    oracle_l3 = _load_adipls_mode_oracle(
        oracle_dir / "astero__surface_effects__c000004.modes.tsv"
    )
    # `benchmarks/fortran_mesa/adipls_oracles/results/libm_effect.tsv` shows
    # ADIPLS matches MESA at 0 ULP across all 110 `surface_effects` modes on the
    # same model; `rel=1e-5` (freq) / `1e-4` (inertia) envelopes the 1-step
    # `spyres-star` evolution residual before `extras_after_evolve`.
    for el, oracle_rows in ((1, oracle_l1), (3, oracle_l3)):
        by_order = {row[1]: (row[4], row[3]) for row in ex.raw_modes[el]}
        assert len(oracle_rows) > 10
        for _el, order, _em, freq_ref, inertia_ref in oracle_rows:
            assert order in by_order
            freq_got, inertia_got = by_order[order]
            assert freq_got == pytest.approx(freq_ref, rel=1.0e-5)
            assert inertia_got == pytest.approx(inertia_ref, rel=1.0e-4)

    pulse_tap_path = (
        fetch.resolve_mesa_histories_dir()
        / "runs/astero/surface_effects/pulse_tap/modes.tsv"
    )
    pulse_tap = _load_pulse_tap_mode_oracle(pulse_tap_path)
    expected_counts = {0: 31, 1: 27, 2: 28, 3: 24}
    for el, count in expected_counts.items():
        # ADIPLS emits multiple modes at the same `n_pg` (`l=0, n_pg=32` and
        # `l=2, n_pg=31`), so compare sorted `(n_pg, freq, inertia)` tuples
        # 1-to-1.
        tap_rows = sorted(pulse_tap[el])
        got_rows = sorted((row[1], row[4], row[3]) for row in ex.raw_modes[el])
        assert len(tap_rows) == count
        assert len(got_rows) == count
        for (order_got, freq_got, inertia_got), (
            order_ref,
            freq_ref,
            inertia_ref,
        ) in zip(got_rows, tap_rows, strict=True):
            assert order_got == order_ref
            assert freq_got == pytest.approx(freq_ref, rel=1.0e-5)
            assert inertia_got == pytest.approx(inertia_ref, rel=1.0e-4)


def test_example_astero_extras_after_evolve_branches(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`ExampleAsteroExtras.extras_after_evolve` matches MESA chi2 gates."""
    ex = astero_extras.ExampleAsteroExtras()
    assert ex.unported_routines == ()

    res_ok = ex.extras_after_evolve({"best_chi2": 2.800488})
    assert res_ok == {
        "termination_code_slot": "t_xtra1",
        "termination_code_str": "good chi^2",
    }
    assert ex.best_chi2 == pytest.approx(2.800488)
    assert ex.termination_code_str == "good chi^2"
    assert ex.testhub_extras == {"chi2": pytest.approx(2.800488)}
    assert "chi square within limit" in capsys.readouterr().out

    for bad_nonpos in (-1.0, 0.0):
        assert ex.extras_after_evolve({"best_chi2": bad_nonpos}) is None
        assert ex.termination_code_str is None
        assert ex.testhub_extras == {"chi2": bad_nonpos}
        assert "ERROR: failed to evaluate chi square" in capsys.readouterr().out

    for small in (0.5, 1.0):
        assert ex.extras_after_evolve({"best_chi2": small}) is None
        assert ex.termination_code_str is None
        assert "bogus chi square ???  value too small??" in (
            capsys.readouterr().out
        )

    for large in (15.0, 1.0e5, float("nan")):
        assert ex.extras_after_evolve({"best_chi2": large}) is None
        assert ex.termination_code_str is None
        assert "ERROR: chi square too large" in capsys.readouterr().out


def test_example_astero_relocation_and_other_search_cases(
    tmp_path: pathlib.Path,
) -> None:
    """`ExampleAsteroExtras` matches by digest regardless of directory name."""
    raw_ex = runner_paths.resolve_case_dir("astero", "example_astero")
    relocated = tmp_path / "renamed_astero_copy"
    shutil.copytree(raw_ex, relocated)

    matched = case_extras.match_case_extras("astero", relocated)
    resolved = case_extras.resolve_case_extras("astero", relocated)
    assert isinstance(matched, astero_extras.ExampleAsteroExtras)
    assert isinstance(resolved, astero_extras.ExampleAsteroExtras)
    assert matched.unported_routines == ()
    assert case_extras.classify_case_extras("astero", relocated) == "ported"

    newuoa_dir = runner_paths.resolve_case_dir("astero", "fast_newuoa")
    newuoa = case_extras.match_case_extras("astero", newuoa_dir)
    assert type(newuoa) is astero_extras.SearchAsteroExtras
    assert case_extras.classify_case_extras("astero", newuoa_dir) == "ported"

    for case_name, expected_cls in (
        ("fast_scan_grid", astero_extras.SampleFilesAsteroExtras),
        ("fast_simplex", astero_extras.SampleFilesAsteroExtras),
        ("fast_from_file", astero_extras.FastFromFileAsteroExtras),
    ):
        cdir = runner_paths.resolve_case_dir("astero", case_name)
        handler = case_extras.match_case_extras("astero", cdir)
        assert type(handler) is expected_cls
        assert handler.unported_routines == ()
        assert case_extras.classify_case_extras("astero", cdir) == "ported"
        assert case_extras.resolve_case_extras("astero", cdir) is not None


def _sample_files_snapshot(
    results_dir: pathlib.Path, next_sample_number: int
) -> dict[str, Any]:
    """Post-evolve snapshot fields `extras_after_evolve` reads (MESA names)."""
    return {
        "astero_results_directory": str(results_dir),
        "next_sample_number": next_sample_number,
        "num_digits": 4,
        "sample_results_prefix": "sample_",
        "best_model_fgong_filename": "best.fgong",
        "best_model_gyre_filename": "best.gyre",
        "best_model_profile_filename": "best.profile",
        "best_model_save_model_filename": "best.mod",
    }


@pytest.mark.parametrize(
    "case_name", ["fast_scan_grid", "fast_simplex", "fast_from_file"]
)
def test_search_extras_after_evolve_moves_best_model_files(
    tmp_path: pathlib.Path, case_name: str
) -> None:
    """`extras_after_evolve` renames `best.*` to `sample_<N+1>.*`.

    `astero/test_suite/fast_{from_file,scan_grid,simplex}/src/
    run_star_extras.f90` moves the four `best_model_*` files with
    `skip_errors=.true.`; an absent file (sample quit on bad chi-squared) is
    skipped and an existing target is replaced.
    """
    handler = case_extras.match_case_extras(
        "astero", runner_paths.resolve_case_dir("astero", case_name)
    )
    assert handler is not None
    out = tmp_path / "outputs"
    out.mkdir()
    for ext in (".fgong", ".gyre", ".profile", ".mod"):
        (out / f"best{ext}").write_text(f"best{ext}")
    (out / "sample_0003.mod").write_text("stale")

    # Sample 2 accepted so far, so this track becomes sample 3.
    assert handler.extras_after_evolve(_sample_files_snapshot(out, 3)) is None
    for ext in (".fgong", ".gyre", ".profile", ".mod"):
        assert not (out / f"best{ext}").exists()
        assert (out / f"sample_0003{ext}").read_text() == f"best{ext}"

    # Nothing left to move for the next track: skipped without error.
    assert handler.extras_after_evolve(_sample_files_snapshot(out, 4)) is None
    assert sorted(p.name for p in out.iterdir()) == [
        "sample_0003.fgong",
        "sample_0003.gyre",
        "sample_0003.mod",
        "sample_0003.profile",
    ]


def test_search_extras_after_evolve_number_field_overflow(
    tmp_path: pathlib.Path,
) -> None:
    """A sample number wider than `num_digits` formats as `(iN.N)` stars."""
    handler = astero_extras.SampleFilesAsteroExtras()
    out = tmp_path / "outputs"
    out.mkdir()
    (out / "best.mod").write_text("m")
    snap = _sample_files_snapshot(out, 12345)
    handler.extras_after_evolve(snap)
    assert (out / "sample_****.mod").read_text() == "m"


def test_astero_after_evolve_pyo3_hook_and_validation(
    tmp_path: pathlib.Path,
) -> None:
    """PyO3 `extras_after_evolve` passes `best_chi2` and validates returns."""
    raw_ast = runner_paths.resolve_case_dir("astero", "example_astero")
    clean_ast = tmp_path / "example_astero"
    star.copy_cleaned_case(raw_ast, clean_ast, suite="astero")

    base = astero_extras.ExampleAsteroExtras()
    captured: list[dict[str, Any]] = []

    class _Xtra1Hooks:
        def set_param(
            self, snap: dict[str, Any], name: str, val: float
        ) -> dict[str, Any]:
            return base.set_param(snap, name, val)

        def set_constraint_value(self, snap: dict[str, Any], name: str) -> Any:
            return base.set_constraint_value(snap, name)

        def extras_after_evolve(self, snap: dict[str, Any]) -> dict[str, str]:
            captured.append(dict(snap))
            return {
                "termination_code_slot": "t_xtra1",
                "termination_code_str": "good chi^2",
            }

    rep = astero.run_astero_test_suite_case(
        clean_ast,
        max_steps_per_stage=2,
        verify_restart=False,
        extras=_Xtra1Hooks(),
    )
    assert len(captured) == 1
    snap = captured[0]
    for key in (
        "best_chi2",
        "model_number",
        "star_age",
        "star_mass",
        "teff",
        "photosphere_r",
        "photosphere_l",
        "surface_h1",
        "surface_he3",
        "surface_he4",
    ):
        assert key in snap
    assert snap["model_number"] >= 2
    assert snap["best_chi2"] == -1.0
    # Search state of `astero_def` that case routines read (`#162`): the
    # track becomes sample 1 because no sample has been accepted yet.
    assert pathlib.Path(snap["astero_results_directory"]).name == "outputs"
    assert pathlib.Path(snap["astero_results_directory"]).is_absolute()
    assert snap["next_sample_number"] == 1
    assert snap["num_digits"] == 4
    assert snap["sample_results_prefix"] == "sample_"
    for key in (
        "best_model_fgong_filename",
        "best_model_gyre_filename",
        "best_model_profile_filename",
        "best_model_save_model_filename",
    ):
        assert snap[key] == ""
    assert (
        rep["termination_code"]
        == "astero_use_first_values_samples=1_best_chi2=1.000000e99_"
        "term=good chi^2"
    )
    assert rep["stages"][0]["model_number"] == snap["model_number"]
    assert rep["stages"][0]["termination_code"] == "good chi^2"
    assert rep["termination_code"].endswith("_term=good chi^2")

    class _BlankAfterEvolveHooks(_Xtra1Hooks):
        def extras_after_evolve(self, snap: dict[str, Any]) -> dict[str, str]:
            return {
                "termination_code_slot": "t_xtra1",
                "termination_code_str": "   ",
            }

    rep_blank = astero.run_astero_test_suite_case(
        clean_ast,
        max_steps_per_stage=2,
        verify_restart=False,
        extras=_BlankAfterEvolveHooks(),
    )
    assert rep_blank["stages"][0]["termination_code"] == ""
    assert rep_blank["termination_code"].endswith("_term=")

    class _BadAfterEvolveHooks(_Xtra1Hooks):
        def extras_after_evolve(self, snap: dict[str, Any]) -> Any:
            return {"unknown_key": "xtra1"}

    with pytest.raises((ValueError, RuntimeError), match="unknown return dict"):
        astero.run_astero_test_suite_case(
            clean_ast,
            max_steps_per_stage=2,
            verify_restart=False,
            extras=_BadAfterEvolveHooks(),
        )


def test_binary_other_wind_msun_yr_receives_cached_photosphere_l(
    tmp_path: pathlib.Path,
) -> None:
    """`PyBinaryExtrasAdapter::other_wind_msun_yr` computes `(L1, M1, R1, T1)`
    from cached `s% L_phot` (`star/private/winds.f90:81-84,345`,
    `star/private/report.f90:327`).
    """
    cdir = tmp_path / "bin_other_wind"
    cdir.mkdir()
    (cdir / "inlist").write_text(
        "&binary_job\n"
        "  evolve_both_stars = .false.\n"
        "/\n"
        "&binary_controls\n"
        "  m1 = 1.0d0\n"
        "  m2 = 0.8d0\n"
        "  initial_period_in_days = 5.0d0\n"
        "/\n",
        encoding="utf-8",
    )
    (cdir / "inlist1").write_text(
        "&star_job\n/\n&kap\n  zbase = 0.02d0\n/\n"
        "&controls\n"
        "  initial_mass = 1.0d0\n"
        "  max_model_number = 1\n"
        "  use_other_wind = .true.\n"
        "  hot_wind_scheme = 'other'\n"
        "  cool_wind_RGB_scheme = 'other'\n"
        "  cool_wind_AGB_scheme = 'other'\n"
        "/\n",
        encoding="utf-8",
    )

    seen: list[tuple[float, float, float, float, float]] = []

    class _WindCaptureExtras:
        def other_wind_msun_yr(
            self,
            state: dict[str, Any],
            _star_idx: int,
            _ignore_rlof: bool,
            l_surf: float,
            m_surf: float,
            r_surf: float,
            t_surf: float,
        ) -> float:
            seen.append(
                (float(state["l_phot"]), l_surf, m_surf, r_surf, t_surf)
            )
            return -1.0e-12

    binary.run_binary_test_suite_case(
        cdir, max_steps_cap=1, extras=_WindCaptureExtras()
    )
    assert seen, "other_wind_msun_yr hook must be called"
    phot_l_lsun, l_surf, _m_surf, r_surf, t_surf = seen[0]
    expected_l = phot_l_lsun * constants.LSUN
    expected_r = math.sqrt(
        expected_l / (math.pi * constants.CRAD * constants.CLIGHT * t_surf**4)
    )
    assert l_surf == pytest.approx(expected_l, rel=1.0e-13)
    assert r_surf == pytest.approx(expected_r, rel=1.0e-13)


def test_binary_xtra_without_setter_errors_loudly(
    tmp_path: pathlib.Path,
) -> None:
    """Defining `binary_xtra` without `set_binary_xtra` must error loudly."""
    cdir = tmp_path / "bin_xtra_missing_setter"
    cdir.mkdir()
    (cdir / "inlist").write_text(
        "&binary_job\n  evolve_both_stars = .false.\n/\n"
        "&binary_controls\n"
        "  m1 = 1.0d0\n"
        "  m2 = 0.8d0\n"
        "  initial_period_in_days = 5.0d0\n"
        "/\n",
        encoding="utf-8",
    )
    (cdir / "inlist1").write_text(
        "&star_job\n/\n&kap\n  zbase = 0.02d0\n/\n"
        "&controls\n  initial_mass = 1.0d0\n  max_model_number = 1\n/\n",
        encoding="utf-8",
    )

    class _MissingSetterExtras:
        def binary_xtra(self) -> tuple[list[Any], list[Any], list[Any]]:
            return ([], [], [])

    with pytest.raises(TypeError, match="set_binary_xtra"):
        binary.run_binary_test_suite_case(
            cdir, max_steps_cap=1, extras=_MissingSetterExtras()
        )
