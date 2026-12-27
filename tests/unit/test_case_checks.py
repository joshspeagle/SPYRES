"""Unit tests for `scripts/lab/case_checks.py`."""

from __future__ import annotations

import math
import pathlib
import sys
from collections.abc import Sequence

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "lab"))

import case_checks as cc  # noqa: E402


def _write_profile_tsv(
    path: pathlib.Path,
    rows: Sequence[tuple[int, float, float, float, float, list[float], float]],
    *,
    with_face: bool = True,
) -> None:
    """Write a `star_run`-format `profiles/profile_*.tsv`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "k\tm_face_g\tdm_g\tln_r\tlum\tln_t\tln_rho\th1\the4\tx[0..n]"
    if with_face:
        header += (
            "\tface: grad_rad grad_t d_mix a mixing_type D_mix grada_face gradL"
        )
    lines = [header]
    for k, m_msun, dm_g, log_t, log_rho, xs, mix in rows:
        m_g = m_msun * cc.MSUN_G
        ln_t = log_t * cc.LN10
        ln_rho = log_rho * cc.LN10
        x_str = "\t".join(f"{x:.6e}" for x in xs)
        row = (
            f"{k}\t{m_g:.17e}\t{dm_g:.17e}\t0.0\t0.0\t"
            f"{ln_t:.17e}\t{ln_rho:.17e}\t0.7\t0.28\t{x_str}"
        )
        if with_face:
            row += f"\t0.0\t0.0\t0.0\t0.0\t{mix:.6e}\t0.0\t0.0\t0.0"
        lines.append(row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_mesa_profile(
    path: pathlib.Path, cols: list[str], rows: list[list[str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["1", "h", "v", "", "1", " ".join(cols)]
    body = [" ".join(r) for r in rows]
    path.write_text("\n".join(header + body) + "\n", encoding="utf-8")


def test_hb_2m_exact_first_step_below_05_and_max_pm5() -> None:
    # Pre-exhaustion row crosses Yc<0.50 with out-of-range core mass (0.01);
    # must be ignored. Post-exhaustion: row 2 has Yc=0.50 (NOT <0.50!),
    # row 3 has Yc=0.45 (<0.50!) -> exact value is mcore[3] = 0.202 (no interp).
    # Within ±5 post-exhaustion rows (indices 1..8), max is 0.205 at idx 5;
    # row 9 (0.299) is 6 rows away and must NOT enter max±5.
    hist = {
        "center_h1": [0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "center_he4": [
            0.40,
            0.80,
            0.50,
            0.45,
            0.42,
            0.40,
            0.38,
            0.36,
            0.34,
            0.30,
        ],
        "mass_conv_core": [
            0.01,
            0.15,
            0.18,
            0.202,
            0.201,
            0.205,
            0.200,
            0.199,
            0.198,
            0.299,
        ],
    }
    res = cc.check_hb_2M(hist)
    assert res.status == "PASS"
    assert res.details["mass_conv_core_y050"] == pytest.approx(0.202)
    assert res.details["max_pm5"] == pytest.approx(0.205)
    assert res.summary == "PASS (0.202 in [0.14,0.25]; max±5=0.205)"

    hist_fail = {
        "center_h1": [0.0, 0.0],
        "center_he4": [0.60, 0.40],
        "mass_conv_core": [0.26, 0.28],
    }
    res_fail = cc.check_hb_2M(hist_fail)
    assert res_fail.status == "FAIL"
    assert res_fail.details["mass_conv_core_y050"] == pytest.approx(0.28)
    assert res_fail.details["max_pm5"] == pytest.approx(0.28)

    res_na = cc.check_hb_2M({"center_he4": [0.60, 0.40]})
    assert res_na.status == "n/a"
    assert "no mass_conv_core" in res_na.summary


def test_hot_cool_wind_and_core_collapse_bounds() -> None:
    assert (
        cc.check_hot_cool_wind(
            {"log_L": [3.5, 4.1], "star_mass": [7.0, 6.75]}
        ).status
        == "PASS"
    )
    # Strict inequality on mass bounds (6.73 < M < 6.77).
    assert (
        cc.check_hot_cool_wind({"log_L": [4.1], "star_mass": [6.73]}).status
        == "FAIL"
    )
    assert (
        cc.check_hot_cool_wind({"log_L": [4.09], "star_mass": [6.75]}).status
        == "FAIL"
    )
    assert cc.check_hot_cool_wind({"log_L": [4.1]}).status == "n/a"

    # history.data reports fe_core_infall in km/s (cm/s * 1e-5); default limit
    # 1.0e7 cm/s equals 100 km/s.
    res_cc_ok = cc.check_core_collapse(
        "12M_pre_ms_to_core_collapse",
        {"fe_core_mass": [0.5, 1.3], "fe_core_infall": [1.0, 200.0]},
    )
    assert res_cc_ok.status == "PASS"
    assert "km/s" in res_cc_ok.summary
    assert res_cc_ok.details["fe_core_infall_limit_km_s"] == pytest.approx(
        100.0
    )
    assert (
        cc.check_core_collapse(
            "20M_pre_ms_to_core_collapse",
            {"fe_core_mass": [0.9], "fe_core_infall": [200.0]},
        ).status
        == "FAIL"
    )
    # Boundary: 100.0 km/s is not strictly > 100.0 km/s -> FAIL.
    assert (
        cc.check_core_collapse(
            "12M_pre_ms_to_core_collapse",
            {"fe_core_mass": [1.3], "fe_core_infall": [100.0]},
        ).status
        == "FAIL"
    )
    # Values below 100 km/s fail (regression guard vs raw cm/s comparison).
    assert (
        cc.check_core_collapse(
            "12M_pre_ms_to_core_collapse",
            {"fe_core_mass": [1.3], "fe_core_infall": [50.0]},
        ).status
        == "FAIL"
    )
    assert (
        cc.check_core_collapse("12M_pre_ms_to_core_collapse", {}).status
        == "n/a"
    )


def test_semiconvection_surface_and_center_first_tsv(
    tmp_path: pathlib.Path,
) -> None:
    # Surface-first shells: m=0.16 (none), 0.146 (k3, none), 0.140 (sc),
    # 0.136 (k2, sc), 0.126 (k1, conv), 0.10 (conv).
    # Note k3..=k2 has dq weights [1, 2, 1] -> logT mean = (7.20 + 2*7.25 +
    # 7.30)/4 = 7.25, logRho mean = (1.76 + 2*1.78 + 1.80)/4 = 1.78.
    rows: list[tuple[int, float, float, float, float, list[float], float]] = [
        (0, 0.160, 1.0, 7.00, 1.50, [0.7, 0.28, 0.02], cc.NO_MIXING),
        (1, 0.146, 1.0, 7.20, 1.76, [0.7, 0.28, 0.02], cc.NO_MIXING),
        (
            2,
            0.140,
            2.0,
            7.25,
            1.78,
            [0.7, 0.28, 0.02],
            cc.SEMICONVECTIVE_MIXING,
        ),
        (
            3,
            0.136,
            1.0,
            7.30,
            1.80,
            [0.7, 0.28, 0.02],
            cc.SEMICONVECTIVE_MIXING,
        ),
        (4, 0.126, 1.0, 7.40, 1.90, [0.7, 0.28, 0.02], cc.CONVECTIVE_MIXING),
        (5, 0.100, 1.0, 7.50, 2.00, [0.7, 0.28, 0.02], cc.CONVECTIVE_MIXING),
    ]
    surf_path = tmp_path / "profiles" / "profile_10.tsv"
    _write_profile_tsv(surf_path, rows)
    res_surf = cc.evaluate_case_dir("semiconvection", tmp_path)
    assert res_surf.status == "PASS"
    assert res_surf.details["k1"] == 4
    assert res_surf.details["k2"] == 3
    assert res_surf.details["k3"] == 1
    assert res_surf.details["avg_log_t"] == pytest.approx(7.25)
    assert res_surf.details["avg_log_rho"] == pytest.approx(1.78)

    # Identical physics stored center-first must produce identical result.
    rev_dir = tmp_path / "rev"
    _write_profile_tsv(
        rev_dir / "profiles" / "profile_5.tsv", list(reversed(rows))
    )
    res_rev = cc.evaluate_case_dir("semiconvection", rev_dir)
    assert res_rev.status == "PASS"
    assert res_rev.details["avg_log_t"] == pytest.approx(7.25)
    assert res_rev.details["avg_log_rho"] == pytest.approx(1.78)

    # Wrong mixing_type at k2 -> FAIL.
    bad_rows = list(rows)
    bad_rows[3] = (
        3,
        0.136,
        1.0,
        7.30,
        1.80,
        [0.7, 0.28, 0.02],
        cc.NO_MIXING,
    )
    bad_dir = tmp_path / "bad_mix"
    _write_profile_tsv(bad_dir / "profiles" / "profile_5.tsv", bad_rows)
    assert cc.evaluate_case_dir("semiconvection", bad_dir).status == "FAIL"

    # Missing face columns -> n/a.
    no_face_dir = tmp_path / "no_face"
    _write_profile_tsv(
        no_face_dir / "profiles" / "profile_5.tsv", rows, with_face=False
    )
    res_nf = cc.evaluate_case_dir("semiconvection", no_face_dir)
    assert res_nf.status == "n/a"
    assert "no mixing_type" in res_nf.summary

    # NaN mixing_type at shell -> n/a (must not coerce NaN to 0/no_mixing).
    nan_rows = list(rows)
    nan_rows[1] = (1, 0.146, 1.0, 7.20, 1.76, [0.7, 0.28, 0.02], math.nan)
    nan_dir = tmp_path / "nan_mix"
    _write_profile_tsv(nan_dir / "profiles" / "profile_5.tsv", nan_rows)
    assert cc.evaluate_case_dir("semiconvection", nan_dir).status == "n/a"

    # Missing profile altogether -> n/a (no profile).
    assert cc.evaluate_case_dir(
        "semiconvection", tmp_path / "empty"
    ).summary == ("n/a (no profile)")


def test_diffusion_smoothness_buggy_vs_proper_second_diff(
    tmp_path: pathlib.Path,
) -> None:
    # Linear ramp N2[k] = 100.0 + k for k = 0..199 (nz = 200, surface-first).
    # Exact centered 2nd difference is 0 everywhere.
    # MESA buggy formula computes:
    #   first iter (k=197, N2_00=N2[199]=299): |0.5*(297-299)|/299 = 1.0/299
    #   remaining 148 iters (k=196..49, N2_00=N2[k+1]): |0.5*(-1)|/(k+1)
    #   divided by n = 150.
    nz = 200
    n2 = [100.0 + float(k) for k in range(nz)]
    expected_buggy = (
        1.0 / n2[199] + sum(0.5 / n2[k + 1] for k in range(196, 48, -1))
    ) / 150.0

    cols = ["mass", "logT", "logRho", "dq", "brunt_N2_composition_term"]
    rows = [
        [f"{(nz - k) / nz:.6f}", "7.0", "1.0", f"{1.0 / nz:.6f}", f"{v:.12e}"]
        for k, v in enumerate(n2)
    ]
    prof_path = tmp_path / "LOGS" / "profile1.data"
    _write_mesa_profile(prof_path, cols, rows)
    res = cc.evaluate_case_dir("diffusion_smoothness", tmp_path)
    assert res.status == "PASS"
    assert res.details["proper_d2"] == pytest.approx(0.0, abs=1e-14)
    assert res.details["proper_terms"] == 150
    assert res.details["buggy_terms"] == 149
    assert res.details["mesa_buggy"] == pytest.approx(expected_buggy, rel=1e-12)
    assert res.summary == (
        f"PASS (proper={0.0:.2e} PASS, mesa={expected_buggy:.2e} PASS <0.05)"
    )

    # All 4 verdict combinations: overall PASS iff BOTH proper and mesa PASS.
    def _make_prof(values: list[float]) -> cc.ProfileData:
        return cc.ProfileData(
            source_path=prof_path,
            m_msun=[0.0] * len(values),
            dq=[1.0] * len(values),
            log_t=[7.0] * len(values),
            log_rho=[1.0] * len(values),
            mixing_type=None,
            brunt_n2_comp=values,
        )

    # (a) proper PASS, mesa FAIL: steep geometric ramp N2[k] = r^(nz - 1 - k)
    # where proper 2nd diff is (0.5*(r + 1/r) - 1) and mesa half-first-diff
    # is ~0.5*(r - 1). For r = 1.15: proper = 0.00978 < 0.05,
    # mesa = 0.0751 > 0.05.
    r = 1.15
    n2_geo = [r ** (nz - 1 - k) for k in range(nz)]
    res_pm = cc.check_diffusion_smoothness(_make_prof(n2_geo))
    assert res_pm.details["proper_pass"] is True
    assert res_pm.details["mesa_buggy_pass"] is False
    assert res_pm.status == "FAIL"
    assert "PASS, mesa=" in res_pm.summary and "FAIL <0.05)" in res_pm.summary

    # (b) proper FAIL, mesa PASS: period-2 zigzag 100 <-> 108 gives proper
    # 2nd diff ~0.077 (> 0.05, FAIL), while MESA's half-first-diff gives
    # ~0.038 (< 0.05, PASS).
    n2_zig = [100.0 if k % 2 == 0 else 108.0 for k in range(nz)]
    res_mp = cc.check_diffusion_smoothness(_make_prof(n2_zig))
    assert res_mp.details["proper_pass"] is False
    assert res_mp.details["mesa_buggy_pass"] is True
    assert res_mp.status == "FAIL"
    assert "FAIL, mesa=" in res_mp.summary and "PASS <0.05)" in res_mp.summary

    # (c) proper FAIL, mesa FAIL: inject a huge spike at k = 100.
    n2_bad = list(n2)
    n2_bad[100] = 4000.0
    rows_bad = [
        [f"{(nz - k) / nz:.6f}", "7.0", "1.0", f"{1.0 / nz:.6f}", f"{v:.12e}"]
        for k, v in enumerate(n2_bad)
    ]
    bad_dir = tmp_path / "bad"
    _write_mesa_profile(bad_dir / "LOGS" / "profile2.data", cols, rows_bad)
    res_bad = cc.evaluate_case_dir("diffusion_smoothness", bad_dir)
    assert res_bad.status == "FAIL"
    assert res_bad.details["proper_pass"] is False
    assert res_bad.details["mesa_buggy_pass"] is False
    assert res_bad.details["proper_d2"] > 0.05
    assert "FAIL, mesa=" in res_bad.summary and "FAIL <0.05)" in res_bad.summary

    # TSV profile without brunt_N2_composition_term -> n/a.
    tsv_dir = tmp_path / "tsv_only"
    _write_profile_tsv(
        tsv_dir / "profiles" / "profile_1.tsv",
        [(0, 1.0, 1.0, 7.0, 1.0, [0.7, 0.28], cc.NO_MIXING)],
    )
    res_tsv = cc.evaluate_case_dir("diffusion_smoothness", tsv_dir)
    assert res_tsv.status == "n/a"
    assert "no brunt_N2_composition_term" in res_tsv.summary


def test_stop_rule_and_unchecked_cases(tmp_path: pathlib.Path) -> None:
    r1 = cc.evaluate_case_dir("5M_cepheid_blue_loop", tmp_path)
    assert r1.status == "none" and "stop_rule" in r1.summary
    r2 = cc.evaluate_case_dir("cburn_inward", tmp_path)
    assert r2.status == "none" and "stop_rule" in r2.summary
    r3 = cc.evaluate_case_dir("1M_pre_ms_to_wd", tmp_path)
    assert r3.status == "none" and r3.summary == "—"


def test_stale_profile_and_unfinished_run_return_na(
    tmp_path: pathlib.Path,
) -> None:
    # Unfinished run returns n/a (not finished) even when history would FAIL.
    unfin_dir = tmp_path / "unfin"
    unfin_hist = unfin_dir / "LOGS" / "history.data"
    unfin_hist.parent.mkdir(parents=True)
    unfin_hist.write_text(
        "1\nh\nv\n\n1\nmodel_number fe_core_mass fe_core_infall\n"
        "500 0.2 1.0e3\n",
        encoding="utf-8",
    )
    res_unfin = cc.evaluate_case_dir(
        "12M_pre_ms_to_core_collapse", unfin_dir, finished=False
    )
    assert res_unfin.status == "n/a"
    assert res_unfin.summary == "n/a (not finished)"

    # Profile at model 10 vs end model 12 (|10 - 12| = 2 > 1) -> stale n/a.
    stale_dir = tmp_path / "stale"
    _write_profile_tsv(
        stale_dir / "profiles" / "profile_10.tsv",
        [(0, 0.16, 1.0, 7.2, 1.78, [0.7, 0.28], cc.NO_MIXING)],
    )
    stale_hist = stale_dir / "LOGS" / "history.data"
    stale_hist.parent.mkdir(parents=True)
    stale_hist.write_text(
        "1\nh\nv\n\n1\nmodel_number star_age\n12 1.0e6\n",
        encoding="utf-8",
    )
    res_stale = cc.evaluate_case_dir("semiconvection", stale_dir)
    assert res_stale.status == "n/a"
    assert res_stale.summary == "n/a (profile at model 10, end 12)"

    # Profile at model 11 vs end model 12 (|11 - 12| = 1 <= 1) -> accepted.
    fresh_dir = tmp_path / "fresh"
    rows: list[tuple[int, float, float, float, float, list[float], float]] = [
        (0, 0.160, 1.0, 7.00, 1.50, [0.7, 0.28], cc.NO_MIXING),
        (1, 0.146, 1.0, 7.20, 1.76, [0.7, 0.28], cc.NO_MIXING),
        (2, 0.140, 2.0, 7.25, 1.78, [0.7, 0.28], cc.SEMICONVECTIVE_MIXING),
        (3, 0.136, 1.0, 7.30, 1.80, [0.7, 0.28], cc.SEMICONVECTIVE_MIXING),
        (4, 0.126, 1.0, 7.40, 1.90, [0.7, 0.28], cc.CONVECTIVE_MIXING),
        (5, 0.100, 1.0, 7.50, 2.00, [0.7, 0.28], cc.CONVECTIVE_MIXING),
    ]
    _write_profile_tsv(fresh_dir / "profiles" / "profile_11.tsv", rows)
    fresh_hist = fresh_dir / "LOGS" / "history.data"
    fresh_hist.parent.mkdir(parents=True)
    fresh_hist.write_text(
        "1\nh\nv\n\n1\nmodel_number star_age\n12 1.0e6\n",
        encoding="utf-8",
    )
    res_fresh = cc.evaluate_case_dir("semiconvection", fresh_dir)
    assert res_fresh.status == "PASS"

    # MESA profile header model_number takes precedence over filename index.
    mesa_dir = tmp_path / "mesa_stale"
    mesa_prof = mesa_dir / "LOGS" / "profile5.data"
    mesa_prof.parent.mkdir(parents=True)
    mesa_prof.write_text(
        "1 2\nmodel_number num_zones\n42 1\n\n1\n"
        "mass logT logRho dq mixing_type\n"
        "0.16 7.2 1.78 1.0 0\n",
        encoding="utf-8",
    )
    (mesa_dir / "LOGS" / "history.data").write_text(
        "1\nh\nv\n\n1\nmodel_number star_age\n100 1.0e6\n",
        encoding="utf-8",
    )
    res_mesa = cc.evaluate_case_dir("semiconvection", mesa_dir)
    assert res_mesa.status == "n/a"
    assert res_mesa.summary == "n/a (profile at model 42, end 100)"


def test_profile_tsv_with_x_block_and_brunt_n2_parses_both_layouts(
    tmp_path: pathlib.Path,
) -> None:
    def _write_n2_tsv(
        path: pathlib.Path,
        rows: Sequence[
            tuple[int, float, float, float, float, list[float], float, float]
        ],
        *,
        with_face: bool,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "k\tm_face_g\tdm_g\tln_r\tlum\tln_t\tln_rho\th1\the4\t"
            "x[0..n]\tbrunt_N2_composition_term"
        )
        if with_face:
            header += (
                "\tface: grad_rad grad_t d_mix a mixing_type D_mix "
                "grada_face gradL"
            )
        lines = [header]
        for k, m_msun, dm_g, log_t, log_rho, xs, n2_val, mix in rows:
            m_g = m_msun * cc.MSUN_G
            ln_t = log_t * cc.LN10
            ln_rho = log_rho * cc.LN10
            x_str = "\t".join(f"{x:.6e}" for x in xs)
            row = (
                f"{k}\t{m_g:.17e}\t{dm_g:.17e}\t0.0\t0.0\t"
                f"{ln_t:.17e}\t{ln_rho:.17e}\t0.7\t0.28\t{x_str}\t"
                f"{n2_val:.17e}"
            )
            if with_face:
                row += f"\t0.0\t0.0\t0.0\t0.0\t{mix:.6e}\t0.0\t0.0\t0.0"
            lines.append(row)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Layout 1: x[0..n] + brunt_N2_composition_term + 8 trailing face columns.
    nz = 200
    n2 = [100.0 + float(k) for k in range(nz)]
    face_rows = [
        (
            k,
            0.160 - 0.0004 * k,
            1.0,
            7.25,
            1.78,
            [0.7, 0.28, 0.02],
            n2[k],
            cc.NO_MIXING,
        )
        for k in range(nz)
    ]
    with_face_dir = tmp_path / "with_face"
    _write_n2_tsv(
        with_face_dir / "profiles" / "profile_50.tsv",
        face_rows,
        with_face=True,
    )
    res_ds_face = cc.evaluate_case_dir("diffusion_smoothness", with_face_dir)
    assert res_ds_face.status == "PASS"
    assert res_ds_face.details["proper_d2"] == pytest.approx(0.0, abs=1e-14)

    # Semiconvection reads mixing_type at index -4 alongside brunt_N2 at -9.
    sc_rows = [
        (0, 0.160, 1.0, 7.00, 1.50, [0.7, 0.28, 0.02], 1.0e-9, cc.NO_MIXING),
        (1, 0.146, 1.0, 7.20, 1.76, [0.7, 0.28, 0.02], 2.0e-9, cc.NO_MIXING),
        (
            2,
            0.140,
            2.0,
            7.25,
            1.78,
            [0.7, 0.28, 0.02],
            3.0e-9,
            cc.SEMICONVECTIVE_MIXING,
        ),
        (
            3,
            0.136,
            1.0,
            7.30,
            1.80,
            [0.7, 0.28, 0.02],
            4.0e-9,
            cc.SEMICONVECTIVE_MIXING,
        ),
        (
            4,
            0.126,
            1.0,
            7.40,
            1.90,
            [0.7, 0.28, 0.02],
            5.0e-9,
            cc.CONVECTIVE_MIXING,
        ),
        (
            5,
            0.100,
            1.0,
            7.50,
            2.00,
            [0.7, 0.28, 0.02],
            6.0e-9,
            cc.CONVECTIVE_MIXING,
        ),
    ]
    sc_dir = tmp_path / "sc_with_n2"
    _write_n2_tsv(
        sc_dir / "profiles" / "profile_20.tsv", sc_rows, with_face=True
    )
    prof_sc = cc.read_profile_tsv(sc_dir / "profiles" / "profile_20.tsv")
    assert prof_sc.brunt_n2_comp == pytest.approx(
        [1e-9, 2e-9, 3e-9, 4e-9, 5e-9, 6e-9]
    )
    res_sc = cc.evaluate_case_dir("semiconvection", sc_dir)
    assert res_sc.status == "PASS"
    assert res_sc.details["avg_log_t"] == pytest.approx(7.25)
    assert res_sc.details["avg_log_rho"] == pytest.approx(1.78)

    # Layout 2: x[0..n] + brunt_N2_composition_term without face columns (-1).
    no_face_dir = tmp_path / "no_face"
    _write_n2_tsv(
        no_face_dir / "profiles" / "profile_50.tsv",
        face_rows,
        with_face=False,
    )
    res_ds_no_face = cc.evaluate_case_dir("diffusion_smoothness", no_face_dir)
    assert res_ds_no_face.status == "PASS"
    assert res_ds_no_face.details["proper_d2"] == pytest.approx(0.0, abs=1e-14)
    prof_nf = cc.read_profile_tsv(no_face_dir / "profiles" / "profile_50.tsv")
    assert prof_nf.mixing_type is None
    assert prof_nf.brunt_n2_comp == pytest.approx(n2)


def test_resolve_history_from_case_result_multifile_rules(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exact component match and ambiguity refusal on `history_files`."""
    import json

    case_dir = tmp_path / "ccsn_IIp"
    p1 = case_dir / "LOGS_part1" / "history.data"
    p10 = case_dir / "LOGS_part10" / "history.data"
    p1.parent.mkdir(parents=True)
    p10.parent.mkdir(parents=True)
    p1.write_text("1\n", encoding="utf-8")
    p10.write_text("10\n", encoding="utf-8")
    listed = ["LOGS_part1/history.data", "LOGS_part10/history.data"]
    (case_dir / "case_result.json").write_text(
        json.dumps({"history_files": listed}),
        encoding="utf-8",
    )

    # Ambiguous with no log_directory -> None + ambiguous + lists all files.
    res_none = cc.resolve_history_from_case_result(case_dir, case="ccsn_IIp")
    assert res_none.path is None and res_none.ambiguous
    err = capsys.readouterr().err
    assert "LOGS_part1/history.data" in err
    assert "LOGS_part10/history.data" in err

    # Exact component match avoids LOGS_part1 vs LOGS_part10 prefix collision.
    res_p1 = cc.resolve_history_from_case_result(
        case_dir, case="ccsn_IIp", log_directory="LOGS_part1"
    )
    assert res_p1.path == p1 and not res_p1.ambiguous
    assert capsys.readouterr().err == ""

    # Duplicate directory component across two entries -> ambiguous.
    dup_dir = tmp_path / "dup_case"
    d1 = dup_dir / "a" / "LOGS_part1" / "history.data"
    d2 = dup_dir / "b" / "LOGS_part1" / "history.data"
    d1.parent.mkdir(parents=True)
    d2.parent.mkdir(parents=True)
    d1.write_text("1\n", encoding="utf-8")
    d2.write_text("2\n", encoding="utf-8")
    (dup_dir / "case_result.json").write_text(
        json.dumps(
            {
                "history_files": [
                    "a/LOGS_part1/history.data",
                    "b/LOGS_part1/history.data",
                ]
            }
        ),
        encoding="utf-8",
    )
    res_dup = cc.resolve_history_from_case_result(
        dup_dir, case="dup_case", log_directory="LOGS_part1"
    )
    assert res_dup.path is None and res_dup.ambiguous
    err = capsys.readouterr().err
    assert "a/LOGS_part1/history.data" in err
    assert "b/LOGS_part1/history.data" in err

    # Matched single entry missing on disk -> not ambiguous, warns + missing.
    miss_dir = tmp_path / "miss_part"
    miss_dir.mkdir()
    (miss_dir / "case_result.json").write_text(
        json.dumps({"history_files": listed}),
        encoding="utf-8",
    )
    res_miss = cc.resolve_history_from_case_result(
        miss_dir, case="ccsn_IIp", log_directory="LOGS_part1"
    )
    assert res_miss.path is None and not res_miss.ambiguous
    assert res_miss.missing == ("LOGS_part1/history.data",)
    assert "LOGS_part1/history.data" in capsys.readouterr().err
