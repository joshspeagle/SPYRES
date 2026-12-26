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


def test_hb_2m_interpolates_after_h_exhaustion() -> None:
    # Pre-exhaustion row crosses Yc=0.50 with out-of-range core mass (0.01);
    # must be ignored in favor of post-exhaustion crossing at 0.190.
    hist = {
        "center_h1": [0.20, 0.0, 0.0, 0.0],
        "center_he4": [0.50, 0.80, 0.60, 0.40],
        "mass_conv_core": [0.01, 0.15, 0.18, 0.20],
    }
    res = cc.check_hb_2M(hist)
    assert res.status == "PASS"
    assert res.details["mass_conv_core_y050"] == pytest.approx(0.19)

    hist_fail = {
        "center_h1": [0.0, 0.0],
        "center_he4": [0.60, 0.40],
        "mass_conv_core": [0.26, 0.28],
    }
    assert cc.check_hb_2M(hist_fail).status == "FAIL"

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

    assert (
        cc.check_core_collapse(
            "12M_pre_ms_to_core_collapse",
            {"fe_core_mass": [0.5, 1.3], "fe_core_infall": [1e5, 2e7]},
        ).status
        == "PASS"
    )
    assert (
        cc.check_core_collapse(
            "20M_pre_ms_to_core_collapse",
            {"fe_core_mass": [0.9], "fe_core_infall": [2e7]},
        ).status
        == "FAIL"
    )
    assert (
        cc.check_core_collapse(
            "12M_pre_ms_to_core_collapse",
            {"fe_core_mass": [1.3], "fe_core_infall": [1e7]},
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
    assert "mesa_buggy=" in res.summary

    # Inject a huge spike at k = 100 -> mean |d2/N2| = 0.066 >= 0.05 -> FAIL.
    n2_bad = list(n2)
    n2_bad[100] = 2000.0
    rows_bad = [
        [f"{(nz - k) / nz:.6f}", "7.0", "1.0", f"{1.0 / nz:.6f}", f"{v:.12e}"]
        for k, v in enumerate(n2_bad)
    ]
    bad_dir = tmp_path / "bad"
    _write_mesa_profile(bad_dir / "LOGS" / "profile2.data", cols, rows_bad)
    res_bad = cc.evaluate_case_dir("diffusion_smoothness", bad_dir)
    assert res_bad.status == "FAIL"
    assert res_bad.details["proper_d2"] > 0.05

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
