# SPDX-License-Identifier: GPL-3.0-or-later
"""Drift scorer v1: extraction, band scoring, scorecards and CLI (#2216).

Inputs are small synthetic notes and run directories with ``#``-commented
history tables; no engine or MESA run is involved. The statistical tests
draw synthetic ensembles with ``numpy.random.default_rng`` and compare
empirical rates with the scorer's own exceedance model, using Monte Carlo
standard-error bounds.
"""

from __future__ import annotations

import json
import math
import pathlib
from collections.abc import Mapping, Sequence

import numpy as np
import pytest

from spyres.lab.drift import cli, extract, score, spec

NOTE = """
schema = "spyres-drift-target/1"
canary = "toy"
spec_sha256 = ""

[purpose]
summary = "Synthetic note for the drift scorer tests."
sources = ["synthetic"]

[[windows]]
id = "main"
suite = "star"
case = "toy"
reference_part = 2
stage_inlist = "inlist_two"
histories = { star = "LOGS/history.data" }

[windows.termination]
class = "physical_threshold"
code = "xa_central_lower_limit"
pinned = ["center_h1"]
description = "toy"

[[clocks]]
name = "start"
window = "main"
at = "start"
description = "first row"

[[clocks]]
name = "half"
window = "main"
quantity = "center_h1"
value = 0.5
direction = "falling"
interp = "linear"
description = "X_c = 0.5"

[[clocks]]
name = "tams"
window = "main"
quantity = "center_h1"
value = 1e-4
direction = "falling"
interp = "log10"
after = "half"
description = "X_c = 1e-4"

[[clocks]]
name = "flash"
window = "main"
quantity = "log_LHe"
value = 4.0
direction = "rising"
interp = "linear"
after = "tams"
description = "log L_He rises through 4"

[[clocks]]
name = "end"
window = "main"
at = "end"
description = "last row"

[[observables]]
name = "age_half"
tier = 1
kind = "event"
window = "main"
quantity = "star_age"
clock = "half"
units = "yr"
floor = 1e-9
floor_reason = "toy"
description = "age at X_c = 0.5"

[[observables]]
name = "age_tams"
tier = 1
kind = "event"
window = "main"
quantity = "star_age"
clock = "tams"
units = "yr"
floor = 1e-9
floor_reason = "toy"
description = "age at X_c = 1e-4"

[[observables]]
name = "mcore_max"
tier = 1
kind = "extremum"
window = "main"
quantity = "mass_conv_core"
op = "max"
segment = ["half", "tams"]
units = "Msun"
floor = 1e-9
floor_reason = "toy"
description = "max core between the clocks"

[[observables]]
name = "age_flash"
tier = 2
kind = "event"
window = "main"
quantity = "star_age"
clock = "flash"
units = "yr"
description = "age at the flash"

[[observables]]
name = "ms_time"
tier = 1
kind = "derived"
window = "main"
expression = "age_tams - age_start"
units = "yr"
floor = 1e-9
floor_reason = "toy"
description = "derived duration"

[[observables]]
name = "age_start"
tier = 2
kind = "event"
window = "main"
quantity = "star_age"
clock = "start"
units = "yr"
description = "first age"

[[observables]]
name = "pocket"
tier = 1
kind = "testhub"
window = "main"
extra = "pocket_mass"
units = "Msun"
floor = 1e-9
floor_reason = "toy"
description = "testhub extra"

[[observables]]
name = "log_l_end"
tier = 1
kind = "event"
window = "main"
quantity = "log10(pow10(log_L))"
clock = "end"
units = "dex"
floor = 1e-9
floor_reason = "toy"
description = "luminosity at the end"

[[observables]]
name = "e_err"
tier = 2
kind = "event"
window = "main"
quantity = "log_rel_run_E_err"
clock = "end"
units = "dex"
floor = 1e-4
floor_reason = "toy"
description = "energy error"
better = "lower"

[gates]
conservation = ["e_err"]
"""

COLS = (
    "model_number",
    "star_age",
    "center_h1",
    "mass_conv_core",
    "log_LHe",
    "log_L",
    "log_rel_run_E_err",
)
ROWS = (
    (1, 0.0, 0.70, 0.10, -5.0, 0.0, -10.0),
    (2, 10.0, 0.60, 0.20, -5.0, 0.1, -10.0),
    (3, 20.0, 0.40, 0.30, -5.0, 0.2, -10.0),
    (4, 30.0, 1e-3, 0.25, -5.0, 0.3, -10.0),
    (5, 40.0, 1e-5, 0.05, 2.0, 0.4, -10.0),
    (6, 50.0, 0.0, 0.00, 6.0, 0.5, -9.5),
)


def _note(tmp: pathlib.Path, text: str = NOTE) -> spec.Note:
    path = tmp / "toy.toml"
    path.write_text(text, encoding="utf-8")
    return spec.load_note(path)


def _history(path: pathlib.Path, rows: Sequence[Sequence[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# synthetic history", "\t".join(COLS)]
    lines += ["\t".join(repr(float(v)) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_dir(
    root: pathlib.Path,
    name: str,
    rows: Sequence[Sequence[float]] = ROWS,
    *,
    meta: Mapping[str, object] | None = None,
    pocket: float | None = 4.5e-5,
) -> pathlib.Path:
    rdir = root / name
    _history(rdir / "LOGS" / "history.data", rows)
    run_meta = {"termination_code": "xa_central_lower_limit", **(meta or {})}
    (rdir / "run.json").write_text(json.dumps(run_meta), encoding="utf-8")
    if pocket is not None:
        (rdir / "testhub.yml").write_text(
            "    - inlist: inlist_one\n"
            "      extra_testhub_names:\n"
            "            - 'pocket_mass'\n"
            "      extra_testhub_vals:\n"
            "            -     1.0E+00\n"
            "    - inlist: inlist_two\n"
            "      steps:   10\n"
            "      extra_testhub_names:\n"
            "            - 'pocket_mass'\n"
            "      extra_testhub_vals:\n"
            f"            -     {pocket:.16E}\n",
            encoding="utf-8",
        )
    return rdir


# ------------------------------------------------------------- extraction


def test_extraction_interpolates_each_clock_kind(
    tmp_path: pathlib.Path,
) -> None:
    note = _note(tmp_path)
    ext = extract.extract_window(note, "main", _run_dir(tmp_path, "run"))
    vals = ext.value_map()
    # X_c = 0.5 lies halfway between 0.6 and 0.4 (rows 2 and 3).
    assert vals["age_half"] == pytest.approx(15.0, abs=1e-12)
    # log10 interpolation: log X goes -3 -> -5, so -4 is halfway.
    assert vals["age_tams"] == pytest.approx(35.0, abs=1e-12)
    assert ext.values["age_tams"].rows == (4.0, 5.0)
    # Segment rows from the half clock (row 3) to the TAMS clock (row 4).
    assert vals["mcore_max"] == 0.30
    # Rising crossing of log L_He = 4 between 2 and 6: t = 0.5.
    assert vals["age_flash"] == pytest.approx(45.0, abs=1e-12)
    assert vals["ms_time"] == pytest.approx(35.0, abs=1e-12)
    assert vals["pocket"] == pytest.approx(4.5e-5, rel=1e-15)
    assert vals["log_l_end"] == pytest.approx(0.5, abs=1e-15)
    assert ext.termination_code == "xa_central_lower_limit"
    assert ext.termination_source == "run.json"
    assert ext.histories == {"star": "LOGS/history.data"}


def test_log10_clock_falls_back_to_linear_at_zero(
    tmp_path: pathlib.Path,
) -> None:
    rows = [list(r) for r in ROWS]
    rows[4][2] = 0.0  # X_c: 1e-3 -> 0 between rows 4 and 5
    note = _note(tmp_path)
    ext = extract.extract_window(note, "main", _run_dir(tmp_path, "r", rows))
    frac = (1e-4 - 1e-3) / (0.0 - 1e-3)
    assert ext.value_map()["age_tams"] == pytest.approx(30.0 + 10.0 * frac)


def test_missing_inputs_give_reasons_not_errors(
    tmp_path: pathlib.Path,
) -> None:
    note = _note(tmp_path)
    rows: list[list[float]] = [list(r) for r in ROWS]
    for r in rows:
        r[4] = -5.0  # no flash
    rdir = _run_dir(tmp_path, "r", rows, pocket=None)
    ext = extract.extract_window(note, "main", rdir)
    assert ext.values["age_flash"].value is None
    assert "does not cross" in ext.values["age_flash"].reason
    assert ext.values["pocket"].reason == "testhub.yml missing"
    empty = tmp_path / "empty"
    empty.mkdir()
    ext2 = extract.extract_window(note, "main", empty)
    assert ext2.values["age_half"].reason.startswith("history")
    assert ext2.values["ms_time"].reason.startswith("depends on missing")
    assert ext2.termination_code is None


def test_stage_logs_part_is_preferred(tmp_path: pathlib.Path) -> None:
    note = _note(tmp_path)
    rdir = _run_dir(tmp_path, "r")
    shifted = [(r[0], r[1] + 1000.0, *r[2:]) for r in ROWS]
    _history(
        rdir / "stage_logs" / "part_02_inlist_two" / "history.data", shifted
    )
    ext = extract.extract_window(note, "main", rdir)
    assert ext.histories["star"] == "stage_logs/part_02_inlist_two/history.data"
    assert ext.value_map()["age_half"] == pytest.approx(1015.0)


def test_mesa_format_history_parses_without_the_extension(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "history.data"
    path.write_text(
        "  1  2\n  version_number  x\n  'r26.4.1'  1\n\n  1  2\n"
        "  star_age  center_h1\n"
        "  1.0D+00  7.0D-01\n  2.5E+00  6.0E-01\n",
        encoding="utf-8",
    )
    cols = extract._parse_mesa_history(path)
    np.testing.assert_array_equal(cols["star_age"], [1.0, 2.5])
    np.testing.assert_array_equal(cols["center_h1"], [0.7, 0.6])


# ---------------------------------------------------------------- scoring


def test_exchangeable_rate_at_k_equal_one_is_one_over_m_plus_one() -> None:
    for m in (1, 3, 4, 6):
        got = score.gaussian_exceedance_probability(1.0, m)
        assert abs(got - 1.0 / (m + 1)) < 1e-9


def test_allowance_matches_the_binomial_tail() -> None:
    p = score.gaussian_exceedance_probability(2.0, 4)
    for n in range(1, 13):
        a, fa = score.allowance_for(n, p, 0.0, 0.05)
        tail = [
            1.0
            - sum(
                math.comb(n, m) * p**m * (1 - p) ** (n - m)
                for m in range(j + 1)
            )
            for j in range(n + 1)
        ]
        assert a == next(j for j, t in enumerate(tail) if t <= 0.05)
        assert fa == pytest.approx(tail[a], abs=1e-12)


def _gauss_note(tmp: pathlib.Path, n_obs: int) -> spec.Note:
    head = NOTE.split("[[observables]]", 1)[0]
    body = "".join(
        f"""
[[observables]]
name = "q{j}"
tier = 1
kind = "event"
window = "main"
quantity = "star_age"
clock = "end"
units = "u"
floor = 1e-12
floor_reason = "synthetic"
description = "synthetic observable {j}"
"""
        for j in range(n_obs)
    )
    return _note(tmp, head + body)


def _members(
    rng: np.random.Generator,
    sigma: np.ndarray,
    names: Sequence[str],
    roles: Sequence[str] = score.AXIS_POINTS,
) -> list[score.Member]:
    out = []
    for role in roles:
        dev = sigma * rng.standard_normal(sigma.shape)
        out.append(
            score.Member(
                role,
                role,
                {n: float(d) for n, d in zip(names, dev, strict=True)},
            )
        )
    return out


def test_equivalent_runs_score_inside_band_at_the_stated_rate(
    tmp_path: pathlib.Path,
) -> None:
    n_obs, trials = 6, 4000
    note = _gauss_note(tmp_path, n_obs)
    names = [f"q{j}" for j in range(n_obs)]
    sigma = np.array([1e-3, 0.5, 2.0, 30.0, 7.0, 1e5])
    base = {n: 0.0 for n in names}
    cal = score.default_calibration()
    rng = np.random.default_rng(20261224)
    fails = exceed = 0
    for _ in range(trials):
        members = _members(rng, sigma, names)
        run = sigma * rng.standard_normal(n_obs)
        res = score.score_window(
            note,
            "main",
            {n: float(v) for n, v in zip(names, run, strict=True)},
            {},
            "xa_central_lower_limit",
            base,
            members,
            cal,
        )
        fails += res.verdict != "within band"
        exceed += res.n_exceed
    p = score.gaussian_exceedance_probability(2.0, 4)
    a, fa = score.allowance_for(n_obs, p, 0.0, 0.05)
    assert a == 1
    rate = fails / trials
    se = math.sqrt(fa * (1.0 - fa) / trials)
    assert abs(rate - fa) <= 4.0 * se
    assert rate <= cal.target_false_alarm_rate + 3.0 * se
    per_obs = exceed / (trials * n_obs)
    se_obs = math.sqrt(p * (1.0 - p) / (trials * n_obs))
    assert abs(per_obs - p) <= 4.0 * se_obs


def test_shifted_runs_fail(tmp_path: pathlib.Path) -> None:
    n_obs, trials = 6, 500
    note = _gauss_note(tmp_path, n_obs)
    names = [f"q{j}" for j in range(n_obs)]
    sigma = np.linspace(1.0, 6.0, n_obs)
    base = {n: 0.0 for n in names}
    cal = score.default_calibration()
    rng = np.random.default_rng(7)
    fails = 0
    for _ in range(trials):
        members = _members(rng, sigma, names)
        run = sigma * (6.0 + rng.standard_normal(n_obs))
        res = score.score_window(
            note,
            "main",
            {n: float(v) for n, v in zip(names, run, strict=True)},
            {},
            "xa_central_lower_limit",
            base,
            members,
            cal,
        )
        fails += res.verdict.startswith("outside band (z = ")
    assert fails / trials >= 0.99


def _fixed_members(names: Sequence[str]) -> list[score.Member]:
    signs = (1.0, -1.0, 0.5, -0.5)
    return [
        score.Member(role, role, {n: s for n in names})
        for role, s in zip(score.AXIS_POINTS, signs, strict=True)
    ]


def test_single_far_observable_needs_the_ceiling_to_fail(
    tmp_path: pathlib.Path,
) -> None:
    note = _gauss_note(tmp_path, 6)
    names = [f"q{j}" for j in range(6)]
    base = {n: 0.0 for n in names}
    run = {n: 0.1 for n in names} | {"q0": 50.0}

    def _score(cal: score.Calibration) -> score.WindowScore:
        return score.score_window(
            note,
            "main",
            run,
            {},
            "xa_central_lower_limit",
            base,
            _fixed_members(names),
            cal,
        )

    no_ceiling = _score(score.default_calibration())
    assert no_ceiling.verdict == "within band"
    assert no_ceiling.limiting == "q0" and no_ceiling.max_z == 50.0
    with_ceiling = _score(score.Calibration("provisional", 2.0, 3.0, 0.05))
    assert with_ceiling.verdict == "outside band (z = 50.00)"


def test_gates_missing_values_and_labels(tmp_path: pathlib.Path) -> None:
    note = _note(tmp_path)
    run = extract.extract_window(note, "main", _run_dir(tmp_path, "r"))
    base = run.value_map()
    names = [o.name for o in note.observables]
    members = [
        score.Member(
            role,
            role,
            {n: (v + 1.0 if v is not None else None) for n, v in base.items()},
        )
        for role in score.AXIS_POINTS
    ]
    cal = score.default_calibration()
    ok = score.score_window(
        note, "main", base, {}, "xa_central_lower_limit", base, members, cal
    )
    assert ok.verdict == "within band" and ok.max_z == 0.0
    assert [g.status for g in ok.gates] == ["holds", "holds"]
    worse = dict(base) | {"e_err": -9.0}
    res = score.score_window(
        note, "main", worse, {}, "xa_central_lower_limit", base, members, cal
    )
    assert res.verdict == "outside band (hard gate: conservation:e_err)"
    res = score.score_window(
        note, "main", base, {}, "max_model_number", base, members, cal
    )
    assert res.verdict == "did not terminate (max_model_number)"
    res = score.score_window(note, "main", base, {}, None, base, members, cal)
    assert res.verdict == "did not terminate (termination not recorded)"
    gone = dict(base) | {"age_tams": None}
    res = score.score_window(
        note,
        "main",
        gone,
        {"age_tams": "clock not reached"},
        "xa_central_lower_limit",
        base,
        members,
        cal,
    )
    assert res.verdict == "outside band (missing: age_tams)"
    res = score.score_window(
        note,
        "main",
        base,
        {},
        "xa_central_lower_limit",
        base,
        members,
        cal,
        experimental=True,
    )
    assert res.verdict == "experimental" and res.band_verdict == "within band"
    no_e = dict(base) | {"e_err": None}
    res = score.score_window(
        note, "main", no_e, {}, "xa_central_lower_limit", no_e, members, cal
    )
    assert res.gates[1].status == "not measured"
    with pytest.raises(spec.SpecError, match="base value"):
        score.score_window(
            note, "main", base, {}, "xa_central_lower_limit", gone, members, cal
        )
    assert set(names) == {s.name for s in ok.observables}


def test_incomplete_ladder_uses_remaining_points_then_the_floor(
    tmp_path: pathlib.Path,
) -> None:
    note = _gauss_note(tmp_path, 1)
    base = {"q0": 0.0}
    cal = score.default_calibration()
    three = [
        score.Member("M-", "M-", {"q0": 1.0}),
        score.Member("M+", "M+", {"q0": -3.0}),
        score.Member("T-", "T-", {"q0": None}),
        score.Member("chaos", "chaos:a", {"q0": 0.5}),
    ]
    res = score.score_window(
        note,
        "main",
        {"q0": 3.0},
        {},
        "xa_central_lower_limit",
        base,
        three,
        cal,
    )
    sc = res.observables[0]
    assert sc.sigma_res == 3.0 and sc.sigma_chaos == 0.5 and sc.z == 1.0
    assert "incomplete ladder (2/4)" in sc.flags
    one = [score.Member("M-", "M-", {"q0": 1.0})]
    res = score.score_window(
        note, "main", {"q0": 3.0}, {}, "xa_central_lower_limit", base, one, cal
    )
    sc = res.observables[0]
    assert sc.sigma_res is None and sc.scale == 1e-12
    assert "floor-limited" in sc.flags


def test_leave_one_out_rate_matches_the_three_point_model(
    tmp_path: pathlib.Path,
) -> None:
    n_obs, trials = 6, 1500
    note = _gauss_note(tmp_path, n_obs)
    names = [f"q{j}" for j in range(n_obs)]
    sigma = np.geomspace(1e-2, 1e2, n_obs)
    base = {n: 0.0 for n in names}
    cal = score.default_calibration()
    rng = np.random.default_rng(11)
    n_val = n_exc = n_points = n_within = 0
    for _ in range(trials):
        res = score.leave_one_out(
            note,
            "main",
            base,
            _members(rng, sigma, names),
            cal,
            "xa_central_lower_limit",
        )
        n_val += res.n_values
        n_exc += res.n_exceed_band
        n_points += len(res.points)
        n_within += res.n_within
    p3 = score.gaussian_exceedance_probability(2.0, 3)
    rate = n_exc / n_val
    se = math.sqrt(p3 * (1.0 - p3) / (trials * n_obs))
    assert abs(rate - p3) <= 4.0 * se
    _, fa = score.allowance_for(n_obs, p3, 0.0, 0.05)
    se_fa = math.sqrt(fa * (1.0 - fa) / trials)
    assert 1.0 - n_within / n_points <= fa + 4.0 * se_fa


# -------------------------------------------------------- scorecard and CLI


def test_cli_scores_a_run_and_writes_both_scorecards(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    note_path = tmp_path / "toy.toml"
    note_path.write_text(NOTE, encoding="utf-8")
    runs = tmp_path / "runs"
    ref = _run_dir(runs, "reference")
    ens = []
    for idx, role in enumerate(score.AXIS_POINTS):
        shift = 0.5 * (idx + 1)
        rows = [(r[0], r[1] + shift, *r[2:]) for r in ROWS]
        ens.append(f"{role}={_run_dir(runs, f'ladder{idx}', rows)}")
    chaos = _run_dir(runs, "pert", meta={"perturbation_seed": 3}, pocket=4.6e-5)
    run = _run_dir(runs, "new", meta={"engine": "toy"})
    out = tmp_path / "card" / "toy"
    code = cli.main(
        [
            "score",
            "--spec",
            str(note_path),
            "--run",
            str(run),
            "--reference",
            str(ref),
            "--ensemble",
            *ens,
            str(chaos),
            "--out",
            str(out),
            "--gate",
        ]
    )
    assert code == 0
    card = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert card["schema"] == "spyres-drift-score/1"
    assert card["verdict"] == "within band"
    assert card["n_axis_members"] == 4 and card["n_chaos_members"] == 1
    assert card["calibration"]["status"] == "provisional"
    md = (tmp_path / "card" / "toy.md").read_text(encoding="utf-8")
    assert "**Verdict: within band**" in md and "## Tier-1 observables" in md
    assert "toy/main: within band" in capsys.readouterr().out

    code = cli.main(
        [
            "loo",
            "--spec",
            str(note_path),
            "--reference",
            str(ref),
            "--ensemble",
            *ens,
            "--out",
            str(tmp_path / "loo"),
        ]
    )
    assert code == 0
    loo = json.loads((tmp_path / "loo.json").read_text(encoding="utf-8"))
    assert loo["n_points"] == 4

    code = cli.main(
        [
            "extract",
            "--spec",
            str(note_path),
            "--run",
            str(ref),
            "--out",
            str(tmp_path / "ext.json"),
        ]
    )
    assert code == 0
    ext = json.loads((tmp_path / "ext.json").read_text(encoding="utf-8"))
    assert ext["main"]["values"]["age_half"]["value"] == pytest.approx(15.0)

    assert cli.main(["check-pins", "--dir", str(tmp_path)]) == 1
    assert cli.main(["pin", "--dir", str(tmp_path), "toy.toml"]) == 0
    assert cli.main(["check-pins", "--dir", str(tmp_path)]) == 0
    assert (
        cli.main(
            [
                "score",
                "--spec",
                str(note_path),
                "--run",
                str(run),
                "--out",
                str(out),
            ]
        )
        == 2
    )
