"""Unit tests for scripts/lab/departure_scorecard.py."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "lab"))

import departure_scorecard as ds  # noqa: E402


def _write_history(
    run_dir: pathlib.Path,
    rows: list[tuple[int, float, float, float, float, float, float, float]],
) -> None:
    logs = run_dir / "LOGS"
    logs.mkdir(parents=True, exist_ok=True)
    header = [
        "1 2 3",
        "recipe mode capture",
        '"r" "m" "-"',
        "",
        "1 2 3 4 5 6 7 8",
        "model_number star_age num_zones center_h1 center_he4 "
        "log_L log_Teff log_center_T",
    ]
    body = [
        f"{m} {a:.12E} {nz:.0f} {xc:.10f} {yc:.10f} {ll:.8f} {lt:.8f} {tc:.8f}"
        for m, a, nz, xc, yc, ll, lt, tc in rows
    ]
    (logs / "history.data").write_text(
        "\n".join(header + body) + "\n", encoding="utf-8"
    )


def _write_steps(
    run_dir: pathlib.Path,
    rows: list[tuple[int, float, int, int, float, float, float]],
) -> None:
    header = (
        "model\twall_s\ttries\titerations\tstep_energy_err\t"
        "remap_dm\tremap_dX\n"
    )
    body = "".join(
        f"{m}\t{w}\t{t}\t{it}\t{ee:.3e}\t{dm:.3e}\t{dx:.3e}\n"
        for m, w, t, it, ee, dm, dx in rows
    )
    (run_dir / "steps.tsv").write_text(header + body, encoding="utf-8")


def _write_energy(
    run_dir: pathlib.Path,
    rows: list[tuple[int, str, str, str, str, int, str, str]],
) -> None:
    lines = [
        "# comment line should be skipped",
        "model\tconservative_signed\tconservative_abs\terror_signed\t"
        "error_abs\tunmeasured\tremap_signed\tremap_abs",
    ]
    for r in rows:
        lines.append("\t".join(str(x) for x in r))
    (run_dir / "energy.tsv").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def test_equal_error_interpolation_and_excluded_failed_run(
    tmp_path: pathlib.Path,
) -> None:
    # off: base error = 1.0% vs off fine
    ob = tmp_path / "s.off.m1"
    of = tmp_path / "s.off.m0.5"
    _write_history(
        ob,
        [
            (0, 0.0, 100, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 101.0, 100, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    _write_history(
        of,
        [
            (0, 0.0, 200, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 100.0, 200, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    _write_steps(ob, [(1, 2.0, 1, 10, 1e33, 0.0, 1e-17)])
    _write_steps(of, [(1, 4.0, 1, 20, 1e32, 0.0, 1e-18)])

    # on: errors 2.0% (m1), 0.5% (m0.7), ref (m0.5); m0.25 fails in .log
    n1 = tmp_path / "s.on.m1"
    n2 = tmp_path / "s.on.m0.7"
    n3 = tmp_path / "s.on.m0.5"
    n_bad = tmp_path / "s.on.m0.25"
    _write_history(
        n1,
        [
            (0, 0.0, 100, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 102.0, 100, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    _write_history(
        n2,
        [
            (0, 0.0, 200, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 100.5, 200, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    _write_history(
        n3,
        [
            (0, 0.0, 400, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 100.0, 400, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    _write_history(n_bad, [(0, 0.0, 900, 0.7, 0.28, 1.0, 3.8, 7.0)])
    (tmp_path / "s.on.m0.25.log").write_text(
        'Error: "max_allowed_nz reached"\n', encoding="utf-8"
    )
    _write_steps(n1, [(1, 1.0, 1, 10, 1e33, 0.0, 2e-17)])
    _write_steps(n2, [(1, 4.0, 1, 40, 1e32, 0.0, 1e-17)])
    _write_steps(n3, [(1, 8.0, 1, 80, 1e31, 0.0, 1e-18)])
    _write_energy(
        n1, [(1, "1e-12", "1e-12", "NaN", "NaN", 0, "1e-17", "2e-17")]
    )

    card = ds.score_case_ladders(
        "s",
        [("m1", ob), ("m0.5", of)],
        [("m1", n1), ("m0.7", n2), ("m0.5", n3), ("m0.25", n_bad)],
        xc_targets=(0.5,),
    )
    assert [lbl for lbl, _ in card.on.excluded] == ["m0.25"]
    assert card.on.ref_label == "m0.5"
    assert card.equal_error_cost.status == "interpolated"
    # Halfway in log-error between 2.0 and 0.5 is 1.0 -> geom mean of costs.
    assert card.equal_error_cost.target_dage_pct == pytest.approx(1.0)
    assert card.equal_error_cost.wall_s == pytest.approx(2.0)
    assert card.equal_error_cost.iterations == pytest.approx(20.0)
    assert card.ranking_status == "off"
    md = ds.format_markdown([card])
    assert "m0.25" in md
    assert "1.0000" in md
    assert "wall=2.00s" in md
    assert "Case's own check" in md
    tsv = ds.format_tsv([card])
    assert tsv.splitlines()[0].endswith("\tcase_own_check")


def test_missing_and_unfinished_history_excluded_and_ranking_labels(
    tmp_path: pathlib.Path,
) -> None:
    # Unfinished run directory with no history.data and one with header only.
    ob = tmp_path / "r.off.m1"
    of = tmp_path / "r.off.m0.5"
    o_missing = tmp_path / "r.off.m0.25"
    o_missing.mkdir()
    o_empty = tmp_path / "r.off.m0.2"
    (o_empty / "LOGS").mkdir(parents=True)
    (o_empty / "LOGS" / "history.data").write_text(
        "1 2 3\nh\n\n", encoding="utf-8"
    )
    _write_history(
        ob,
        [
            (0, 0.0, 100, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 102.0, 100, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    _write_history(
        of,
        [
            (0, 0.0, 200, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 100.0, 200, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    # on has smaller error (1.0% vs 2.0%), shift_fine = 0.2% < 0.5 * 1.0%
    nb = tmp_path / "r.on.m1"
    nf = tmp_path / "r.on.m0.5"
    _write_history(
        nb,
        [
            (0, 0.0, 100, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 101.2, 100, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    _write_history(
        nf,
        [
            (0, 0.0, 200, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 100.2, 200, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    card = ds.score_case_ladders(
        "r",
        [("m1", ob), ("m0.5", of), ("m0.25", o_missing), ("m0.2", o_empty)],
        [("m1", nb), ("m0.5", nf)],
        off_label="floor",
        on_label="mesa",
        xc_targets=(0.5,),
    )
    assert [lbl for lbl, _ in card.off.excluded] == ["m0.25", "m0.2"]
    assert card.ranking_status == "mesa"

    # Tie case: |off_err - on_err| = 0.05 < shift_fine = 0.20 < 0.5 * 1.0
    _write_history(
        ob,
        [
            (0, 0.0, 100, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 101.05, 100, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    card_tie = ds.score_case_ladders(
        "r",
        [("m1", ob), ("m0.5", of)],
        [("m1", nb), ("m0.5", nf)],
        off_label="floor",
        on_label="mesa",
        xc_targets=(0.5,),
    )
    assert card_tie.ranking_status == "tie"

    # Cannot rank when shift_fine >= 0.5 * min(off_err, on_err)
    _write_history(
        nf,
        [
            (0, 0.0, 200, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 100.6, 200, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    _write_history(
        nb,
        [
            (0, 0.0, 100, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 101.6, 100, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    card_cr = ds.score_case_ladders(
        "r",
        [("m1", ob), ("m0.5", of)],
        [("m1", nb), ("m0.5", nf)],
        off_label="floor",
        on_label="mesa",
        xc_targets=(0.5,),
    )
    assert card_cr.ranking_status == "cannot rank"


def test_overlapping_equal_error_target_and_no_overlap(
    tmp_path: pathlib.Path,
) -> None:
    # off: errors 4.0% (w=1), 1.0% (w=4), ref
    # on:  errors 2.0% (w=2), 0.5% (w=8), ref
    # overlap is [1.0, 2.0] -> target = 2.0%, off_w = 2.0, on_w = 2.0 -> 1.00x
    paths = {}
    specs = {
        ("off", "m1"): (104.0, 1.0),
        ("off", "m0.7"): (101.0, 4.0),
        ("off", "m0.5"): (100.0, 8.0),
        ("on", "m1"): (102.0, 2.0),
        ("on", "m0.7"): (100.5, 8.0),
        ("on", "m0.5"): (100.0, 16.0),
    }
    for (v, m), (age, w) in specs.items():
        p = tmp_path / f"ov.{v}.{m}"
        _write_history(
            p,
            [
                (0, 0.0, 100, 0.7, 0.28, 1.0, 3.8, 7.0),
                (1, age, 100, 0.5, 0.48, 1.1, 3.8, 7.1),
            ],
        )
        _write_steps(p, [(1, w, 1, 10, 1e33, 0.0, 1e-17)])
        paths[(v, m)] = p
    card = ds.score_case_ladders(
        "ov",
        [
            ("m1", paths[("off", "m1")]),
            ("m0.7", paths[("off", "m0.7")]),
            ("m0.5", paths[("off", "m0.5")]),
        ],
        [
            ("m1", paths[("on", "m1")]),
            ("m0.7", paths[("on", "m0.7")]),
            ("m0.5", paths[("on", "m0.5")]),
        ],
        xc_targets=(0.5,),
    )
    assert card.equal_error_cost.status == "interpolated"
    assert card.equal_error_cost.target_dage_pct == pytest.approx(2.0)
    assert card.equal_error_cost.wall_s == pytest.approx(2.0)
    assert card.equal_error_cost.off_wall_s == pytest.approx(2.0)
    assert card.equal_error_cost.wall_ratio_vs_off_base == pytest.approx(1.0)
    assert "eq-err target (%)" in ds.format_markdown([card])

    # Non-overlapping error ranges -> n/a (no overlap)
    _write_history(
        paths[("on", "m1")],
        [
            (0, 0.0, 100, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 100.8, 100, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    card_no = ds.score_case_ladders(
        "ov",
        [
            ("m1", paths[("off", "m1")]),
            ("m0.7", paths[("off", "m0.7")]),
            ("m0.5", paths[("off", "m0.5")]),
        ],
        [
            ("m1", paths[("on", "m1")]),
            ("m0.7", paths[("on", "m0.7")]),
            ("m0.5", paths[("on", "m0.5")]),
        ],
        xc_targets=(0.5,),
    )
    assert card_no.equal_error_cost.status == "n/a (no overlap)"
    assert card_no.equal_error_cost.target_dage_pct is None


def test_no_trend_outside_range_and_cannot_rank(tmp_path: pathlib.Path) -> None:
    ob = tmp_path / "c.off.m1"
    of = tmp_path / "c.off.m0.5"
    _write_history(
        ob,
        [
            (0, 0.0, 100, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 100.2, 100, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    _write_history(
        of,
        [
            (0, 0.0, 200, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 100.0, 200, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )

    # on: non-monotone errors (0.5%, 1.0%, ref) and large shift_fine (2.0%)
    n1 = tmp_path / "c.on.m1"
    n2 = tmp_path / "c.on.m0.7"
    n3 = tmp_path / "c.on.m0.5"
    _write_history(
        n1,
        [
            (0, 0.0, 100, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 102.5, 100, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    _write_history(
        n2,
        [
            (0, 0.0, 200, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 103.0, 200, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    _write_history(
        n3,
        [
            (0, 0.0, 400, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 102.0, 400, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    card = ds.score_case_ladders(
        "c",
        [("m1", ob), ("m0.5", of)],
        [("m1", n1), ("m0.7", n2), ("m0.5", n3)],
        xc_targets=(0.5,),
    )
    assert card.equal_error_cost.status == "no trend (on)"
    assert card.ranking_status == "cannot rank"

    # Non-overlapping measured ranges (off=0.2% < min on err 0.5%).
    _write_history(
        n1,
        [
            (0, 0.0, 100, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 102.0, 100, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    _write_history(
        n2,
        [
            (0, 0.0, 200, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 100.5, 200, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    _write_history(
        n3,
        [
            (0, 0.0, 400, 0.7, 0.28, 1.0, 3.8, 7.0),
            (1, 100.0, 400, 0.5, 0.48, 1.1, 3.8, 7.1),
        ],
    )
    card2 = ds.score_case_ladders(
        "c",
        [("m1", ob), ("m0.5", of)],
        [("m1", n1), ("m0.7", n2), ("m0.5", n3)],
        xc_targets=(0.5,),
    )
    assert card2.equal_error_cost.status == "n/a (no overlap)"


def test_strict_tsv_errors_and_incomplete_last_line(
    tmp_path: pathlib.Path,
) -> None:
    good_tail = tmp_path / "tail.tsv"
    good_tail.write_text(
        "model\ttries\twall_s\n1\t2\t1.0\n2\t1\n", encoding="utf-8"
    )
    tbl = ds.read_tsv(good_tail)
    assert tbl.incomplete_last_line == 1
    assert ds._int_col(tbl, "tries", good_tail) == [2]

    bad_mid = tmp_path / "mid.tsv"
    bad_mid.write_text(
        "model\ttries\twall_s\n1\t2\n2\t1\t1.0\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"mid\.tsv:2"):
        ds.read_tsv(bad_mid)

    bad_int = tmp_path / "int.tsv"
    bad_int.write_text("model\ttries\n1\tnotanint\n", encoding="utf-8")
    t_int = ds.read_tsv(bad_int)
    with pytest.raises(ValueError, match=r"int\.tsv:2.*tries"):
        ds._int_col(t_int, "tries", bad_int)


def test_center_he4_after_h_exhaustion_and_end_point(
    tmp_path: pathlib.Path,
) -> None:
    ob = tmp_path / "hb.off.m1"
    of = tmp_path / "hb.off.m0.5"
    nb = tmp_path / "hb.on.m1"
    nf = tmp_path / "hb.on.m0.5"
    # Pre-exhaustion row has center_he4=0.50 (must not trigger Yc=0.5 yet).
    for path, age_he, age_end in (
        (ob, 202.0, 303.0),
        (of, 200.0, 300.0),
        (nb, 201.0, 301.0),
        (nf, 200.0, 300.0),
    ):
        _write_history(
            path,
            [
                (0, 10.0, 100, 0.2, 0.50, 1.0, 3.8, 7.0),
                (1, 100.0, 100, 0.0, 0.90, 1.5, 3.7, 8.0),
                (2, age_he, 100, 0.0, 0.50, 1.6, 3.7, 8.1),
                (3, age_end, 100, 0.0, 0.01, 1.8, 3.6, 8.2),
            ],
        )
    rc = ds.main(
        [
            "--root",
            str(tmp_path),
            "--format",
            "json",
            "--output",
            str(tmp_path / "out.json"),
        ]
    )
    assert rc == 0
    card = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))[0]
    assert card["off"]["levels"][0]["checkpoints"]["Yc=0.5"][
        "star_age"
    ] == pytest.approx(202.0)
    assert card["off"]["errors"][0]["end_diff"]["dage_pct"] == pytest.approx(
        1.0
    )


def test_departure_scorecard_auto_detects_hb_2m_case_check(
    tmp_path: pathlib.Path,
) -> None:
    for variant, m_core in (("off", 0.19), ("on", 0.30)):
        run = tmp_path / f"hb_2M.{variant}.m1"
        logs = run / "LOGS"
        logs.mkdir(parents=True)
        header = [
            "1 2 3",
            "recipe mode capture",
            '"r" "m" "-"',
            "",
            "1 2 3 4 5 6 7 8 9",
            "model_number star_age num_zones center_h1 center_he4 "
            "mass_conv_core log_L log_Teff log_center_T",
        ]
        body = [
            f"0 1.0e8 100 0.0 0.80 {m_core - 0.01:.4f} 1.5 3.7 8.0",
            f"1 2.0e8 100 0.0 0.20 {m_core + 0.01:.4f} 1.6 3.7 8.1",
        ]
        (logs / "history.data").write_text(
            "\n".join(header + body) + "\n", encoding="utf-8"
        )
    out_md = tmp_path / "hb.md"
    rc = ds.main(
        [
            "--root",
            str(tmp_path),
            "--format",
            "md",
            "--output",
            str(out_md),
        ]
    )
    assert rc == 0
    text = out_md.read_text(encoding="utf-8")
    assert "Case's own check" in text
    assert "PASS (0.200 in [0.14,0.25]; max±5=0.200)" in text
    assert "FAIL (0.310 outside [0.14,0.25]; max±5=0.310)" in text


def test_departure_scorecard_marks_unfinished_run_na(
    tmp_path: pathlib.Path,
) -> None:
    for variant in ("off", "on"):
        run = tmp_path / f"12M_pre_ms_to_core_collapse.{variant}.m1"
        logs = run / "LOGS"
        logs.mkdir(parents=True)
        (run / "run.txt").write_text(
            "mode control; stop: max_steps 50\n", encoding="utf-8"
        )
        (logs / "history.data").write_text(
            "1 2 3\nh\nr\n\n1 2 3 4 5 6 7 8 9 10\n"
            "model_number star_age num_zones center_h1 center_he4 "
            "fe_core_mass fe_core_infall log_L log_Teff log_center_T\n"
            "50 1.0e7 100 0.0 0.0 0.1 1.0e3 4.5 3.8 8.9\n",
            encoding="utf-8",
        )
    out_md = tmp_path / "cc.md"
    rc = ds.main(
        ["--root", str(tmp_path), "--format", "md", "--output", str(out_md)]
    )
    assert rc == 0
    text = out_md.read_text(encoding="utf-8")
    assert "n/a (not finished)" in text
    assert "FAIL" not in text


def test_log_teff_checkpoints_on_wd_ladder(tmp_path: pathlib.Path) -> None:
    # C/O WD cooling tracks: center_h1 == center_he4 == 0 throughout.
    # off (dedt): errors 4.0% (m1, w=1), 1.0% (m0.5, w=4), ref (m0.25, w=8)
    # on (epsgrav): errors 2.0% (m1, w=2), 0.5% (m0.5, w=8), ref (m0.25, w=16)
    # Overlap is [1.0, 2.0] -> target = 2.0%, wall ratio = 1.00x;
    # shift_fine = 0.1% < 0.5 * 2.0% -> ranking = "epsgrav".
    specs = {
        ("dedt", "m1"): (104.0, 208.0, 1.0),
        ("dedt", "m0.5"): (101.0, 202.0, 4.0),
        ("dedt", "m0.25"): (100.0, 200.0, 8.0),
        ("epsgrav", "m1"): (102.1, 204.2, 2.0),
        ("epsgrav", "m0.5"): (100.6, 201.2, 8.0),
        ("epsgrav", "m0.25"): (100.1, 200.2, 16.0),
    }
    for (variant, mesh), (a45, a42, w) in specs.items():
        p = tmp_path / f"wd.{variant}.{mesh}"
        _write_history(
            p,
            [
                (0, 0.0, 400, 0.0, 0.0, -1.0, 4.70, 7.60),
                (1, 0.5 * a45, 400, 0.0, 0.0, -1.5, 4.60, 7.50),
                (2, 1.5 * a45, 400, 0.0, 0.0, -2.0, 4.40, 7.30),
                (3, a42, 400, 0.0, 0.0, -2.8, 4.20, 7.10),
                (4, a42 * 1.2, 400, 0.0, 0.0, -3.2, 4.05, 6.95),
            ],
        )
        _write_steps(p, [(1, w, 1, 10, 1e33, 0.0, 1e-17)])

    out_json = tmp_path / "wd.json"
    rc = ds.main(
        [
            "--root",
            str(tmp_path),
            "--off-label",
            "dedt",
            "--on-label",
            "epsgrav",
            "--log-teff",
            "4.80,4.50,4.20,4.00",
            "--format",
            "json",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    card = json.loads(out_json.read_text(encoding="utf-8"))[0]
    off_cp = card["off"]["levels"][0]["checkpoints"]
    # Thresholds above start (4.80) and below end (4.00) must be absent;
    # default Xc/Yc checkpoints must be suppressed when only --log-teff is set.
    assert sorted(off_cp.keys()) == ["logTeff=4.2", "logTeff=4.5"]
    assert off_cp["logTeff=4.5"]["star_age"] == pytest.approx(104.0)
    assert off_cp["logTeff=4.5"]["log_L"] == pytest.approx(-1.75)
    assert off_cp["logTeff=4.5"]["log_Teff"] == pytest.approx(4.50)
    assert off_cp["logTeff=4.5"]["log_Tc"] == pytest.approx(7.40)
    assert off_cp["logTeff=4.2"]["star_age"] == pytest.approx(208.0)

    # Nonzero self-error, shift_fine ranking, and overlapping eq-err cost.
    assert card["off"]["errors"][0]["max_abs_dage_pct"] == pytest.approx(4.0)
    assert card["on"]["errors"][0]["max_abs_dage_pct"] == pytest.approx(
        100.0 * 2.0 / 100.1
    )
    assert card["shift_fine_max_dage_pct"] == pytest.approx(0.1)
    assert card["ranking_status"] == "epsgrav"
    eq = card["equal_error_cost"]
    assert eq["status"] == "interpolated"
    assert eq["target_dage_pct"] == pytest.approx(100.0 * 2.0 / 100.1)
    assert eq["wall_ratio_vs_off_base"] == pytest.approx(2.0 / eq["off_wall_s"])
    assert eq["wall_ratio_vs_off_base"] == pytest.approx(1.0, rel=1e-2)


def test_resolve_history_path_refuses_ambiguous_multifile(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`departure_scorecard._resolve_history_path` returns None on ambiguity."""
    run_dir = tmp_path / "multi"
    p_a = run_dir / "LOGS_part1" / "history.data"
    p_b = run_dir / "LOGS_part2" / "history.data"
    p_a.parent.mkdir(parents=True)
    p_b.parent.mkdir(parents=True)
    p_a.write_text("1\n", encoding="utf-8")
    p_b.write_text("2\n", encoding="utf-8")
    (run_dir / "case_result.json").write_text(
        json.dumps(
            {
                "history_files": [
                    "LOGS_part1/history.data",
                    "LOGS_part2/history.data",
                ]
            }
        ),
        encoding="utf-8",
    )
    assert ds._resolve_history_path(run_dir) is None
    err = capsys.readouterr().err
    assert "LOGS_part1/history.data" in err
    assert "LOGS_part2/history.data" in err
    assert ds._resolve_history_path(run_dir, log_directory="LOGS_part2") == p_b
