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
    rows: list[tuple[int, float, float, float, float, float, float]],
) -> None:
    logs = run_dir / "LOGS"
    logs.mkdir(parents=True, exist_ok=True)
    header = [
        "1 2 3",
        "recipe mode capture",
        '"r" "m" "-"',
        "",
        "1 2 3 4 5 6 7",
        "model_number star_age num_zones center_h1 log_L log_Teff log_center_T",
    ]
    body = [
        f"{m} {a:.12E} {nz:.0f} {xc:.10f} {ll:.8f} {lt:.8f} {tc:.8f}"
        for m, a, nz, xc, ll, lt, tc in rows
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


def test_score_case_computes_self_conv_conservation_retries_and_cost(
    tmp_path: pathlib.Path,
) -> None:
    ob = tmp_path / "star.off.base"
    of = tmp_path / "star.off.fine"
    nb = tmp_path / "star.on.base"
    nf = tmp_path / "star.on.fine"

    _write_history(
        ob,
        [
            (0, 0.0, 100, 0.7, 1.0, 3.8, 7.0),
            (1, 101.0, 100, 0.5, 1.11, 3.81, 7.11),
            (2, 202.0, 110, 0.3, 1.21, 3.82, 7.21),
        ],
    )
    _write_history(
        of,
        [
            (0, 0.0, 150, 0.7, 1.0, 3.8, 7.0),
            (1, 100.0, 150, 0.5, 1.10, 3.80, 7.10),
            (2, 200.0, 160, 0.3, 1.20, 3.81, 7.20),
        ],
    )
    _write_history(
        nb,
        [
            (0, 0.0, 120, 0.7, 1.0, 3.8, 7.0),
            (1, 100.5, 120, 0.5, 1.105, 3.805, 7.105),
            (2, 201.2, 130, 0.3, 1.206, 3.815, 7.206),
        ],
    )
    _write_history(
        nf,
        [
            (0, 0.0, 180, 0.7, 1.0, 3.8, 7.0),
            (1, 99.5, 180, 0.5, 1.100, 3.800, 7.100),
            (2, 199.2, 190, 0.3, 1.200, 3.810, 7.200),
        ],
    )
    _write_steps(
        ob,
        [
            (1, 1.0, 1, 3, -1.0e34, 1.0e-18, -2.0e-17),
            (2, 2.0, 3, 5, 2.0e34, 0.0, 1.0e-17),
        ],
    )
    _write_steps(
        of,
        [
            (1, 2.0, 1, 4, -5.0e33, 0.0, 1.0e-18),
            (2, 4.0, 1, 4, 1.0e33, 0.0, 2.0e-18),
        ],
    )
    _write_steps(
        nb,
        [
            (1, 1.5, 2, 4, -3.0e33, 2.0e-18, 5.0e-18),
            (2, 3.0, 1, 4, 1.0e33, 0.0, 3.0e-18),
        ],
    )
    _write_steps(
        nf,
        [
            (1, 3.0, 1, 4, -1.0e33, 0.0, 1.0e-18),
            (2, 6.0, 1, 4, 5.0e32, 0.0, 1.0e-18),
        ],
    )
    _write_energy(
        ob,
        [(1, "-1e-12", "1e-12", "NaN", "NaN", 0, "1e-16", "2e-16")],
    )
    _write_energy(
        nb,
        [(1, "-5e-13", "5e-13", "1e-14", "2e-14", 1, "1e-17", "3e-17")],
    )

    card = ds.score_case(
        "star",
        ob,
        of,
        nb,
        nf,
        xc_targets=(0.5, 0.3),
    )
    assert card.off.max_abs_self_dage_pct == pytest.approx(1.0)
    assert card.on.max_abs_self_dage_pct == pytest.approx(
        (100.5 / 99.5 - 1.0) * 100.0
    )
    assert card.off.base.retries_total == 2
    assert card.off.base.max_retries_per_step == 2
    assert card.off.base.retry_rate == pytest.approx(1.0)
    assert card.off.base.energy_error_max_abs is None
    assert card.on.base.energy_error_max_abs == pytest.approx(2.0e-14)
    assert card.on.base.energy_unmeasured_total == 1
    assert card.off.base.species_remap_dx_max_abs == pytest.approx(2.0e-17)
    assert card.cost_ratio_wall_base == pytest.approx(1.5)
    assert card.cost_ratio_iters_base == pytest.approx(1.0)
    assert card.equal_error_note.startswith("matched_band")

    md = ds.format_markdown([card])
    assert "| `star` | `off`" in md
    assert "n/a" in md
    tsv = ds.format_tsv([card])
    assert tsv.splitlines()[0].startswith("case\tvariant\tself_max_dage_pct")


def test_missing_optional_files_report_na_not_fabricated(
    tmp_path: pathlib.Path,
) -> None:
    ob = tmp_path / "case.off.base"
    of = tmp_path / "case.off.fine"
    nb = tmp_path / "case.on.base"
    nf = tmp_path / "case.on.fine"
    for d in (ob, of, nb, nf):
        _write_history(
            d,
            [
                (0, 0.0, 80, 0.7, 1.0, 3.8, 7.0),
                (1, 50.0, 80, 0.4, 1.2, 3.9, 7.1),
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
    payload = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert len(payload) == 1
    base = payload[0]["off"]["base"]
    assert base["energy_conservative_max_abs"] is None
    assert base["species_remap_dx_max_abs"] is None
    assert base["wall_s"] is None
    assert base["retries_total"] is None


def test_missing_off_fine_keeps_on_self_conv_and_marks_off_na(
    tmp_path: pathlib.Path,
) -> None:
    ob = tmp_path / "c1.base"
    nb = tmp_path / "c1.mesa.x1"
    nf = tmp_path / "c1.mesa.x07"
    _write_history(
        ob,
        [
            (0, 0.0, 100, 0.7, 1.0, 3.8, 7.0),
            (1, 100.0, 100, 0.5, 1.1, 3.8, 7.1),
        ],
    )
    _write_history(
        nb,
        [
            (0, 0.0, 110, 0.7, 1.0, 3.8, 7.0),
            (1, 101.0, 110, 0.5, 1.12, 3.8, 7.1),
        ],
    )
    _write_history(
        nf,
        [
            (0, 0.0, 150, 0.7, 1.0, 3.8, 7.0),
            (1, 100.0, 150, 0.5, 1.10, 3.8, 7.1),
        ],
    )
    rc = ds.main(
        [
            "--root",
            str(tmp_path),
            "--off-label",
            "base",
            "--on-label",
            "mesa",
            "--base-label",
            "x1",
            "--fine-label",
            "x07",
            "--xc",
            "0.5",
            "--format",
            "json",
            "--output",
            str(tmp_path / "out.json"),
        ]
    )
    assert rc == 0
    card = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))[0]
    assert card["off"]["max_abs_self_dage_pct"] is None
    assert card["on"]["max_abs_self_dage_pct"] == pytest.approx(1.0)
    assert card["shift_base"][0]["dage_pct"] == pytest.approx(1.0)
    assert card["shift_fine"] == []
