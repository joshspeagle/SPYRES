# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the frozen-engine capture command (``#2219``).

The frozen engine cannot run in these tests; a stand-in command
(``tests/fixtures/lab_capture/fake_engine.py``) writes synthetic dumps in
the frozen record layout, and the committed synthetic snapshot is checked
to be exactly what the library writes.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import shlex
import shutil
import sys
import tomllib
from types import ModuleType

import pytest

from spyres.lab.capture import _toml, cli
from spyres.lab.capture import manifest as mf
from spyres.lab.capture.history import (
    SECONDS_PER_YEAR,
    read_star_ages,
    read_surf_avg_omega,
)
from spyres.lab.capture.plan import (
    CAPTURE_DIR_ENV,
    ENGINE_CMD_ENV,
    capture_root,
    engine_command,
    plan_run,
)
from spyres.lab.capture.recipe import (
    Target,
    Window,
    load_recipe,
    parse_models,
)
from spyres.lab.capture.runner import (
    assemble,
    derive_rotation,
    execute,
    has_rotation_state,
    jacobian_spec_covers,
)
from spyres.lab.capture.start_model import (
    part_first_model,
    resolve_start_model_file,
)
from spyres.lab.capture.stepdump import filter_dump, scan

REPO = pathlib.Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures" / "lab_capture"
RECIPE = REPO / "benchmarks" / "v030" / "capture_targets.toml"


def _synthetic() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "lab_capture_synthetic", FIXTURES / "synthetic.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SYN = _synthetic()


def _target(**kw: object) -> Target:
    base: dict[str, object] = {
        "name": "t",
        "suite": "star",
        "case": "some_case",
        "part": 2,
        "part_inlist": "inlist_x_header",
        "nvar": 7,
        "op_split_burn": False,
        "rotation": False,
        "consumers": (),
        "windows": (),
    }
    base.update(kw)
    return Target(**base)  # type: ignore[arg-type]


def test_parse_models_expands_ranges_and_rejects_bad_items() -> None:
    assert parse_models("10-12, 15,11") == [10, 11, 12, 15]
    for bad in ("", "0", "5-3", "a", "3,,4"):
        with pytest.raises(ValueError):
            parse_models(bad)


def test_committed_recipe_loads_and_covers_the_issue_targets() -> None:
    targets = load_recipe(RECIPE)
    cases = {t.case for t in targets.values()}
    assert {
        "timing",
        "1.3M_ms_high_Z",
        "16M_predictive_mix",
        "1.5M_with_diffusion",
        "20M_z2m2_high_rotation",
        "12M_pre_ms_to_core_collapse",
        "20M_pre_ms_to_core_collapse",
        "c13_pocket",
        "evolve_both_stars",
    } <= cases
    for name in (
        "1.5M",
        "16M",
        "c13",
        "20M-rotation",
        "12M-part6",
        "20M-part7",
        "evolve_both_stars",
    ):
        assert targets[name].window("start")
    assert targets["evolve_both_stars"].suite == "binary"
    assert targets["evolve_both_stars"].nstars == 2
    assert targets["evolve_both_stars"].window("detached").models == tuple(
        range(1, 31)
    )
    twelve = next(
        t for t in targets.values() if t.case == "12M_pre_ms_to_core_collapse"
    )
    kept = {m for w in twelve.windows for m in (w.keep or w.models)}
    assert {2679, 2850, 2898} <= kept
    assert twelve.op_split_burn
    for name in ("12M-part4", "12M-part5", "12M-part6"):
        assert targets[name].rotation is False
    assert targets["20M-rotation"].rotation is True
    hz = next(t for t in targets.values() if t.case == "1.3M_ms_high_Z")
    covered = {m for w in hz.windows for m in w.models}
    assert set(range(10, 201)) <= covered


def test_recipe_rejects_noncontiguous_windows_and_unknown_keys(
    tmp_path: pathlib.Path,
) -> None:
    head = 'schema = "spyres-capture-targets/1"\n[[targets]]\n'
    body = (
        'name = "a"\nsuite = "star"\ncase = "c"\npart = 1\n'
        'part_inlist = "i"\nnvar = 12\n[[targets.windows]]\nlabel = "w"\n'
    )
    p = tmp_path / "r.toml"
    p.write_text(head + body + 'models = "1-3,5"\n')
    with pytest.raises(ValueError, match="contiguous"):
        load_recipe(p)
    p.write_text(head + body + 'models = "1-3"\nbogus = 1\n')
    with pytest.raises(ValueError, match="unknown keys"):
        load_recipe(p)
    p.write_text(head + body + 'models = "1-3"\nkeep = "4"\n')
    with pytest.raises(ValueError, match="outside"):
        load_recipe(p)


def test_plan_sets_only_existing_stepdump_switches(
    tmp_path: pathlib.Path,
) -> None:
    w = Window(
        label="w",
        models=(10, 11, 12),
        every_call=True,
        jacobian_zones="1:100000",
        artifacts=("tams.mod",),
    )
    run = plan_run(_target(windows=(w,)), w, tmp_path, ["eng", "--x"])
    assert run.env == {
        "SPYRES_STEPDUMP": str(run.snapshot_dir / "stepdump.raw.txt"),
        "SPYRES_STEPDUMP_FIRST": "10",
        "SPYRES_STEPDUMP_STEPS": "3",
        "SPYRES_STEPDUMP_STAGE": "2",
        "SPYRES_STEPDUMP_OCCURRENCE": "1",
        "SPYRES_STEPDUMP_NSTARS": "1",
        "SPYRES_STEPDUMP_EVERY_CALL": "1",
        "SPYRES_STEPDUMP_XTRA_JAC_ZONES": "1:100000",
    }
    assert run.argv[:5] == ("eng", "--x", "trace", "star", "some_case")
    assert "--keep-artifacts" in run.argv
    assert run.snapshot_dir == tmp_path / "star" / "some_case" / "p2_w"
    # Every variable named here is read by the frozen engine.
    frozen = (REPO / "crates/spyres-star/src/io/stepdump.rs").read_text() + (
        REPO / "crates/spyres-star/src/solver/henyey.rs"
    ).read_text()
    for var in run.env:
        assert f'"{var}"' in frozen, var


def test_engine_command_and_capture_root_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENGINE_CMD_ENV, raising=False)
    monkeypatch.delenv(CAPTURE_DIR_ENV, raising=False)
    assert engine_command(None) == ["spyres"]
    assert capture_root(None) == pathlib.Path(".spyres-lab/captures")
    monkeypatch.setenv(ENGINE_CMD_ENV, "/opt/py -m spyres.cli")
    monkeypatch.setenv(CAPTURE_DIR_ENV, "/data/caps")
    assert engine_command(None) == ["/opt/py", "-m", "spyres.cli"]
    assert capture_root(None) == pathlib.Path("/data/caps")
    assert engine_command("a b") == ["a", "b"]
    assert capture_root("x") == pathlib.Path("x")


def test_jacobian_spec_coverage() -> None:
    assert jacobian_spec_covers("1:100000", 3)
    assert jacobian_spec_covers("1,2:3", 3)
    assert not jacobian_spec_covers("1:2", 3)
    assert not jacobian_spec_covers("", 3)


def test_toml_writer_round_trips_floats_bit_for_bit() -> None:
    vals = [7000.0, 1e30, 1e-05, 0.1, 2.0**-1074, 189440272800.0]
    doc: dict[str, _toml.TomlValue] = {
        "a": {"v": vals, "s": 'q"\\\n'},
        "t": [{"x": 1}, {"x": 2}],
    }
    back = tomllib.loads(_toml.dumps(doc))
    assert back["a"]["v"] == vals
    assert back["a"]["s"] == 'q"\\\n'
    assert back["t"] == [{"x": 1}, {"x": 2}]
    with pytest.raises(ValueError):
        _toml.dumps({"x": float("nan")})


def test_scan_counts_calls_zones_and_complete_jacobians(
    tmp_path: pathlib.Path,
) -> None:
    p = tmp_path / "d.txt"
    p.write_text("\n".join(SYN.dump_lines([7, 8], retry_model=8)) + "\n")
    s = scan(p)
    assert s.models(1) == [7, 8]
    assert [(c.model, c.call, c.nz) for c in s.calls] == [
        (7, 1, 3),
        (8, 1, 3),
        (8, 2, 0),
    ]
    assert s.calls[0].dt == 7000.0 and s.calls[2].dt == 4000.0
    assert s.calls[0].complete_jacobian_iterations(7) == [1, 2]
    assert s.names[1].variables == SYN.VARIABLES
    assert s.names[1].equations == SYN.EQUATIONS
    assert s.skipped == {
        "XTRA SCALAR_gradT_excess_alpha": 6,
        "XTRA MLT_gradT": 18,
    }


def test_filter_keeps_selected_models_and_jacobian_iterations(
    tmp_path: pathlib.Path,
) -> None:
    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_text("\n".join(SYN.dump_lines([7, 8, 9])) + "\n")
    filter_dump(src, dst, keep_model=lambda m: m != 8, max_jacobian_iteration=1)
    s = scan(dst)
    assert s.models(1) == [7, 9]
    assert sorted(s.calls[0].jac_entries) == [1]
    assert s.calls[0].iterations == {1, 2}
    assert "NAMES" in dst.read_text()


def test_history_ages_by_model(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "history.data"
    p.write_text(SYN.history_text(5))
    ages = read_star_ages(p)
    assert ages == {m: SYN.age_yr(m) for m in range(1, 6)}


def test_committed_synthetic_snapshot_is_what_the_library_writes(
    tmp_path: pathlib.Path,
) -> None:
    out = tmp_path / "snap"
    SYN.write_fixture(out)
    ref = FIXTURES / "synthetic"
    names = sorted(
        p.relative_to(ref).as_posix() for p in ref.rglob("*") if p.is_file()
    )
    got = sorted(
        p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()
    )
    assert got == names
    for n in names:
        assert (out / n).read_bytes() == (ref / n).read_bytes(), n


def test_synthetic_manifest_round_trips_and_verifies() -> None:
    snap = FIXTURES / "synthetic"
    assert mf.verify(snap) == []
    doc = mf.read_manifest(snap)
    assert doc["layout"]["variables"] == SYN.VARIABLES
    assert doc["conventions"]["zone_order"] == "surface-first"
    s7 = doc["snapshots"][0]
    assert (s7["model"], s7["call"], s7["nz"]) == (7, 1, 3)
    assert s7["age_start_s"] == SYN.age_yr(6) * SECONDS_PER_YEAR
    assert s7["jacobian_iterations"] == [1, 2]
    assert "start_state" in s7["quantities"]
    retry = doc["snapshots"][2]
    assert (retry["call"], retry["quantities"]) == (
        2,
        ["solver_scalars", "age"],
    )


def test_verify_detects_a_changed_file(tmp_path: pathlib.Path) -> None:
    snap = tmp_path / "s"
    SYN.write_fixture(snap)
    with (snap / "stepdump.txt").open("a") as fh:
        fh.write("DONE\n")
    problems = mf.verify(snap)
    assert len(problems) == 1 and "stepdump.txt" in problems[0]
    assert cli.main(["verify", str(snap)]) == 1


def test_run_with_stand_in_engine_writes_verified_snapshots(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SPYRES_FAKE_SURF_AVG_OMEGA", "1e-5")
    recipe = tmp_path / "r.toml"
    recipe.write_text(
        'schema = "spyres-capture-targets/1"\n'
        "[[targets]]\n"
        'name = "syn"\nsuite = "star"\ncase = "syn_case"\npart = 1\n'
        'part_inlist = "inlist_syn_header"\nnvar = 7\nrotation = true\n'
        "[[targets.windows]]\n"
        'label = "steps"\nmodels = "4-7"\nkeep = "4-5,7"\n'
        'jacobian_zones = "1:100000"\njacobian_iterations = 1\n'
        'artifacts = ["final.mod"]\n'
        "[[targets.windows]]\n"
        'label = "extra"\nmodels = "3"\noptional = true\n'
    )
    engine = f"{shlex.quote(sys.executable)} " + shlex.quote(
        str(FIXTURES / "fake_engine.py")
    )
    root = tmp_path / "caps"
    args = ["--recipe", str(recipe), "--engine-cmd", engine]
    assert cli.main(["plan", *args, "--capture-dir", str(root)]) == 0
    assert "SPYRES_STEPDUMP_FIRST=4" in capsys.readouterr().out
    status = cli.main(
        ["run", *args, "--capture-dir", str(root), "--engine-commit", "abc"]
    )
    assert status == 0, capsys.readouterr().out
    snap = root / "star" / "syn_case" / "p1_steps"
    assert not (root / "star" / "syn_case" / "p1_extra").exists()
    assert mf.verify(snap) == []
    doc = mf.read_manifest(snap)
    assert doc["engine"]["version"] == "0.2.0"
    assert doc["engine"]["commit"] == "abc"
    assert doc["dump"]["models"] == [4, 5, 7]
    assert {f["role"] for f in doc["files"]} == {
        "stepdump",
        "history",
        "artifact",
        "engine_log",
    }
    assert all(s["jacobian_iterations"] in ([1], []) for s in doc["snapshots"])
    assert {g["quantity"] for g in doc["gaps"]} >= {"omega"}
    assert not (snap / "stepdump.raw.txt").exists()
    # A second run into the same snapshot directory is refused.
    with pytest.raises(FileExistsError):
        cli.main(
            [
                "run",
                *args,
                "--capture-dir",
                str(root),
                "--engine-commit",
                "abc",
                "syn:steps",
            ]
        )


def test_binary_recipe_plan_and_assemble_use_two_stars_and_per_star_ages(
    tmp_path: pathlib.Path,
) -> None:
    recipe = tmp_path / "binary.toml"
    recipe.write_text(
        'schema = "spyres-capture-targets/1"\n'
        "[[targets]]\n"
        'name = "bin"\nsuite = "binary"\ncase = "pair"\npart = 1\n'
        'part_inlist = "inlist"\nnvar = 7\n'
        "[[targets.windows]]\n"
        'label = "start"\nmodels = "1-2"\n'
    )
    target = load_recipe(recipe)["bin"]
    assert target.nstars == 2
    window = target.window("start")
    run = plan_run(target, window, tmp_path / "caps", ["spyres"])
    assert run.env["SPYRES_STEPDUMP_NSTARS"] == "2"
    assert run.argv[:5] == ("spyres", "trace", "binary", "pair", "--out")

    sdir = run.snapshot_dir
    (sdir / "trace" / "LOGS1").mkdir(parents=True)
    (sdir / "trace" / "LOGS2").mkdir(parents=True)
    (sdir / "trace" / "LOGS1" / "history.data").write_text(
        "1 2 3\nmodel_number star_age surf_avg_omega\n"
        "0 1.0E+01 0.0E+00\n1 2.0E+01 0.0E+00\n"
    )
    (sdir / "trace" / "LOGS2" / "history.data").write_text(
        "1 2 3\nmodel_number star_age surf_avg_omega\n"
        "0 1.0E+02 0.0E+00\n1 2.0E+02 0.0E+00\n"
    )
    (sdir / "trace" / "binary_history.data").write_text(
        "1 2\nmodel_number age period_days\n1 1.0E+01 5.0E-01\n"
    )
    star1_lines = SYN.dump_lines([1, 2])
    star2_lines = [
        line.replace("NAMES 1 ", "NAMES 2 ")
        .replace("EQNAMES 1 ", "EQNAMES 2 ")
        .replace("CALL 1 ", "CALL 2 ")
        .replace("STATE 1 ", "STATE 2 ")
        .replace("DM 1 ", "DM 2 ")
        .replace("AUX 1 ", "AUX 2 ")
        .replace("EQU 1 ", "EQU 2 ")
        .replace("CORR 1 ", "CORR 2 ")
        .replace("NEWTON 1 ", "NEWTON 2 ")
        .replace("FOLD 1 ", "FOLD 2 ")
        .replace("TRY 1 ", "TRY 2 ")
        .replace("RESID 1 ", "RESID 2 ")
        for line in star1_lines
        if not line.startswith(("RUN", "DONE", "#", "XTRA"))
    ]
    (sdir / "stepdump.raw.txt").write_text(
        "\n".join([*star1_lines[:-1], *star2_lines, "DONE"]) + "\n"
    )
    out = assemble(
        sdir,
        target,
        window,
        engine={
            "name": "mesa-26.4.1",
            "version": "0.2.0",
            "version_line": "0.2.0",
            "commit": "test-engine-commit",
            "command": ["spyres"],
            "numerics_mode": "strict",
        },
        env=run.env,
        created_at="2026-12-25T00:00:00.000000Z",
    )
    assert out.ok
    doc = mf.read_manifest(sdir)
    ages = {(s["star"], s["model"]): s["age_start_s"] for s in doc["snapshots"]}
    assert ages[(1, 1)] == 10.0 * SECONDS_PER_YEAR
    assert ages[(1, 2)] == 20.0 * SECONDS_PER_YEAR
    assert ages[(2, 1)] == 100.0 * SECONDS_PER_YEAR
    assert ages[(2, 2)] == 200.0 * SECONDS_PER_YEAR
    hist_files = {
        f["path"]: (f["role"], f["facility"])
        for f in doc["files"]
        if f["role"] == "history"
    }
    assert hist_files["trace/binary_history.data"] == ("history", "history")
    assert hist_files["trace/LOGS1/history.data"] == ("history", "history")
    assert hist_files["trace/LOGS2/history.data"] == ("history", "history")

    # Missing star 2 model is reported as incomplete/missing.
    sdir2 = tmp_path / "missing_star2"
    (sdir2 / "trace" / "LOGS1").mkdir(parents=True)
    (sdir2 / "trace" / "LOGS1" / "history.data").write_text(
        "1 2 3\nmodel_number star_age surf_avg_omega\n"
        "0 1.0E+01 0.0E+00\n1 2.0E+01 0.0E+00\n"
    )
    (sdir2 / "stepdump.raw.txt").write_text("\n".join(star1_lines) + "\n")
    out2 = assemble(
        sdir2,
        target,
        window,
        engine={
            "name": "mesa-26.4.1",
            "version": "0.2.0",
            "version_line": "0.2.0",
            "commit": "test-engine-commit",
            "command": ["spyres"],
            "numerics_mode": "strict",
        },
        env=run.env,
        created_at="2026-12-25T00:00:00.000000Z",
    )
    assert not out2.ok
    assert out2.missing_models == [1, 2]


def test_recipe_rejects_invalid_suite_and_nstars(
    tmp_path: pathlib.Path,
) -> None:
    p = tmp_path / "bad.toml"
    base = (
        'schema = "spyres-capture-targets/1"\n[[targets]]\n'
        'name = "a"\ncase = "c"\npart = 1\npart_inlist = "i"\nnvar = 12\n'
        '[[targets.windows]]\nlabel = "w"\nmodels = "1-2"\n'
    )
    p.write_text(base.replace('case = "c"', 'suite = "astero"\ncase = "c"'))
    with pytest.raises(ValueError, match=r"star.*binary"):
        load_recipe(p)
    p.write_text(
        base.replace('case = "c"', 'suite = "binary"\ncase = "c"\nnstars = 0')
    )
    with pytest.raises(ValueError, match="nstars"):
        load_recipe(p)


def test_full_stages_passthrough_and_manifest_skip_optional(
    tmp_path: pathlib.Path,
) -> None:
    def _run_case(*, full_stages: bool) -> tuple[tuple[str, ...], bool]:
        flag_line = f"full_stages = {'true' if full_stages else 'false'}\n"
        recipe = tmp_path / f"fs_{full_stages}.toml"
        recipe.write_text(
            'schema = "spyres-capture-targets/1"\n[[targets]]\n'
            'name = "fs"\nsuite = "star"\ncase = "c"\npart = 1\n'
            f'part_inlist = "inlist"\nnvar = 7\n{flag_line}'
            '[[targets.windows]]\nlabel = "start"\nmodels = "1-2"\n'
        )
        target = load_recipe(recipe)["fs"]
        assert target.full_stages is full_stages
        window = target.window("start")
        run = plan_run(
            target, window, tmp_path / f"caps_{full_stages}", ["spyres"]
        )
        sdir = run.snapshot_dir
        (sdir / "trace" / "LOGS").mkdir(parents=True)
        (sdir / "trace" / "LOGS" / "history.data").write_text(
            "1 2 3\nmodel_number star_age surf_avg_omega\n1 1.0E+01 0.0E+00\n"
        )
        (sdir / "stepdump.raw.txt").write_text(
            "\n".join(SYN.dump_lines([1, 2])) + "\n"
        )
        out = assemble(
            sdir,
            target,
            window,
            engine={
                "name": "mesa-26.4.1",
                "version": "0.2.0",
                "version_line": "0.2.0",
                "commit": "test-engine-commit",
                "command": ["spyres"],
                "numerics_mode": "strict",
            },
            env=run.env,
            created_at="2026-12-26T00:00:00.000000Z",
        )
        assert out.ok
        doc = mf.read_manifest(sdir)
        return run.argv, bool(doc["case"]["skip_optional"])

    argv_default, skip_default = _run_case(full_stages=False)
    assert "--full-stages" not in argv_default
    assert skip_default is True

    argv_full, skip_full = _run_case(full_stages=True)
    assert "--full-stages" in argv_full
    assert skip_full is False


def test_part_first_model_from_mesa_setup_never_window_bounds(
    tmp_path: pathlib.Path,
) -> None:
    def _case(name: str) -> pathlib.Path:
        d = tmp_path / "star" / "test_suite" / name
        d.mkdir(parents=True)
        return d

    # 1. Pre-MS / new model -> 1.
    pre = _case("pre")
    (pre / "inlist_header").write_text(
        "&star_job\n"
        "  read_extra_star_job_inlist(1) = .true.\n"
        "  extra_star_job_inlist_name(1) = 'inlist_pre'\n"
        "/\n"
    )
    (pre / "inlist_pre").write_text(
        "&star_job\n  create_pre_main_sequence_model = .true.\n/\n"
    )
    assert part_first_model(pre, "inlist_header") == 1

    # 2. Loaded .mod (m=10) via MESA_SKIP_OPTIONAL cp mapping -> 11,
    #    even when assemble() is called on a mid-run window (280-300).
    mod_case = _case("mod10")
    (mod_case / "rn").write_text(
        "#!/usr/bin/env bash\n"
        'if [ -n "$MESA_SKIP_OPTIONAL" ]; then\n'
        "  cp standard_start.mod start.mod\n"
        "else\n"
        "  do_one inlist_start start.mod\n"
        "  cp start.mod standard_start.mod\n"
        "fi\n"
        "do_one inlist_main_header final.mod\n"
    )
    (mod_case / "inlist_main_header").write_text(
        "&star_job\n"
        "  read_extra_star_job_inlist(1) = .true.\n"
        "  extra_star_job_inlist_name(1) = 'inlist_main'\n"
        "/\n"
    )
    (mod_case / "inlist_main").write_text(
        "&star_job\n"
        "  load_saved_model = .true.\n"
        "  load_model_filename = 'start.mod'\n"
        "/\n"
    )
    (mod_case / "standard_start.mod").write_text("! header\nmodel_number 10\n")
    assert part_first_model(mod_case, "inlist_main_header") == 11

    target = _target(
        case="mod10",
        part=1,
        part_inlist="inlist_main_header",
        windows=(
            Window(label="start", models=(11, 12)),
            Window(label="mid-ms", models=(280, 281)),
        ),
    )
    for label in ("start", "mid-ms"):
        w = target.window(label)
        sdir = tmp_path / f"snap_{label}"
        (sdir / "trace" / "LOGS").mkdir(parents=True)
        (sdir / "trace" / "LOGS" / "history.data").write_text(
            "1 2 3\nmodel_number star_age surf_avg_omega\n"
            f"{w.first} 1.0E+01 0.0E+00\n"
        )
        (sdir / "stepdump.raw.txt").write_text(
            "\n".join(SYN.dump_lines(list(w.models))) + "\n"
        )
        out = assemble(
            sdir,
            target,
            w,
            engine={
                "name": "mesa-26.4.1",
                "version": "0.2.0",
                "version_line": "0.2.0",
                "commit": "test-engine-commit",
                "command": ["spyres"],
                "numerics_mode": "strict",
            },
            env={},
            created_at="2026-12-26T00:00:00.000000Z",
            mesa_dir=tmp_path,
        )
        assert out.ok
        doc = mf.read_manifest(sdir)
        assert doc["case"]["part_first_model"] == 11

    # 3. Loaded .mod + set_initial_model_number = .true. -> init + 1.
    reset = _case("reset")
    (reset / "inlist_reset_header").write_text(
        "&star_job\n"
        "  read_extra_star_job_inlist(1) = .true.\n"
        "  extra_star_job_inlist_name(1) = 'inlist_reset'\n"
        "/\n"
    )
    (reset / "inlist_reset").write_text(
        "&star_job\n"
        "  load_saved_model = .true.\n"
        "  load_model_filename = 'lgL.mod'\n"
        "  set_initial_model_number = .true.\n"
        "  initial_model_number = 0\n"
        "/\n"
    )
    (reset / "lgL.mod").write_text("model_number 1259\n")
    assert part_first_model(reset, "inlist_reset_header") == 1

    (reset / "inlist_reset").write_text(
        "&star_job\n"
        "  load_saved_model = .true.\n"
        "  load_model_filename = 'lgL.mod'\n"
        "  set_initial_model_number = .true.\n"
        "  initial_model_number = 42\n"
        "/\n"
    )
    assert part_first_model(reset, "inlist_reset_header") == 43

    # 4. Missing .mod with load_saved_model = .true. fails loudly.
    with pytest.raises(FileNotFoundError):
        part_first_model(mod_case, "inlist_main_header", skip_optional=False)

    # 5. Missing case_dir, missing part_inlist, missing extra inlist fail.
    with pytest.raises(FileNotFoundError, match="directory"):
        part_first_model(tmp_path / "no_such_case", "inlist_header")
    with pytest.raises(FileNotFoundError, match="part_inlist"):
        part_first_model(pre, "no_such_inlist")
    miss_extra = _case("miss_extra")
    (miss_extra / "inlist_header").write_text(
        "&star_job\n"
        "  read_extra_star_job_inlist(1) = .true.\n"
        "  extra_star_job_inlist_name(1) = 'missing_extra'\n"
        "/\n"
    )
    with pytest.raises(FileNotFoundError, match="missing_extra"):
        part_first_model(miss_extra, "inlist_header")

    # 6. Unknown if-line or elif-line in rn raises ValueError.
    bad_if = _case("bad_if")
    (bad_if / "inlist_header").write_text("&star_job\n/\n")
    (bad_if / "rn").write_text(
        'if [ -n "$OTHER_FLAG" ]; then\n  cp a.mod b.mod\nfi\n'
    )
    with pytest.raises(ValueError, match="unsupported if"):
        part_first_model(bad_if, "inlist_header")

    bad_elif = _case("bad_elif")
    (bad_elif / "inlist_header").write_text("&star_job\n/\n")
    (bad_elif / "rn").write_text(
        'if [ -n "$MESA_SKIP_OPTIONAL" ]; then\n'
        "  cp a.mod b.mod\n"
        'elif [ -n "$OTHER" ]; then\n'
        "  cp c.mod b.mod\n"
        "fi\n"
    )
    with pytest.raises(ValueError, match="unsupported elif"):
        part_first_model(bad_elif, "inlist_header")


def test_single_stage_plan_provenance_and_validation(
    tmp_path: pathlib.Path,
) -> None:
    """``single_stage`` emits ``--stage-inlist``, ``STAGE=1``, and metadata."""
    recipe = tmp_path / "single.toml"
    recipe.write_text(
        'schema = "spyres-capture-targets/1"\n'
        "[[targets]]\n"
        'name = "p4"\nsuite = "star"\ncase = "chain"\npart = 4\n'
        'part_inlist = "inlist_p4_header"\nnvar = 27\n'
        "single_stage = true\n"
        '[[targets.windows]]\nlabel = "start"\nmodels = "1217-1218"\n'
    )
    target = load_recipe(recipe)["p4"]
    assert target.single_stage is True
    assert target.full_stages is False
    win = target.window("start")
    run = plan_run(target, win, tmp_path / "caps", ["spyres"])
    assert run.snapshot_dir == tmp_path / "caps" / "star" / "chain" / "p4_start"
    assert "--stage-inlist" in run.argv
    idx = run.argv.index("--stage-inlist")
    assert run.argv[idx + 1] == "inlist_p4_header"
    assert "--full-stages" not in run.argv
    assert run.env["SPYRES_STEPDUMP_STAGE"] == "1"

    bad = tmp_path / "both.toml"
    bad.write_text(
        recipe.read_text().replace(
            "single_stage = true",
            "full_stages = true\nsingle_stage = true",
        )
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        load_recipe(bad)

    # Synthetic multi-stage rn with MESA_SKIP_OPTIONAL cp mapping.
    case_dir = tmp_path / "star" / "test_suite" / "chain"
    case_dir.mkdir(parents=True)
    (case_dir / "rn").write_text(
        "#!/usr/bin/env bash\n"
        'if [ -n "$MESA_SKIP_OPTIONAL" ]; then\n'
        "  cp standard_after_he.mod after_he.mod\n"
        "else\n"
        "  do_one inlist_he_header after_he.mod\n"
        "  cp after_he.mod standard_after_he.mod\n"
        "fi\n"
        'if [ -n "$MESA_SKIP_OPTIONAL" ]; then\n'
        "  cp standard_after_c.mod after_c.mod\n"
        "else\n"
        "  do_one inlist_p4_header after_c.mod\n"
        "  cp after_c.mod standard_after_c.mod\n"
        "fi\n"
        "do_one inlist_cc_header final.mod\n"
    )
    (case_dir / "inlist_p4_header").write_text(
        "&star_job\n"
        "  load_saved_model = .true.\n"
        "  load_model_filename = 'after_he.mod'\n"
        "/\n"
    )
    (case_dir / "inlist_new_header").write_text(
        "&star_job\n  create_pre_main_sequence_model = .true.\n/\n"
    )
    (case_dir / "standard_after_he.mod").write_text("model_number 1216\n")
    assert part_first_model(case_dir, "inlist_p4_header") == 1217
    assert (
        resolve_start_model_file(case_dir, "inlist_p4_header")
        == "standard_after_he.mod"
    )
    assert resolve_start_model_file(case_dir, "inlist_new_header") is None

    sdir = run.snapshot_dir
    (sdir / "trace" / "LOGS").mkdir(parents=True)
    (sdir / "trace" / "LOGS" / "history.data").write_text(
        "1 2 3\nmodel_number star_age surf_avg_omega\n1217 2.0E+07 0.0E+00\n"
    )
    (sdir / "stepdump.raw.txt").write_text(
        "\n".join(SYN.dump_lines([1217, 1218])) + "\n"
    )
    out = assemble(
        sdir,
        target,
        win,
        engine={
            "name": "mesa-26.4.1",
            "version": "0.2.0",
            "version_line": "0.2.0",
            "commit": "test-engine-commit",
            "command": ["spyres"],
            "numerics_mode": "strict",
        },
        env=run.env,
        created_at="2026-12-26T00:00:00.000000Z",
        mesa_dir=tmp_path,
    )
    assert out.ok
    doc = mf.read_manifest(sdir)
    assert doc["case"]["single_stage"] is True
    assert doc["case"]["start_model_source"] == "shipped"
    assert doc["case"]["start_model_file"] == "standard_after_he.mod"
    assert doc["case"]["part_first_model"] == 1217

    mpath = sdir / mf.MANIFEST_NAME
    orig = mpath.read_text(encoding="utf-8")
    for bad_old, bad_new in (
        ('start_model_source = "shipped"', 'start_model_source = "other"'),
        ('start_model_file = "standard_after_he.mod"', "start_model_file = 12"),
        ("single_stage = true", 'single_stage = "yes"'),
    ):
        mpath.write_text(orig.replace(bad_old, bad_new), encoding="utf-8")
        with pytest.raises(ValueError):
            mf.read_manifest(sdir)
    mpath.write_text(orig, encoding="utf-8")
    assert mf.verify(sdir) == []


def test_capture_refuses_empty_or_whitespace_engine_commit(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``build_manifest``, ``execute``, and ``cli.main`` refuse blank commit."""
    dump = tmp_path / "stepdump.txt"
    dump.write_text("\n".join(SYN.dump_lines([7])) + "\n", encoding="ascii")
    summary = scan(dump)
    for bad_commit in ("", "   "):
        with pytest.raises(ValueError, match=r"engine\.commit"):
            mf.build_manifest(
                created_at="2026-12-26T00:00:00.000000Z",
                engine={
                    "name": "mesa-26.4.1",
                    "version": "0.2.0",
                    "version_line": "0.2.0",
                    "commit": bad_commit,
                    "command": ["spyres"],
                    "numerics_mode": "strict",
                },
                case={
                    "suite": "star",
                    "case": "c",
                    "part": 1,
                    "part_inlist": "inlist",
                    "skip_optional": True,
                    "op_split_burn": False,
                    "rotation": False,
                },
                request={"window": "start"},
                summary=summary,
                files=(),
                ages_yr={},
                gaps=(),
                seconds_per_year=SECONDS_PER_YEAR,
                stepdump_path="stepdump.txt",
                op_split_burn=False,
            )

    w = Window(label="start", models=(7,))
    run = plan_run(_target(windows=(w,)), w, tmp_path / "caps", ["spyres"])
    for bad_commit in ("", "   "):
        with pytest.raises(ValueError, match=r"engine\.commit"):
            execute(
                run,
                engine={
                    "name": "mesa-26.4.1",
                    "version": "0.2.0",
                    "version_line": "0.2.0",
                    "commit": bad_commit,
                    "command": ["spyres"],
                    "numerics_mode": "strict",
                },
            )

    recipe = tmp_path / "r.toml"
    recipe.write_text(
        'schema = "spyres-capture-targets/1"\n'
        "[[targets]]\n"
        'name = "syn"\nsuite = "star"\ncase = "syn_case"\npart = 1\n'
        'part_inlist = "inlist_syn_header"\nnvar = 7\n'
        "[[targets.windows]]\n"
        'label = "steps"\nmodels = "4-5"\n'
    )
    engine = f"{shlex.quote(sys.executable)} " + shlex.quote(
        str(FIXTURES / "fake_engine.py")
    )
    monkeypatch.delenv(cli.COMMIT_ENV, raising=False)
    for extra in ([], ["--engine-commit", "   "]):
        with pytest.raises(ValueError, match="engine commit is required"):
            cli.main(
                [
                    "run",
                    "--recipe",
                    str(recipe),
                    "--engine-cmd",
                    engine,
                    "--capture-dir",
                    str(tmp_path / "cli_caps"),
                    *extra,
                ]
            )


def test_capture_records_engine_and_capture_commit_round_trip(
    tmp_path: pathlib.Path,
) -> None:
    """Non-empty ``commit`` and ``capture_commit`` round-trip and verify."""
    recipe = tmp_path / "r.toml"
    recipe.write_text(
        'schema = "spyres-capture-targets/1"\n'
        "[[targets]]\n"
        'name = "syn"\nsuite = "star"\ncase = "syn_case"\npart = 1\n'
        'part_inlist = "inlist_syn_header"\nnvar = 7\n'
        "[[targets.windows]]\n"
        'label = "steps"\nmodels = "4-5"\n'
    )
    engine = f"{shlex.quote(sys.executable)} " + shlex.quote(
        str(FIXTURES / "fake_engine.py")
    )
    root = tmp_path / "caps"
    eng_sha = "1111111111111111111111111111111111111111"
    cap_sha = "2222222222222222222222222222222222222222"
    rc = cli.main(
        [
            "run",
            "--recipe",
            str(recipe),
            "--engine-cmd",
            engine,
            "--capture-dir",
            str(root),
            "--engine-commit",
            eng_sha,
            "--capture-commit",
            cap_sha,
        ]
    )
    assert rc == 0
    snap = root / "star" / "syn_case" / "p1_steps"
    assert mf.verify(snap) == []
    doc = mf.read_manifest(snap)
    assert doc["engine"]["commit"] == eng_sha
    assert doc["engine"]["capture_commit"] == cap_sha


def test_case_rotation_is_derived_from_captured_state(
    tmp_path: pathlib.Path,
) -> None:
    """``derive_rotation`` checks run_record, surf_avg_omega, and NAMES."""
    eng = {
        "name": "mesa-26.4.1",
        "version": "0.2.0",
        "version_line": "0.2.0",
        "commit": "test-engine-commit",
        "command": ["spyres"],
        "numerics_mode": "strict",
    }
    w = Window(label="start", models=(7,))

    def _setup(
        name: str,
        lines: list[str],
        hist_text: str,
        run_record: dict[str, object] | None = None,
    ) -> pathlib.Path:
        sdir = tmp_path / name
        (sdir / "trace" / "LOGS").mkdir(parents=True)
        (sdir / "trace" / "LOGS" / "history.data").write_text(hist_text)
        (sdir / "stepdump.raw.txt").write_text("\n".join(lines) + "\n")
        if run_record is not None:
            (sdir / "trace" / "run_record.json").write_text(
                json.dumps(run_record)
            )
        return sdir

    # 1. Non-rotating with species 'prot' + surf_avg_omega=0 -> False.
    lines_prot = [
        line.replace("h1 he4", "h1 prot") if line.startswith("NAMES ") else line
        for line in SYN.dump_lines([7])
    ]
    hist_zero = (
        "1 2 3\nmodel_number star_age surf_avg_omega\n7 1.0E+01 0.0D+00\n"
    )
    s_nonrot = _setup("nonrot", lines_prot, hist_zero)
    assert has_rotation_state(scan(s_nonrot / "stepdump.raw.txt")) is False
    assert (
        derive_rotation(
            s_nonrot,
            scan(s_nonrot / "stepdump.raw.txt"),
            [s_nonrot / "trace" / "LOGS" / "history.data"],
            [7],
        )[0]
        is False
    )
    with pytest.raises(
        ValueError, match=r"recipe rotation=True.*derived rotation=False"
    ):
        assemble(
            s_nonrot,
            _target(rotation=True, windows=(w,)),
            w,
            engine=eng,
            env={},
            created_at="2026-12-26T00:00:00.000000Z",
        )
    out = assemble(
        s_nonrot,
        _target(rotation=False, windows=(w,)),
        w,
        engine=eng,
        env={},
        created_at="2026-12-26T00:00:00.000000Z",
    )
    assert out.ok
    assert mf.read_manifest(s_nonrot)["case"]["rotation"] is False

    # 2. Rotating via run_record controls.rotation_flag=True with omega=0 and
    #    NO rotation field in NAMES (exact 20M_z2m2_high_rotation scenario).
    rr_rot: dict[str, object] = {
        "provenance": {
            "controls.rotation_flag": {
                "effective_value": True,
                "history": [{"model_number": 7, "value": True}],
            }
        }
    }
    s_rr = _setup("rr_rot", SYN.dump_lines([7]), hist_zero, rr_rot)
    with pytest.raises(
        ValueError, match=r"recipe rotation=False.*derived rotation=True"
    ):
        assemble(
            s_rr,
            _target(rotation=False, windows=(w,)),
            w,
            engine=eng,
            env={},
            created_at="2026-12-26T00:00:00.000000Z",
        )
    out_rr = assemble(
        s_rr,
        _target(rotation=True, windows=(w,)),
        w,
        engine=eng,
        env={},
        created_at="2026-12-26T00:00:00.000000Z",
    )
    assert out_rr.ok
    assert mf.read_manifest(s_rr)["case"]["rotation"] is True

    # 3. Rotating via nonzero surf_avg_omega with NO rotation field in NAMES.
    hist_nz = (
        "1 2 3\nmodel_number star_age surf_avg_omega\n"
        "7 1.0E+01 0.0D+00\n7 1.0E+01 2.5D-05\n"
    )
    s_om = _setup("om_nz", SYN.dump_lines([7]), hist_nz)
    om_map = read_surf_avg_omega(s_om / "trace" / "LOGS" / "history.data")
    assert om_map == {7: 2.5e-5}
    assert (
        assemble(
            s_om,
            _target(rotation=True, windows=(w,)),
            w,
            engine=eng,
            env={},
            created_at="2026-12-26T00:00:00.000000Z",
        ).ok
        is True
    )
    assert mf.read_manifest(s_om)["case"]["rotation"] is True

    # 4. Missing surf_avg_omega column and no controls.rotation_flag -> error.
    s_miss = _setup(
        "miss_col",
        SYN.dump_lines([7]),
        "1 2\nmodel_number star_age\n7 1.0E+01\n",
    )
    assert (
        read_surf_avg_omega(s_miss / "trace" / "LOGS" / "history.data") is None
    )
    with pytest.raises(
        ValueError,
        match=r"recipe rotation=False.*cannot tell.*surf_avg_omega column",
    ):
        assemble(
            s_miss,
            _target(rotation=False, windows=(w,)),
            w,
            engine=eng,
            env={},
            created_at="2026-12-26T00:00:00.000000Z",
        )

    # 5. Non-finite surf_avg_omega raises ValueError.
    bad_hist = tmp_path / "bad_omega.data"
    bad_hist.write_text(
        "1 2 3\nmodel_number star_age surf_avg_omega\n7 1.0E+01 NaN\n"
    )
    with pytest.raises(ValueError, match="non-finite"):
        read_surf_avg_omega(bad_hist)

    # 6. Rotating capture via exact NAMES token (omega / j_rot / w_div_wc).
    for tok in ("omega", "j_rot", "w_div_wc"):
        lines_rot = [
            line.replace(" v ", f" {tok} ")
            if line.startswith("NAMES ")
            else line
            for line in SYN.dump_lines([7])
        ]
        sdir_r = _setup(f"rot_{tok}", lines_rot, hist_zero)
        assert has_rotation_state(scan(sdir_r / "stepdump.raw.txt")) is True
        with pytest.raises(
            ValueError, match=r"recipe rotation=False.*derived rotation=True"
        ):
            assemble(
                sdir_r,
                _target(rotation=False, windows=(w,)),
                w,
                engine=eng,
                env={},
                created_at="2026-12-26T00:00:00.000000Z",
            )
        assert (
            assemble(
                sdir_r,
                _target(rotation=True, windows=(w,)),
                w,
                engine=eng,
                env={},
                created_at="2026-12-26T00:00:00.000000Z",
            ).ok
            is True
        )
        assert mf.read_manifest(sdir_r)["case"]["rotation"] is True


def test_hydro_only_relax_equ_scans_manifest_and_rejects_bad_widths(
    tmp_path: pathlib.Path,
) -> None:
    """Option 2 accepts ``nvar_hydro`` EQU consistently and rejects others."""
    nvh, sp = 5, 22
    nvar = nvh + sp
    vnames = " ".join(f"v{i}" for i in range(nvar))
    enames = " ".join(f"e{i}" for i in range(nvar))
    dt = "3FF0000000000000"
    z0 = "0000000000000000"

    def _vals(k: int) -> str:
        return " ".join([dt] * k)

    def _build(
        *,
        m1_equ: int = nvar,
        m2_equ: int = nvh,
        m2_z2_equ: int = nvh,
        m1_state: int = nvar,
        m1_aux: int = 10,
        m1_dm: int = 1,
    ) -> str:
        return (
            "RUN\n"
            f"NAMES 1 {nvar} {nvh} {sp} 2 {vnames}\n"
            f"EQNAMES 1 {nvar} {enames}\n"
            f"CALL 1 1 {dt} {z0} {z0} 0 0\n"
            f"STATE 1 1 1 {_vals(m1_state)}\n"
            f"DM 1 1 1 {_vals(m1_dm)}\n"
            f"AUX 1 1 1 {_vals(m1_aux)}\n"
            f"EQU 1 1 1 {_vals(m1_equ)}\n"
            f"CALL 1 2 {dt} {z0} {z0} 0 0\n"
            f"STATE 1 2 1 {_vals(nvar)}\n"
            f"DM 1 2 1 {z0}\n"
            f"AUX 1 2 1 {_vals(10)}\n"
            f"EQU 1 2 1 {_vals(m2_equ)}\n"
            f"STATE 1 2 2 {_vals(nvar)}\n"
            f"DM 1 2 2 {z0}\n"
            f"AUX 1 2 2 {_vals(10)}\n"
            f"EQU 1 2 2 {_vals(m2_z2_equ)}\n"
            "DONE\n"
        )

    dump = tmp_path / "rot.txt"
    dump.write_text(_build(), encoding="ascii")
    s = scan(dump)
    assert s.calls[0].hydro_only is False
    assert s.calls[0].equ_width == nvar
    assert s.calls[1].hydro_only is True
    assert s.calls[1].equ_width == nvh
    assert s.calls[1].has_zones() is True

    doc = mf.build_manifest(
        created_at="2026-12-26T00:00:00.000000Z",
        engine={
            "name": "mesa-26.4.1",
            "version": "0.2.0",
            "version_line": "0.2.0",
            "commit": "test-engine-commit",
            "command": ["spyres"],
            "numerics_mode": "strict",
        },
        case={
            "suite": "star",
            "case": "20M_z2m2_high_rotation",
            "part": 1,
            "part_inlist": "inlist_to_end_core_he_burn_header",
            "skip_optional": True,
            "op_split_burn": False,
            "rotation": True,
        },
        request={"window": "start"},
        summary=s,
        files=(
            mf.FileEntry(
                path="stepdump.txt",
                role="stepdump",
                facility="stepdump",
                sha256="0" * 64,
                bytes=dump.stat().st_size,
            ),
        ),
        ages_yr={},
        gaps=(),
        seconds_per_year=SECONDS_PER_YEAR,
        stepdump_path="stepdump.txt",
        op_split_burn=False,
    )
    assert "hydro_only" not in doc["snapshots"][0]
    assert doc["snapshots"][1]["hydro_only"] is True
    snap = tmp_path / "snap"
    snap.mkdir()
    mpath = snap / mf.MANIFEST_NAME
    text = mf.dumps(doc)
    mpath.write_text(text, encoding="utf-8")
    assert mf.read_manifest(snap)["snapshots"][1]["hydro_only"] is True
    mpath.write_text(
        text.replace("hydro_only = true", 'hydro_only = "yes"'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="hydro_only"):
        mf.read_manifest(snap)

    for kw, match in (
        ({"m2_equ": 4, "m2_z2_equ": 4}, "EQU"),
        ({"m2_equ": 6, "m2_z2_equ": 6}, "EQU"),
        ({"m2_equ": 26, "m2_z2_equ": 26}, "EQU"),
        ({"m2_equ": nvh, "m2_z2_equ": nvar}, "EQU"),
        ({"m2_equ": nvar, "m2_z2_equ": nvh}, "EQU"),
        ({"m1_state": nvar - 1}, "STATE"),
        ({"m1_aux": 9}, "AUX"),
        ({"m1_dm": 2}, "DM"),
    ):
        bad = tmp_path / "bad.txt"
        bad.write_text(_build(**kw), encoding="ascii")
        with pytest.raises(ValueError, match=match):
            scan(bad)


def test_state_point_step_start_bundling_and_20m_part7_states(
    tmp_path: pathlib.Path,
) -> None:
    """``state_point`` and ``[step_start]`` bundle, verify, and validate."""
    targets = load_recipe(RECIPE)
    p7 = targets["20M-part7"]
    assert p7.rotation is False
    w_states = p7.window("states")
    assert w_states.models == tuple(range(2099, 2111))
    assert w_states.status == "ready"

    case_dir = tmp_path / "star" / "test_suite" / "chain_ss"
    case_dir.mkdir(parents=True)
    (case_dir / "rn").write_text(
        "#!/usr/bin/env bash\n"
        'if [ -n "$MESA_SKIP_OPTIONAL" ]; then\n'
        "  cp standard_lgTmax.mod lgTmax.mod\n"
        "else\n"
        "  do_one inlist_prev lgTmax.mod\n"
        "  cp lgTmax.mod standard_lgTmax.mod\n"
        "fi\n"
        "do_one inlist_to_cc_header final.mod\n"
    )
    (case_dir / "inlist_to_cc_header").write_text(
        "&star_job\n"
        "  load_saved_model = .true.\n"
        "  load_model_filename = 'lgTmax.mod'\n"
        "/\n"
    )
    mod_path = case_dir / "standard_lgTmax.mod"
    mod_path.write_text("! synthetic\nmodel_number 2098\n")

    eng = {
        "name": "mesa-26.4.1",
        "version": "0.2.0",
        "version_line": "0.2.0",
        "commit": "test-engine-commit",
        "command": ["spyres"],
        "numerics_mode": "strict",
    }
    target = _target(
        case="chain_ss",
        part=1,
        part_inlist="inlist_to_cc_header",
        windows=(
            Window(label="start", models=(2099, 2100)),
            Window(label="late", models=(2110, 2111)),
        ),
    )

    # Start window bundles step_start/standard_lgTmax.mod and verifies SHA-256.
    s_start = tmp_path / "snap_start"
    (s_start / "trace" / "LOGS").mkdir(parents=True)
    (s_start / "trace" / "LOGS" / "history.data").write_text(
        "1 2 3\nmodel_number star_age surf_avg_omega\n2099 1.0E+01 0.0E+00\n"
    )
    (s_start / "stepdump.raw.txt").write_text(
        "\n".join(SYN.dump_lines([2099, 2100])) + "\n"
    )
    out = assemble(
        s_start,
        target,
        target.window("start"),
        engine=eng,
        env={},
        created_at="2026-12-26T00:00:00.000000Z",
        mesa_dir=tmp_path,
    )
    assert out.ok
    doc = mf.read_manifest(s_start)
    assert all(
        s["state_point"] == "first_solver_call" for s in doc["snapshots"]
    )
    ss = doc["step_start"]
    assert ss == {
        "state_point": "step_start",
        "model": 2099,
        "path": "step_start/standard_lgTmax.mod",
        "source_file": "standard_lgTmax.mod",
    }
    bundled = s_start / ss["path"]
    assert bundled.read_text() == mod_path.read_text()
    assert mf.verify(s_start) == []

    # Tampering with the bundled start model fails hash verification.
    orig_bytes = bundled.read_bytes()
    bundled.write_bytes(orig_bytes + b"! tampered\n")
    problems = mf.verify(s_start)
    assert (
        len(problems) == 1 and "step_start/standard_lgTmax.mod" in problems[0]
    )
    bundled.write_bytes(orig_bytes)

    # Invalid state_point fails read_manifest validation.
    mpath = s_start / mf.MANIFEST_NAME
    mtext = mpath.read_text(encoding="utf-8")
    mpath.write_text(
        mtext.replace(
            'state_point = "first_solver_call"',
            'state_point = "bogus_point"',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="state_point"):
        mf.read_manifest(s_start)
    mpath.write_text(mtext, encoding="utf-8")

    # Late window (first != part_first_model) omits [step_start].
    s_late = tmp_path / "snap_late"
    (s_late / "trace" / "LOGS").mkdir(parents=True)
    (s_late / "trace" / "LOGS" / "history.data").write_text(
        "1 2 3\nmodel_number star_age surf_avg_omega\n2110 1.0E+01 0.0E+00\n"
    )
    (s_late / "stepdump.raw.txt").write_text(
        "\n".join(SYN.dump_lines([2110, 2111])) + "\n"
    )
    out_late = assemble(
        s_late,
        target,
        target.window("late"),
        engine=eng,
        env={},
        created_at="2026-12-26T00:00:00.000000Z",
        mesa_dir=tmp_path,
    )
    assert out_late.ok
    assert "step_start" not in mf.read_manifest(s_late)
    assert not (s_late / "step_start").exists()

    # Missing shipped .mod raises FileNotFoundError during start assembly.
    mod_path.unlink()
    s_miss = tmp_path / "snap_miss"
    (s_miss / "trace" / "LOGS").mkdir(parents=True)
    (s_miss / "trace" / "LOGS" / "history.data").write_text(
        "1 2 3\nmodel_number star_age surf_avg_omega\n2099 1.0E+01 0.0E+00\n"
    )
    (s_miss / "stepdump.raw.txt").write_text(
        "\n".join(SYN.dump_lines([2099, 2100])) + "\n"
    )
    with pytest.raises(FileNotFoundError):
        assemble(
            s_miss,
            target,
            target.window("start"),
            engine=eng,
            env={},
            created_at="2026-12-26T00:00:00.000000Z",
            mesa_dir=tmp_path,
        )


def test_step_start_missing_non_shipped_and_step_end(
    tmp_path: pathlib.Path,
) -> None:
    """Non-shipped ``step_start``, mutual exclusion, and ``step_end``."""
    case_dir = tmp_path / "star" / "test_suite" / "gen_ss"
    case_dir.mkdir(parents=True)
    (case_dir / "rn").write_text(
        "#!/usr/bin/env bash\n"
        "do_one inlist_prev gen.mod\n"
        "do_one inlist_main_header final.mod\n"
    )
    (case_dir / "inlist_main_header").write_text(
        "&star_job\n"
        "  load_saved_model = .true.\n"
        "  load_model_filename = 'gen.mod'\n"
        "/\n"
    )
    (case_dir / "gen.mod").write_text("! synthetic\nmodel_number 10\n")

    eng = {
        "name": "mesa-26.4.1",
        "version": "0.2.0",
        "version_line": "0.2.0",
        "commit": "test-engine-commit",
        "command": ["spyres"],
        "numerics_mode": "strict",
    }
    target = _target(
        case="gen_ss",
        part=2,
        part_inlist="inlist_main_header",
        windows=(Window(label="start", models=(11, 12)),),
        full_stages=True,
    )
    win = target.window("start")

    def _prep(name: str) -> pathlib.Path:
        sdir = tmp_path / name
        (sdir / "trace" / "LOGS").mkdir(parents=True)
        (sdir / "trace" / "LOGS" / "history.data").write_text(
            "1 2 3\nmodel_number star_age surf_avg_omega\n11 1.0E+01 0.0E+00\n"
        )
        (sdir / "stepdump.raw.txt").write_text(
            "\n".join(SYN.dump_lines([11, 12])) + "\n"
        )
        return sdir

    # 0 hits -> step_start_missing recorded and verified.
    s_zero = _prep("snap_zero")
    out_zero = assemble(
        s_zero,
        target,
        win,
        engine=eng,
        env={},
        created_at="2026-12-26T00:00:00.000000Z",
        mesa_dir=tmp_path,
    )
    assert out_zero.ok
    doc_zero = mf.read_manifest(s_zero)
    assert "step_start" not in doc_zero
    assert (
        doc_zero["step_start_missing"]
        == "non-shipped start model 'gen.mod' not found under trace/"
    )
    assert not (s_zero / "step_start").exists()
    assert mf.verify(s_zero) == []

    # 2 distinct hits -> step_start_missing recorded (never picks hits[0]).
    s_two = _prep("snap_two")
    for sub in ("run_a", "run_b"):
        p = s_two / "trace" / sub / "gen.mod"
        p.parent.mkdir(parents=True)
        p.write_text(f"! {sub}\nmodel_number 10\n")
    out_two = assemble(
        s_two,
        target,
        win,
        engine=eng,
        env={},
        created_at="2026-12-26T00:00:00.000000Z",
        mesa_dir=tmp_path,
    )
    assert out_two.ok
    doc_two = mf.read_manifest(s_two)
    assert "step_start" not in doc_two
    assert doc_two["step_start_missing"] == (
        "multiple candidate start models for 'gen.mod' under trace/: "
        "trace/run_a/gen.mod, trace/run_b/gen.mod"
    )
    assert not (s_two / "step_start").exists()
    assert mf.verify(s_two) == []

    # 1 hit -> [step_start] bundled and no step_start_missing.
    s_one = _prep("snap_one")
    hit = s_one / "trace" / "work" / "gen.mod"
    hit.parent.mkdir(parents=True)
    hit.write_text("! single\nmodel_number 10\n")
    out_one = assemble(
        s_one,
        target,
        win,
        engine=eng,
        env={},
        created_at="2026-12-26T00:00:00.000000Z",
        mesa_dir=tmp_path,
    )
    assert out_one.ok
    doc_one = mf.read_manifest(s_one)
    assert "step_start_missing" not in doc_one
    assert doc_one["step_start"] == {
        "state_point": "step_start",
        "model": 11,
        "path": "step_start/gen.mod",
        "source_file": "gen.mod",
    }
    assert (s_one / "step_start" / "gen.mod").read_text() == hit.read_text()
    assert mf.verify(s_one) == []

    # build_manifest rejects both step_start and step_start_missing.
    summary = scan(s_one / "stepdump.txt")
    with pytest.raises(ValueError, match="mutually exclusive"):
        mf.build_manifest(
            created_at="2026-12-26T00:00:00.000000Z",
            engine=eng,
            case=doc_one["case"],
            request=doc_one["request"],
            summary=summary,
            files=(),
            ages_yr={},
            gaps=(),
            seconds_per_year=SECONDS_PER_YEAR,
            stepdump_path="stepdump.txt",
            op_split_burn=False,
            step_start=doc_one["step_start"],
            step_start_missing="also missing",
        )

    # read_manifest rejects both step_start and step_start_missing.
    mpath = s_one / mf.MANIFEST_NAME
    orig = mpath.read_text(encoding="utf-8")
    mpath.write_text(
        orig.replace(
            'schema = "spyres-capture/1"\n',
            'schema = "spyres-capture/1"\nstep_start_missing = "conflict"\n',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="both step_start"):
        mf.read_manifest(s_one)

    # read_manifest rejects empty and whitespace step_start_missing.
    mpath_zero = s_zero / mf.MANIFEST_NAME
    orig_zero = mpath_zero.read_text(encoding="utf-8")
    for bad_val in ('""', '"   "'):
        mpath_zero.write_text(
            orig_zero.replace(
                f'step_start_missing = "{doc_zero["step_start_missing"]}"',
                f"step_start_missing = {bad_val}",
                1,
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="step_start_missing"):
            mf.read_manifest(s_zero)
    mpath_zero.write_text(orig_zero, encoding="utf-8")

    # read_manifest accepts state_point = "step_end".
    mpath.write_text(
        orig.replace(
            'state_point = "first_solver_call"',
            'state_point = "step_end"',
            1,
        ),
        encoding="utf-8",
    )
    doc_end = mf.read_manifest(s_one)
    assert doc_end["snapshots"][0]["state_point"] == "step_end"
    mpath.write_text(orig, encoding="utf-8")


def test_staged_profile_step_end_capture_and_validation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Staged ``profile_interval = 1`` capture, byte-identity, and recipe."""
    # Recipe parses 20M-part7:states-profiles without disturbing states.
    targets = load_recipe(RECIPE)
    p7 = targets["20M-part7"]
    w_states = p7.window("states")
    assert w_states.profiles is False
    w_prof = p7.window("states-profiles")
    assert w_prof.models == tuple(range(2099, 2111))
    assert w_prof.profiles is True
    assert w_prof.optional is True
    assert w_prof.status == "ready"
    assert w_prof.profile_columns == (
        "mlt_vc",
        "eps_mdot",
        "eps_grav_plus_eps_mdot",
        "ergs_error",
    )

    # Reject profile_columns without profiles = true, and empty column names.
    for extra in (
        'profile_columns = ["mlt_vc"]\n',
        'profiles = true\nprofile_columns = [""]\n',
    ):
        bad = tmp_path / "bad_prof.toml"
        bad.write_text(
            'schema = "spyres-capture-targets/1"\n'
            "[[targets]]\n"
            'name = "t"\nsuite = "star"\ncase = "c"\npart = 1\n'
            'part_inlist = "inlist"\nnvar = 7\n'
            "[[targets.windows]]\n"
            'label = "w"\nmodels = "4-5"\n' + extra
        )
        with pytest.raises(ValueError, match="profile_columns"):
            load_recipe(bad)

    # Build a synthetic MESA_DIR with header -> extra controls inlist + sibling.
    mesa_dir = tmp_path / "mesa"
    data_dir = mesa_dir / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "keep.txt").write_text("shared data\n")
    sibling = mesa_dir / "star" / "test_suite" / "other_case"
    sibling.mkdir(parents=True)
    case_dir = mesa_dir / "star" / "test_suite" / "prof_case"
    case_dir.mkdir(parents=True)
    orig_header = (
        "&controls\n"
        "  read_extra_controls_inlist(1) = .true.\n"
        "  extra_controls_inlist_name(1) = 'inlist_main'\n"
        "/\n"
    )
    orig_main = "&controls\n  profile_interval = 100\n/\n"
    orig_pcols = "! mlt_vc\nlogRho\nlogT\n"
    (case_dir / "inlist_header").write_text(orig_header)
    (case_dir / "inlist_main").write_text(orig_main)
    (case_dir / "profile_columns.list").write_text(orig_pcols)

    recipe = tmp_path / "prof.toml"
    recipe.write_text(
        'schema = "spyres-capture-targets/1"\n'
        "[[targets]]\n"
        'name = "p"\nsuite = "star"\ncase = "prof_case"\npart = 1\n'
        'part_inlist = "inlist_header"\nnvar = 7\n'
        "[[targets.windows]]\n"
        'label = "sp"\nmodels = "4-5"\n'
        "profiles = true\n"
        'profile_columns = ["mlt_vc", "eps_mdot", "logT"]\n'
    )
    target = load_recipe(recipe)["p"]
    win = target.window("sp")
    engine_cmd = [sys.executable, str(FIXTURES / "fake_engine.py")]
    eng = {
        "name": "mesa-26.4.1",
        "version": "0.2.0",
        "version_line": "0.2.0",
        "commit": "test-engine-commit",
        "command": engine_cmd,
        "numerics_mode": "strict",
    }

    # Byte-identical run passes, leaves mesa_dir untouched, verifies manifest.
    run_ok = plan_run(
        target,
        win,
        tmp_path / "caps_ok",
        engine_cmd,
        mesa_dir=str(mesa_dir),
    )
    out = execute(run_ok, engine=eng)
    assert out.ok
    assert (case_dir / "inlist_header").read_text() == orig_header
    assert (case_dir / "inlist_main").read_text() == orig_main
    assert (case_dir / "profile_columns.list").read_text() == orig_pcols
    doc = mf.read_manifest(out.snapshot_dir)
    se = doc["step_end"]
    assert se["state_point"] == "step_end"
    assert se["source"] == "profile"
    assert se["float_format"] == mf.PROFILE_FLOAT_FORMAT
    assert se["significant_digits"] == 17
    assert se["history_byte_identical"] is True
    assert se["history_sha256"] == se["baseline_history_sha256"]
    assert se["precision_note"] == mf.PROFILE_PRECISION_NOTE
    assert se["files"] == [
        "trace/LOGS/profile1.data",
        "trace/LOGS/profiles.index",
    ]
    prof_entries = [f for f in doc["files"] if f["role"] == "profile"]
    assert len(prof_entries) == 2
    assert all(f["facility"] == "profile" for f in prof_entries)
    assert mf.verify(out.snapshot_dir) == []

    # Invalid [step_end] fields are rejected by read_manifest.
    mpath = out.snapshot_dir / mf.MANIFEST_NAME
    orig_m = mpath.read_text(encoding="utf-8")
    bad_sha = "f" * 64
    for old, new, pat in (
        (
            "history_byte_identical = true",
            "history_byte_identical = false",
            "history_byte_identical",
        ),
        (
            f'baseline_history_sha256 = "{se["baseline_history_sha256"]}"',
            f'baseline_history_sha256 = "{bad_sha}"',
            "baseline_history_sha256",
        ),
        (
            f'precision_note = "{se["precision_note"]}"',
            'precision_note = ""',
            "precision_note",
        ),
    ):
        mpath.write_text(orig_m.replace(old, new, 1), encoding="utf-8")
        with pytest.raises(ValueError, match=pat):
            mf.read_manifest(out.snapshot_dir)
    mpath.write_text(orig_m, encoding="utf-8")

    # Staged-copy mutation check: verify active overrides + appended columns.
    from spyres.lab.capture.runner import _stage_profile_mesa_dir

    stage = tmp_path / "stage_check"
    dst_case = _stage_profile_mesa_dir(mesa_dir, target, win, stage)
    assert (stage / "data").is_symlink()
    assert (stage / "star" / "test_suite" / "other_case").is_symlink()
    assert not (dst_case / "inlist_main").is_symlink()
    staged_main = (dst_case / "inlist_main").read_text()
    assert "write_profiles_flag = .true." in staged_main
    assert "profile_interval = 1" in staged_main
    assert "max_num_profile_models = 400000" in staged_main
    staged_cols = (dst_case / "profile_columns.list").read_text().splitlines()
    assert staged_cols.count("logT") == 1
    assert "mlt_vc" in staged_cols
    assert "eps_mdot" in staged_cols

    # Mutated history.data fails closed naming both SHA-256 digests.
    monkeypatch.setenv("SPYRES_FAKE_PROFILE_MUTATES_HISTORY", "1")
    run_bad = plan_run(
        target,
        win,
        tmp_path / "caps_bad",
        engine_cmd,
        mesa_dir=str(mesa_dir),
    )
    pat_both = (
        r"history_sha256=[0-9a-f]{64}.*baseline_history_sha256=[0-9a-f]{64}"
    )
    with pytest.raises(ValueError, match=pat_both):
        execute(run_bad, engine=eng)


def test_profile_columns_match_frozen_columns_rs() -> None:
    """Every recipe ``profile_columns`` entry is in frozen ``columns.rs``."""
    cols_rs = (
        REPO
        / "crates"
        / "spyres-star"
        / "src"
        / "io"
        / "profile"
        / "columns.rs"
    )
    text = cols_rs.read_text(encoding="utf-8")
    m = re.search(
        r"const SUPPORTED_PROFILE_SCALARS:\s*&\[&str\]\s*=\s*&\[(.*?)\];",
        text,
        re.DOTALL,
    )
    assert m is not None, "SUPPORTED_PROFILE_SCALARS not found in columns.rs"
    valid = {name.lower() for name in re.findall(r'"([^"]+)"', m.group(1))}
    assert len(valid) > 100
    assert "mlt_vc" in valid
    assert "total_energy_start" not in valid

    targets = load_recipe(RECIPE)
    checked = 0
    for target in targets.values():
        for window in target.windows:
            for col in window.profile_columns:
                checked += 1
                assert col.lower() in valid, (
                    f"{target.name}:{window.label}: unknown profile column "
                    f"{col!r} (not in SUPPORTED_PROFILE_SCALARS)"
                )
    assert checked >= 8

    p6 = targets["12M-part6"]
    assert p6.rotation is False
    w_p6 = p6.window("states-profiles")
    assert w_p6.models == tuple(range(2592, 2604))
    assert w_p6.profiles is True
    assert w_p6.optional is True
    assert w_p6.status == "ready"
    assert w_p6.profile_columns == (
        "mlt_vc",
        "eps_mdot",
        "eps_grav_plus_eps_mdot",
        "ergs_error",
    )


def test_profile_run_nonzero_exit_includes_log_tail(
    tmp_path: pathlib.Path,
) -> None:
    """Profiled run exiting non-zero raises with exit code and log tail."""
    mesa_dir = tmp_path / "mesa"
    case_dir = mesa_dir / "star" / "test_suite" / "fail_case"
    case_dir.mkdir(parents=True)
    (case_dir / "inlist_header").write_text(
        "&controls\n  profile_interval = 100\n/\n"
    )
    (case_dir / "profile_columns.list").write_text("logRho\nlogT\n")

    fake = tmp_path / "fail_engine.py"
    fake.write_text(
        "import os, pathlib, re, sys\n"
        f"sys.path.insert(0, {str(FIXTURES)!r})\n"
        "import synthetic\n"
        "argv = sys.argv[1:]\n"
        "out = pathlib.Path(argv[argv.index('--out') + 1])\n"
        "first = int(os.environ['SPYRES_STEPDUMP_FIRST'])\n"
        "steps = int(os.environ['SPYRES_STEPDUMP_STEPS'])\n"
        "models = list(range(first, first + steps))\n"
        "with open(os.environ['SPYRES_STEPDUMP'], 'a') as fh:\n"
        "    fh.write('\\n'.join(synthetic.dump_lines(models)) + '\\n')\n"
        "(out / 'LOGS').mkdir(parents=True, exist_ok=True)\n"
        "mdir = pathlib.Path(argv[argv.index('--mesa-dir') + 1])\n"
        "inlist = (mdir / argv[1] / 'test_suite' / argv[2] / 'inlist_header')"
        ".read_text()\n"
        "if re.search(r'^\\s*profile_interval\\s*=\\s*1\\b', inlist, re.M):\n"
        "    print('FATAL: bad profile column bogus_col', file=sys.stderr)\n"
        "    sys.exit(1)\n"
        "(out / 'LOGS' / 'history.data').write_text(\n"
        "    synthetic.history_text(models[-1])\n"
        ")\n"
    )

    recipe = tmp_path / "r.toml"
    recipe.write_text(
        'schema = "spyres-capture-targets/1"\n'
        "[[targets]]\n"
        'name = "f"\nsuite = "star"\ncase = "fail_case"\npart = 1\n'
        'part_inlist = "inlist_header"\nnvar = 7\n'
        "[[targets.windows]]\n"
        'label = "sp"\nmodels = "4-5"\n'
        "profiles = true\n"
        'profile_columns = ["mlt_vc"]\n'
    )
    target = load_recipe(recipe)["f"]
    win = target.window("sp")
    engine_cmd = [sys.executable, str(fake)]
    eng = {
        "name": "mesa-26.4.1",
        "version": "0.2.0",
        "version_line": "0.2.0",
        "commit": "test-engine-commit",
        "command": engine_cmd,
        "numerics_mode": "strict",
    }
    run = plan_run(
        target,
        win,
        tmp_path / "caps",
        engine_cmd,
        mesa_dir=str(mesa_dir),
    )
    with pytest.raises(ValueError) as exc_info:
        execute(run, engine=eng)
    msg = str(exc_info.value)
    assert "profile run exited 1" in msg
    assert "FATAL: bad profile column bogus_col" in msg


def test_profile_interval_keep_filtering_and_15m_core_edge(
    tmp_path: pathlib.Path,
) -> None:
    """``profile_interval``, ``keep`` pruning, and ``1.5M`` core-edge."""
    # 1. Recipe validates 1.5M:core-edge-profiles.
    targets = load_recipe(RECIPE)
    t15 = targets["1.5M"]
    assert t15.case == "1.5M_with_diffusion"
    w_ce = t15.window("core-edge-profiles")
    assert w_ce.first == 73
    assert w_ce.last == 376
    assert len(w_ce.keep) == 21
    assert w_ce.profile_interval == 5
    assert w_ce.profiles is True
    assert w_ce.optional is True
    assert w_ce.status == "ready"
    assert w_ce.profile_columns == (
        "mixing_type",
        "mlt_mixing_type",
        "gradL",
        "gradL_composition_term",
    )

    # 2. Invalid profile_interval values fail closed.
    for extra in (
        "profiles = true\nprofile_interval = 0\n",
        "profiles = true\nprofile_interval = -2\n",
        "profile_interval = 5\n",
    ):
        bad = tmp_path / "bad_pi.toml"
        bad.write_text(
            'schema = "spyres-capture-targets/1"\n'
            "[[targets]]\n"
            'name = "t"\nsuite = "star"\ncase = "c"\npart = 1\n'
            'part_inlist = "inlist"\nnvar = 7\n'
            "[[targets.windows]]\n"
            'label = "w"\nmodels = "1-5"\n' + extra
        )
        with pytest.raises(ValueError, match="profile_interval"):
            load_recipe(bad)

    # 3. Synthetic staged run with profile_interval = 5 and keep = "2,4".
    mesa_dir = tmp_path / "mesa"
    case_dir = mesa_dir / "star" / "test_suite" / "pi_case"
    case_dir.mkdir(parents=True)
    (case_dir / "inlist_header").write_text(
        "&controls\n  profile_interval = 100\n/\n"
    )
    (case_dir / "profile_columns.list").write_text("logRho\nlogT\n")

    fake = tmp_path / "pi_engine.py"
    fake.write_text(
        "import os, pathlib, re, sys\n"
        f"sys.path.insert(0, {str(FIXTURES)!r})\n"
        "import synthetic\n"
        "argv = sys.argv[1:]\n"
        "out = pathlib.Path(argv[argv.index('--out') + 1])\n"
        "first = int(os.environ['SPYRES_STEPDUMP_FIRST'])\n"
        "steps = int(os.environ['SPYRES_STEPDUMP_STEPS'])\n"
        "models = list(range(first, first + steps))\n"
        "with open(os.environ['SPYRES_STEPDUMP'], 'a') as fh:\n"
        "    fh.write('\\n'.join(synthetic.dump_lines(models)) + '\\n')\n"
        "logs = out / 'LOGS'\n"
        "logs.mkdir(parents=True, exist_ok=True)\n"
        "(logs / 'history.data').write_text(\n"
        "    synthetic.history_text(models[-1])\n"
        ")\n"
        "mdir = pathlib.Path(argv[argv.index('--mesa-dir') + 1])\n"
        "inlist = (mdir / argv[1] / 'test_suite' / argv[2] / 'inlist_header')"
        ".read_text()\n"
        "if re.search(r'^\\s*profile_interval\\s*=\\s*5\\b', inlist, re.M):\n"
        "    skip = os.environ.get('SPYRES_FAKE_SKIP_MODEL')\n"
        "    rows = [m for m in models if str(m) != skip]\n"
        "    hdr = (\n"
        "        f'{len(rows):12} models.    lines hold model number, '\n"
        "        'priority, and profile number.\\n'\n"
        "    )\n"
        "    body = ''.join(\n"
        "        f'{m:12}{1:12}{m:12}\\n' for m in rows\n"
        "    )\n"
        "    (logs / 'profiles.index').write_text(hdr + body)\n"
        "    for m in rows:\n"
        "        (logs / f'profile{m}.data').write_text(\n"
        "            f'   1\\nmodel_number\\n{m}\\n'\n"
        "        )\n"
    )

    recipe = tmp_path / "pi.toml"
    recipe.write_text(
        'schema = "spyres-capture-targets/1"\n'
        "[[targets]]\n"
        'name = "pi"\nsuite = "star"\ncase = "pi_case"\npart = 1\n'
        'part_inlist = "inlist_header"\nnvar = 7\n'
        "[[targets.windows]]\n"
        'label = "kp"\nmodels = "1-5"\nkeep = "2,4"\n'
        "profiles = true\nprofile_interval = 5\n"
    )
    target = load_recipe(recipe)["pi"]
    win = target.window("kp")

    from spyres.lab.capture.runner import _stage_profile_mesa_dir

    stage = tmp_path / "stage_pi"
    dst_case = _stage_profile_mesa_dir(mesa_dir, target, win, stage)
    assert "profile_interval = 5" in (dst_case / "inlist_header").read_text()
    assert (
        "write_profiles_flag = .true."
        in (dst_case / "inlist_header").read_text()
    )

    engine_cmd = [sys.executable, str(fake)]
    eng = {
        "name": "mesa-26.4.1",
        "version": "0.2.0",
        "version_line": "0.2.0",
        "commit": "test-engine-commit",
        "command": engine_cmd,
        "numerics_mode": "strict",
    }
    run_ok = plan_run(
        target,
        win,
        tmp_path / "caps_ok",
        engine_cmd,
        mesa_dir=str(mesa_dir),
    )
    out = execute(run_ok, engine=eng)
    assert out.ok
    assert mf.verify(out.snapshot_dir) == []
    logs_dir = out.snapshot_dir / "trace" / "LOGS"
    remaining = sorted(p.name for p in logs_dir.glob("profile*.data"))
    assert remaining == ["profile2.data", "profile4.data"]
    idx_lines = (logs_dir / "profiles.index").read_text().splitlines()
    assert idx_lines[0].startswith("           2 models.")
    assert [int(ln.split()[0]) for ln in idx_lines[1:]] == [2, 4]
    se = mf.read_manifest(out.snapshot_dir)["step_end"]
    assert se["files"] == [
        "trace/LOGS/profile2.data",
        "trace/LOGS/profile4.data",
        "trace/LOGS/profiles.index",
    ]

    # 4. Missing kept model in profiles.index fails closed naming the model.
    run_miss = plan_run(
        target,
        win,
        tmp_path / "caps_miss",
        engine_cmd,
        mesa_dir=str(mesa_dir),
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SPYRES_FAKE_SKIP_MODEL", "4")
        with pytest.raises(ValueError, match=r"missing profiles.*\[4\]"):
            execute(run_miss, engine=eng)

    # 5. Single kept model updates header noun to singular 'model.'.
    from spyres.lab.capture.runner import _rewrite_profiles_index_header

    hdr_in = (
        "           5 models.    lines hold model number, "
        "priority, and profile number."
    )
    hdr_one = _rewrite_profiles_index_header(hdr_in, 1)
    assert hdr_one.startswith("           1 model.    ")
    hdr_two = _rewrite_profiles_index_header(hdr_one, 2)
    assert hdr_two.startswith("           2 models.    ")


def test_real_engine_profile_capture_one_model(
    tmp_path: pathlib.Path,
) -> None:
    """Real-engine 1-model profile capture writes ``step_end`` files."""
    env_cmd = os.environ.get("SPYRES_LAB_ENGINE_CMD", "").strip()
    if env_cmd:
        engine_cmd = shlex.split(env_cmd)
    elif (found := shutil.which("spyres")) is not None:
        engine_cmd = [found]
    elif importlib.util.find_spec("spyres._rust") is not None:
        engine_cmd = [
            sys.executable,
            "-c",
            "import sys; from spyres.cli import main; sys.exit(main())",
        ]
    else:
        pytest.skip("real spyres engine unavailable")

    mesa_env = os.environ.get("MESA_DIR", "").strip()
    mesa_dir = (
        pathlib.Path(mesa_env)
        if mesa_env
        else pathlib.Path.home() / ".cache" / "spyres" / "mesa_test_inputs"
    )
    if not (mesa_dir / "star" / "test_suite" / "1.5M_with_diffusion").is_dir():
        pytest.skip("MESA test inputs unavailable")

    target = Target(
        name="1.5M",
        suite="star",
        case="1.5M_with_diffusion",
        part=1,
        part_inlist="inlist_1.5M_with_diffusion_header",
        nvar=12,
        op_split_burn=False,
        rotation=False,
        consumers=(),
        windows=(
            Window(
                label="p1",
                models=(1,),
                profiles=True,
                profile_columns=("mlt_vc", "eps_mdot"),
            ),
        ),
    )
    win = target.window("p1")
    run = plan_run(
        target,
        win,
        tmp_path / "caps",
        engine_cmd,
        mesa_dir=str(mesa_dir),
    )
    out = execute(
        run,
        engine={
            "name": "mesa-26.4.1",
            "version": "0.2.0",
            "version_line": "0.2.0",
            "commit": "local-real-engine-test",
            "command": engine_cmd,
            "numerics_mode": "strict",
        },
    )
    assert out.ok
    assert mf.verify(out.snapshot_dir) == []
    doc = mf.read_manifest(out.snapshot_dir)
    se = doc["step_end"]
    assert se["history_byte_identical"] is True
    assert "trace/LOGS/profiles.index" in se["files"]
    prof_files = [
        p
        for p in se["files"]
        if p.startswith("trace/LOGS/profile") and p.endswith(".data")
    ]
    assert len(prof_files) >= 1
    prof_text = (out.snapshot_dir / prof_files[0]).read_text(encoding="utf-8")
    assert "mlt_vc" in prof_text
    assert "eps_mdot" in prof_text


def test_c13_flash_profiles_defaults_fallback_and_derive_rotation(
    tmp_path: pathlib.Path,
) -> None:
    """Defaults ``profile_columns.list``, ``run_record`` rotation, and c13."""
    # (a) Defaults profile_columns.list fallback when case-local is missing.
    from spyres.lab.capture.runner import _stage_profile_mesa_dir

    mesa_dir = tmp_path / "mesa"
    case_dir = mesa_dir / "star" / "test_suite" / "no_pcol"
    case_dir.mkdir(parents=True)
    (case_dir / "inlist_header").write_text(
        "&controls\n  profile_interval = 50\n/\n"
    )
    target = _target(
        case="no_pcol",
        part_inlist="inlist_header",
        windows=(
            Window(
                label="fp",
                models=(1,),
                profiles=True,
                profile_columns=("mlt_vc", "gradL"),
            ),
        ),
    )
    win = target.window("fp")
    with pytest.raises(FileNotFoundError, match=r"profile_columns\.list"):
        _stage_profile_mesa_dir(mesa_dir, target, win, tmp_path / "stage_miss")

    defaults_dir = mesa_dir / "star" / "defaults"
    defaults_dir.mkdir(parents=True)
    orig_default = "zone\nmass\nlogT\n! mlt_vc\n!   gradL ! Ledoux\n"
    (defaults_dir / "profile_columns.list").write_text(orig_default)
    dst_case = _stage_profile_mesa_dir(
        mesa_dir, target, win, tmp_path / "stage_ok"
    )
    assert not (case_dir / "profile_columns.list").exists()
    assert (defaults_dir / "profile_columns.list").read_text() == orig_default
    staged_cols = [
        ln.split()[0]
        for ln in (dst_case / "profile_columns.list").read_text().splitlines()
        if ln.strip() and not ln.lstrip().startswith("!")
    ]
    assert staged_cols == ["zone", "mass", "logT", "mlt_vc", "gradL"]
    assert staged_cols.count("mlt_vc") == 1
    assert staged_cols.count("gradL") == 1

    # Re-read verification raises ValueError if a column fails to activate.
    t_bad = _target(
        case="no_pcol",
        part_inlist="inlist_header",
        windows=(
            Window(
                label="bad",
                models=(1,),
                profiles=True,
                profile_columns=("bad col",),
            ),
        ),
    )
    with pytest.raises(ValueError, match="bad col"):
        _stage_profile_mesa_dir(
            mesa_dir, t_bad, t_bad.window("bad"), tmp_path / "stage_bad"
        )

    # (b) derive_rotation with missing surf_avg_omega column.
    def _mk(
        name: str,
        lines: list[str],
        hist: str,
        rr: dict[str, object] | None,
    ) -> tuple[pathlib.Path, pathlib.Path]:
        sdir = tmp_path / name
        logs = sdir / "trace" / "LOGS"
        logs.mkdir(parents=True)
        hpath = logs / "history.data"
        hpath.write_text(hist)
        (sdir / "stepdump.txt").write_text("\n".join(lines) + "\n")
        if rr is not None:
            (sdir / "trace" / "run_record.json").write_text(json.dumps(rr))
        return sdir, hpath

    hist_no_om = "1 2\nmodel_number star_age\n7 1.0E+01\n"
    rr_false: dict[str, object] = {
        "provenance": {
            "controls.rotation_flag": {
                "effective_value": False,
                "history": [{"model_number": 7, "value": False}],
            }
        }
    }
    s1, h1 = _mk("rr_false", SYN.dump_lines([7]), hist_no_om, rr_false)
    val1, msg1 = derive_rotation(s1, scan(s1 / "stepdump.txt"), [h1], [7])
    assert val1 is False
    assert "rotation_flag=false" in msg1

    # Positive signal (NAMES rotation variable) wins even with rr=false.
    lines_rot = [
        ln.replace("h1 he4", "h1 omega") if ln.startswith("NAMES ") else ln
        for ln in SYN.dump_lines([7])
    ]
    s2, h2 = _mk("rr_false_pos", lines_rot, hist_no_om, rr_false)
    val2, _ = derive_rotation(s2, scan(s2 / "stepdump.txt"), [h2], [7])
    assert val2 is True

    # Missing run_record + missing surf_avg_omega still fails closed (None).
    s3, h3 = _mk("no_rr_no_om", SYN.dump_lines([7]), hist_no_om, None)
    val3, _ = derive_rotation(s3, scan(s3 / "stepdump.txt"), [h3], [7])
    assert val3 is None

    # Default-false spyres-run-record/1 provenance with no rotation controls.
    rr_default_load: dict[str, object] = {
        "schema": "spyres-run-record/1",
        "provenance": {
            "controls.__freeze_initial__": {"effective_value": "inlist"},
            "star_job.load_saved_model": {"effective_value": True},
        },
    }
    s4, h4 = _mk(
        "rr_def_load", SYN.dump_lines([7]), hist_no_om, rr_default_load
    )
    mod_nonrot = tmp_path / "nonrot.mod"
    mod_nonrot.write_text("36 -- model\n  lnd  lnT  lnR  L  dq  h1\n")
    assert (
        derive_rotation(
            s4,
            scan(s4 / "stepdump.txt"),
            [h4],
            [7],
            start_model_path=mod_nonrot,
        )[0]
        is False
    )
    # Missing start_model_path when load_saved_model=true -> None.
    assert derive_rotation(s4, scan(s4 / "stepdump.txt"), [h4], [7])[0] is None
    assert (
        derive_rotation(
            s4,
            scan(s4 / "stepdump.txt"),
            [h4],
            [7],
            start_model_path=tmp_path / "absent.mod",
        )[0]
        is None
    )
    # Rotating .mod by bit (1<<4 or 1<<12) or by column name -> True.
    for tag, content in (
        ("bit4", f"{1 << 4} -- model\n  lnd  lnT  h1\n"),
        ("bit12", f"{1 << 12} -- model\n  lnd  lnT  h1\n"),
        ("col_omega", "36 -- model\n  lnd  lnT  omega  h1\n"),
        ("col_jrot", "36 -- model\n  lnd  lnT  j_rot  h1\n"),
    ):
        mp = tmp_path / f"{tag}.mod"
        mp.write_text(content)
        assert (
            derive_rotation(
                s4,
                scan(s4 / "stepdump.txt"),
                [h4],
                [7],
                start_model_path=mp,
            )[0]
            is True
        )

    # Rotation-enabling key in default provenance -> True.
    rr_en: dict[str, object] = {
        "schema": "spyres-run-record/1",
        "provenance": {
            "controls.__freeze_initial__": {"effective_value": "inlist"},
            "star_job.change_rotation_flag": {"effective_value": True},
        },
    }
    s5, h5 = _mk("rr_en", SYN.dump_lines([7]), hist_no_om, rr_en)
    assert derive_rotation(s5, scan(s5 / "stepdump.txt"), [h5], [7])[0] is True

    # No saved model loaded and no rotation controls -> False.
    rr_no_load: dict[str, object] = {
        "schema": "spyres-run-record/1",
        "provenance": {
            "controls.__freeze_initial__": {"effective_value": "inlist"},
        },
    }
    s6, h6 = _mk("rr_no_load", SYN.dump_lines([7]), hist_no_om, rr_no_load)
    assert derive_rotation(s6, scan(s6 / "stepdump.txt"), [h6], [7])[0] is False

    # Inert d_omega_flag=true with surf_avg_omega=0 -> False.
    rr_d_omega: dict[str, object] = {
        "schema": "spyres-run-record/1",
        "provenance": {
            "controls.__freeze_initial__": {"effective_value": "inlist"},
            "controls.d_omega_flag": {"effective_value": True},
        },
    }
    hist_zero_om = (
        "1 2 3\nmodel_number star_age surf_avg_omega\n7 1.0E+01 0.0E+00\n"
    )
    s8, h8 = _mk(
        "rr_d_omega_inert", SYN.dump_lines([7]), hist_zero_om, rr_d_omega
    )
    assert derive_rotation(s8, scan(s8 / "stepdump.txt"), [h8], [7])[0] is False

    # Bare provenance lacking controls.__freeze_initial__ -> None.
    rr_bare: dict[str, object] = {
        "schema": "spyres-run-record/1",
        "provenance": {},
    }
    s7, h7 = _mk("rr_bare", SYN.dump_lines([7]), hist_no_om, rr_bare)
    assert derive_rotation(s7, scan(s7 / "stepdump.txt"), [h7], [7])[0] is None

    # (c) c13:flash-profiles and 20M-part7:jac-2099 recipe target parsing.
    recipes = load_recipe(RECIPE)
    c13 = recipes["c13"]
    assert c13.case == "c13_pocket"
    assert c13.rotation is False
    wf = c13.window("flash-profiles")
    assert wf.first == 1428
    assert wf.last == 1456
    assert wf.keep == tuple(range(1428, 1457))
    assert wf.profiles is True
    assert wf.profile_interval == 1
    assert wf.optional is True
    assert wf.status == "ready"
    assert wf.profile_columns == (
        "mixing_type",
        "mlt_mixing_type",
        "log_D_mix",
        "log_mlt_D_mix",
        "gradr",
        "grada",
        "gradL",
        "gradL_composition_term",
        "gradT",
        "mlt_vc",
        "luminosity",
        "L",
        "eps_nuc",
        "q",
        "dq",
        "dm",
        "brunt_N2",
        "conv_vel",
    )

    p7 = recipes["20M-part7"]
    wj = p7.window("jac-2099")
    assert wj.models == (2099,)
    assert wj.jacobian_zones == "1640:1805"
    assert wj.jacobian_iterations == 1
    assert wj.status == "ready"
    assert wj.optional is True


def test_partial_zone_jacobian_completeness() -> None:
    """Partial ``jacobian_zones`` validates only requested zones."""
    from spyres.lab.capture.stepdump import CallSummary, jacobian_spec_zones

    assert jacobian_spec_zones("1640:1805", 1805) == set(range(1640, 1806))
    assert jacobian_spec_zones("1:100000", 5) == {1, 2, 3, 4, 5}
    assert jacobian_spec_zones("", 5) == set()

    nvar = 2
    full = nvar * nvar
    call = CallSummary(star=1, model=9, call=1, dt_bits=0)
    call.zone_counts = {"STATE": 5, "DM": 5, "AUX": 5, "EQU": 5}
    call.iterations = {1}
    call.jac_entries = {
        1: {
            3: [full, full, full],
            4: [full, full, full],
            5: [full, full, 0],
        }
    }
    # Full-star check fails because zones 1, 2 are absent.
    assert call.complete_jacobian_iterations(nvar) == []
    # Partial check over 3:5 succeeds and manifest emits "jacobian".
    assert call.complete_jacobian_iterations(nvar, {3, 4, 5}) == [1]
    q_ok, jac_ok = mf.call_quantities(
        call, nvar, has_age=False, op_split_burn=True, jacobian_zones="3:5"
    )
    assert "jacobian" in q_ok
    assert jac_ok == [1]

    # Dropping zone 4 makes partial check fail cleanly.
    del call.jac_entries[1][4]
    assert call.complete_jacobian_iterations(nvar, {3, 4, 5}) == []
    q_miss, jac_miss = mf.call_quantities(
        call, nvar, has_age=False, op_split_burn=True, jacobian_zones="3:5"
    )
    assert "jacobian" not in q_miss
    assert jac_miss == []


def test_history_columns_activation_staging_and_silicon_burn_targets(
    tmp_path: pathlib.Path,
) -> None:
    """Multi-token ``history_columns`` staging, validation, and recipe."""
    from spyres.lab.capture.runner import (
        _activate_column_list,
        _stage_history_mesa_dir,
        _stage_profile_mesa_dir,
    )

    # Reject empty/blank history_columns strings.
    bad = tmp_path / "bad_hist.toml"
    bad.write_text(
        'schema = "spyres-capture-targets/1"\n'
        "[[targets]]\n"
        'name = "t"\nsuite = "star"\ncase = "c"\npart = 1\n'
        'part_inlist = "inlist"\nnvar = 7\n'
        "[[targets.windows]]\n"
        'label = "w"\nmodels = "4-5"\n'
        'history_columns = ["center h1", "  "]\n'
    )
    with pytest.raises(ValueError, match="history_columns"):
        load_recipe(bad)

    # Multi-token match must not conflate "center h1" with "center si28".
    hlist = tmp_path / "history_columns.list"
    hlist.write_text(
        "center h1\n"
        "      !center_degeneracy ! mu/kT\n"
        "      !center si28\n"
        "!power_photo\n"
    )
    default_h = tmp_path / "default_history_columns.list"
    default_h.write_text("center h1\n")
    _activate_column_list(
        hlist,
        default_h,
        ("center h1", "center si28", "center fe54", "center_degeneracy"),
        label="history_columns",
    )
    out_lines = hlist.read_text(encoding="utf-8").splitlines()
    assert out_lines[0] == "center h1"
    assert out_lines[1] == "      center_degeneracy ! mu/kT"
    assert out_lines[2] == "      center si28"
    assert out_lines[3] == "!power_photo"
    assert "center fe54" in out_lines
    stripped = [ln.strip() for ln in out_lines]
    assert stripped.count("center h1") == 1
    assert stripped.count("center si28") == 1

    # Re-read verification raises ValueError naming inactive columns.
    bad_col_list = tmp_path / "bad_cols.list"
    bad_col_list.write_text("center h1\n")
    with pytest.raises(
        ValueError,
        match=r"requested history_columns not active: \['!commented'\]",
    ):
        _activate_column_list(
            bad_col_list,
            default_h,
            ("!commented",),
            label="history_columns",
        )

    # Both baseline and profiled staging get identical history_columns.list.
    mesa_dir = tmp_path / "mesa"
    defaults_dir = mesa_dir / "star" / "defaults"
    defaults_dir.mkdir(parents=True)
    (defaults_dir / "history_columns.list").write_text(
        "center h1\n!power_photo\n!center_degeneracy\n"
    )
    (defaults_dir / "profile_columns.list").write_text("mass\n!logT\n")
    case_dir = mesa_dir / "star" / "test_suite" / "si_case"
    case_dir.mkdir(parents=True)
    (case_dir / "inlist_header").write_text(
        "&controls\n  profile_interval = 100\n/\n"
    )
    target = Target(
        name="si",
        suite="star",
        case="si_case",
        part=1,
        part_inlist="inlist_header",
        nvar=27,
        op_split_burn=True,
        rotation=False,
        consumers=(),
        windows=(
            Window(
                label="w",
                models=(5,),
                profiles=True,
                profile_interval=50,
                profile_columns=("mass", "logT"),
                history_columns=("center_degeneracy", "center si28"),
            ),
        ),
    )
    win = target.window("w")
    base_case = _stage_history_mesa_dir(mesa_dir, target, win, tmp_path / "b")
    prof_case = _stage_profile_mesa_dir(mesa_dir, target, win, tmp_path / "p")
    assert (base_case / "history_columns.list").read_text() == (
        prof_case / "history_columns.list"
    ).read_text()
    assert not (case_dir / "history_columns.list").exists()
    assert not (case_dir / "profile_columns.list").exists()

    # Single-run (profiles=False) with history_columns stages a copy too.
    fake_script = tmp_path / "check_hist_engine.py"
    fake_script.write_text(
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "mdir = pathlib.Path(args[args.index('--mesa-dir') + 1])\n"
        "hcol = mdir / 'star/test_suite/si_case/history_columns.list'\n"
        f"pathlib.Path({str(tmp_path / 'seen.txt')!r}).write_text("
        "hcol.read_text())\n"
    )
    win_np = Window(
        label="wnp",
        models=(5,),
        profiles=False,
        history_columns=("center_degeneracy", "center si28"),
    )
    target_np = Target(
        name="sinp",
        suite="star",
        case="si_case",
        part=1,
        part_inlist="inlist_header",
        nvar=27,
        op_split_burn=True,
        rotation=False,
        consumers=(),
        windows=(win_np,),
    )
    run_np = plan_run(
        target_np,
        win_np,
        tmp_path / "caps_np",
        [sys.executable, str(fake_script)],
        mesa_dir=str(mesa_dir),
    )
    out_np = execute(
        run_np,
        engine={
            "name": "mesa-26.4.1",
            "version": "0.2.0",
            "version_line": "0.2.0",
            "commit": "test-commit",
            "command": [sys.executable, str(fake_script)],
            "numerics_mode": "strict",
        },
    )
    assert out_np.returncode == 0
    seen_txt = (tmp_path / "seen.txt").read_text(encoding="utf-8")
    assert "center_degeneracy" in seen_txt
    assert "center si28" in seen_txt
    assert not (case_dir / "history_columns.list").exists()

    # Committed silicon-burning targets parse cleanly.
    recipes = load_recipe(RECIPE)
    expected_pcols = (
        "mass",
        "logT",
        "logRho",
        "ye",
        "eps_nuc",
        "non_nuc_neu",
        "log_D_mix",
        "gradT",
    )
    expected_hcols = (
        "center_degeneracy",
        "lg_Lphoto",
        "power_photo",
        "center neut",
        "center prot",
        "center he3",
        "center n14",
        "center ne20",
        "center mg24",
        "center si28",
        "center s32",
        "center ar36",
        "center ca40",
        "center ti44",
        "center cr48",
        "center cr60",
        "center fe52",
        "center fe54",
        "center fe56",
        "center co56",
        "center ni56",
    )
    w12 = recipes["12M-part5"].window("to-lgtmax")
    assert w12.models == (1521,)
    assert w12.until_termination is True
    assert w12.profiles is True
    assert w12.profile_interval == 50
    assert w12.artifacts == ("lgTmax.mod",)
    assert w12.optional is True
    assert w12.status == "ready"
    assert w12.profile_columns == expected_pcols
    assert w12.history_columns == expected_hcols

    t20 = recipes["20M-part6"]
    assert t20.suite == "star"
    assert t20.case == "20M_pre_ms_to_core_collapse"
    assert t20.part == 6
    assert t20.part_inlist == "inlist_to_lgTmax_header"
    assert t20.nvar == 27
    assert t20.op_split_burn is True
    assert t20.rotation is False
    assert t20.full_stages is False
    assert t20.single_stage is True
    w20 = t20.window("to-lgtmax")
    assert w20.models == (1546,)
    assert w20.until_termination is True
    assert w20.profiles is True
    assert w20.profile_interval == 50
    assert w20.artifacts == ("lgTmax.mod",)
    assert w20.optional is True
    assert w20.status == "ready"
    assert w20.profile_columns == expected_pcols
    assert w20.history_columns == expected_hcols


def test_model_sidecars_replace_profile_columns_and_15m_core_edge_models(
    tmp_path: pathlib.Path,
) -> None:
    """``write_model_with_profile``, ``replace_profile_columns``, and recipe."""
    from spyres.lab.capture.runner import (
        _filter_profiles_to_keep,
        _stage_profile_mesa_dir,
    )

    # (a) Recipe validation rules.
    for extra, pat in (
        ("write_model_with_profile = true\n", "write_model_with_profile"),
        ("replace_profile_columns = true\n", "replace_profile_columns"),
        (
            "profiles = true\nreplace_profile_columns = true\n",
            "non-empty profile_columns",
        ),
    ):
        bad = tmp_path / f"bad_{abs(hash(extra))}.toml"
        bad.write_text(
            'schema = "spyres-capture-targets/1"\n'
            "[[targets]]\n"
            'name = "t"\nsuite = "star"\ncase = "c"\npart = 1\n'
            'part_inlist = "inlist"\nnvar = 7\n'
            "[[targets.windows]]\n"
            'label = "w"\nmodels = "1-2"\n' + extra
        )
        with pytest.raises(ValueError, match=pat):
            load_recipe(bad)

    # (b) Staging injects write_model_with_profile and replaces profile_columns.
    mesa_dir = tmp_path / "mesa"
    case_dir = mesa_dir / "star" / "test_suite" / "mod_case"
    case_dir.mkdir(parents=True)
    (case_dir / "inlist_header").write_text(
        "&controls\n  profile_interval = 100\n/\n"
    )
    orig_pcols = "zone\nmass\nlogT\nlogRho\nlogR\n"
    (case_dir / "profile_columns.list").write_text(orig_pcols)
    win = Window(
        label="cm",
        models=(1, 2, 3),
        keep=(1, 3),
        profiles=True,
        profile_interval=1,
        profile_columns=("zone", "mass"),
        write_model_with_profile=True,
        replace_profile_columns=True,
    )
    target = Target(
        name="mc",
        suite="star",
        case="mod_case",
        part=1,
        part_inlist="inlist_header",
        nvar=12,
        op_split_burn=False,
        rotation=False,
        consumers=(),
        windows=(win,),
    )
    dst_case = _stage_profile_mesa_dir(
        mesa_dir, target, win, tmp_path / "stage_ok"
    )
    assert (case_dir / "profile_columns.list").read_text() == orig_pcols
    staged_inlist = (dst_case / "inlist_header").read_text()
    assert "write_model_with_profile = .true." in staged_inlist
    assert "write_profiles_flag = .true." in staged_inlist
    assert "profile_interval = 1" in staged_inlist
    assert (dst_case / "profile_columns.list").read_text() == "zone\nmass\n"

    # Multi-token column rejected by replace_profile_columns.
    t_multi = Target(
        name="mcm",
        suite="star",
        case="mod_case",
        part=1,
        part_inlist="inlist_header",
        nvar=12,
        op_split_burn=False,
        rotation=False,
        consumers=(),
        windows=(
            Window(
                label="bad",
                models=(1,),
                profiles=True,
                profile_columns=("bad col",),
                replace_profile_columns=True,
            ),
        ),
    )
    with pytest.raises(ValueError, match="single tokens"):
        _stage_profile_mesa_dir(
            mesa_dir, t_multi, t_multi.window("bad"), tmp_path / "stage_bad"
        )

    # (c) .mod keep filtering & missing-.mod failure.
    snap = tmp_path / "snap"
    logs = snap / "trace" / "LOGS"
    logs.mkdir(parents=True)
    (logs / "profiles.index").write_text(
        "           3 models.    lines hold model number, priority, "
        "and profile number.\n"
        "           1           1           1\n"
        "           2           1           2\n"
        "           3           1           3\n"
    )
    for n in (1, 2, 3):
        (logs / f"profile{n}.data").write_text(f"d{n}\n")
        (logs / f"profile{n}.mod").write_text(f"m{n}\n")
    kept = _filter_profiles_to_keep(snap, {1, 3}, expect_model_sidecars=True)
    assert kept == [1, 3]
    assert sorted(p.name for p in logs.iterdir()) == [
        "profile1.data",
        "profile1.mod",
        "profile3.data",
        "profile3.mod",
        "profiles.index",
    ]
    (logs / "profile3.mod").unlink()
    with pytest.raises(ValueError, match=r"missing sidecar \.mod"):
        _filter_profiles_to_keep(snap, {1, 3}, expect_model_sidecars=True)

    # (d) End-to-end assemble() + manifest roundtrip + verify() validation.
    (logs / "profile3.mod").write_text("m3\n")
    (logs / "history.data").write_text(
        "1\n2\n3\n4\n"
        "1 2 3\n"
        "model_number star_age surf_avg_omega\n"
        "1 1.0 0.0\n"
        "2 2.0 0.0\n"
        "3 3.0 0.0\n"
    )
    (snap / "stepdump.raw.txt").write_text(
        "RUN 1\n"
        "NAMES 1 1 1 0 2 lnd\n"
        "EQNAMES 1 1 equ\n"
        "CALL 1 1 3ff0000000000000 0000000000000000 0000000000000000 0 0\n"
        "STATE 1 1 1 0000000000000000\n"
        "DM 1 1 1 3ff0000000000000\n"
        "AUX 1 1 1 0000000000000000 0000000000000000 0000000000000000 "
        "0000000000000000 0000000000000000 0000000000000000 0000000000000000 "
        "0000000000000000 0000000000000000 0000000000000000\n"
        "EQU 1 1 1 0000000000000000\n"
        "CALL 1 3 3ff0000000000000 0000000000000000 0000000000000000 0 0\n"
        "STATE 1 3 1 0000000000000000\n"
        "DM 1 3 1 3ff0000000000000\n"
        "AUX 1 3 1 0000000000000000 0000000000000000 0000000000000000 "
        "0000000000000000 0000000000000000 0000000000000000 0000000000000000 "
        "0000000000000000 0000000000000000 0000000000000000\n"
        "EQU 1 3 1 0000000000000000\n"
        "DONE\n"
    )
    h_sha = "a" * 64
    win_asm = Window(
        label="cm",
        models=(1, 2, 3),
        keep=(1, 3),
        profiles=True,
        profile_interval=1,
        profile_columns=("zone", "mass"),
        write_model_with_profile=True,
        replace_profile_columns=True,
    )
    target_asm = Target(
        name="mc",
        suite="star",
        case="mod_case",
        part=1,
        part_inlist="inlist_header",
        nvar=1,
        op_split_burn=False,
        rotation=False,
        consumers=(),
        windows=(win_asm,),
    )
    out = assemble(
        snap,
        target_asm,
        win_asm,
        engine={
            "name": "mesa-26.4.1",
            "version": "0.2.0",
            "version_line": "0.2.0",
            "commit": "test-engine-commit",
            "command": ["spyres"],
            "numerics_mode": "strict",
        },
        env={},
        created_at="2026-12-26T00:00:00.000000Z",
        profiles_info={
            "history_sha256": h_sha,
            "baseline_history_sha256": h_sha,
        },
    )
    assert out.ok
    assert mf.verify(snap) == []
    doc = mf.read_manifest(snap)
    ms = doc["model_sidecars"]
    assert ms == {
        "state_point": "step_end",
        "source": "write_model_with_profile",
        "note": mf.MODEL_SIDECAR_NOTE,
        "models": [1, 3],
        "files": ["trace/LOGS/profile1.mod", "trace/LOGS/profile3.mod"],
    }
    by_path = {f["path"]: f for f in doc["files"]}
    for rel in ms["files"]:
        assert by_path[rel]["role"] == "artifact"
        assert by_path[rel]["facility"] == "model"

    # Reject invalid [model_sidecars] entries in read_manifest.
    mpath = snap / mf.MANIFEST_NAME
    orig_m = mpath.read_text(encoding="utf-8")
    for old, new, pat in (
        (
            'source = "write_model_with_profile"',
            'source = "other"',
            "model_sidecars.source",
        ),
        (
            'files = ["trace/LOGS/profile1.mod", "trace/LOGS/profile3.mod"]',
            'files = ["trace/LOGS/profile999.mod"]',
            "unlisted",
        ),
        (
            'files = ["trace/LOGS/profile1.mod", "trace/LOGS/profile3.mod"]',
            'files = ["trace/LOGS/profile1.data"]',
            "facility='model'",
        ),
    ):
        mpath.write_text(orig_m.replace(old, new, 1), encoding="utf-8")
        with pytest.raises(ValueError, match=pat):
            mf.read_manifest(snap)
    mpath.write_text(orig_m, encoding="utf-8")

    # (e) Committed 1.5M:core-edge-models recipe validation.
    recipes = load_recipe(RECIPE)
    wm = recipes["1.5M"].window("core-edge-models")
    assert wm.models == tuple(range(74, 375))
    assert wm.keep == (
        74,
        79,
        84,
        89,
        94,
        99,
        104,
        109,
        114,
        119,
        124,
        329,
        334,
        339,
        344,
        349,
        354,
        359,
        364,
        369,
        374,
    )
    assert wm.profiles is True
    assert wm.profile_interval == 1
    assert wm.write_model_with_profile is True
    assert wm.replace_profile_columns is True
    assert wm.profile_columns == (
        "zone",
        "mass",
        "mixing_type",
        "log_D_mix",
        "gradL",
        "gradr",
        "grada",
    )
    assert wm.optional is True
    assert wm.status == "ready"


def test_until_termination_and_model_versions_manifest_flagging(
    tmp_path: pathlib.Path,
) -> None:
    """``until_termination`` omits ``STAGE`` and ``[model_versions]`` flags."""
    from spyres.lab.capture.plan import stepdump_env
    from spyres.lab.capture.start_model import (
        EXPECTED_MOD_VERSION,
        is_expected_mod_version,
        read_mod_version_number,
    )

    # (a) until_termination requires single_stage = true.
    bad = tmp_path / "bad_ut.toml"
    bad.write_text(
        'schema = "spyres-capture-targets/1"\n'
        "[[targets]]\n"
        'name = "t"\nsuite = "star"\ncase = "c"\npart = 1\n'
        'part_inlist = "inlist"\nnvar = 7\n'
        "[[targets.windows]]\n"
        'label = "w"\nmodels = "10"\nuntil_termination = true\n'
    )
    with pytest.raises(ValueError, match="until_termination"):
        load_recipe(bad)

    # (b) plan_run / stepdump_env omits SPYRES_STEPDUMP_STAGE when enabled.
    win_ut = Window(
        label="to-end",
        models=(1546,),
        until_termination=True,
        artifacts=("lgTmax.mod",),
    )
    win_fixed = Window(label="fixed", models=(1546,), until_termination=False)
    t_ut = Target(
        name="t20",
        suite="star",
        case="ut_case",
        part=6,
        part_inlist="inlist_header",
        nvar=1,
        op_split_burn=False,
        rotation=False,
        consumers=(),
        windows=(win_ut, win_fixed),
        single_stage=True,
    )
    env_ut = stepdump_env(t_ut, win_ut, tmp_path / "d.raw")
    assert "SPYRES_STEPDUMP_STAGE" not in env_ut
    assert env_ut["SPYRES_STEPDUMP_FIRST"] == "1546"
    assert env_ut["SPYRES_STEPDUMP_STEPS"] == "1"
    env_fixed = stepdump_env(t_ut, win_fixed, tmp_path / "d.raw")
    assert env_fixed["SPYRES_STEPDUMP_STAGE"] == "1"

    # (c) read_mod_version_number & is_expected_mod_version.
    for fname, body, exp_ver, exp_ok in (
        ("r2641.mod", "  version_number 'r26.4.1'\n", "r26.4.1", True),
        ("2641.mod", "  version_number '26.4.1'\n", "26.4.1", True),
        ("old_sha.mod", "  version_number 'c9ff9db'\n", "c9ff9db", False),
        ("old_num.mod", "  version_number '2244577'\n", "2244577", False),
        ("nov.mod", "  model_number 1\n", None, False),
    ):
        p = tmp_path / fname
        p.write_text(f"! comment\n{body}lnd lnT lnR\n", encoding="utf-8")
        got = read_mod_version_number(p)
        assert got == exp_ver
        assert is_expected_mod_version(got) is exp_ok

    # (d) End-to-end assemble() records & flags non-26.4.1 without failing.
    mesa_dir = tmp_path / "mesa"
    case_dir = mesa_dir / "star" / "test_suite" / "ut_case"
    case_dir.mkdir(parents=True)
    (case_dir / "inlist_header").write_text(
        "&star_job\n"
        "  load_saved_model = .true.\n"
        "  load_model_filename = 'start.mod'\n"
        "/\n"
        "&controls\n/\n"
    )
    (case_dir / "start.mod").write_text(
        "  36 -- model\n"
        "  version_number 'c9ff9db'\n"
        "  model_number 1545\n"
        "  n_shells 1\n"
        "lnd lnT lnR\n",
        encoding="utf-8",
    )
    snap = tmp_path / "snap"
    logs = snap / "trace" / "LOGS"
    logs.mkdir(parents=True)
    (snap / "trace" / "lgTmax.mod").write_text(
        "  36 -- model\n"
        "  version_number 'r26.4.1'\n"
        "  model_number 2105\n"
        "  n_shells 1\n"
        "lnd lnT lnR\n",
        encoding="utf-8",
    )
    (logs / "history.data").write_text(
        "1\n2\n3\n4\n"
        "1 2 3\n"
        "model_number star_age surf_avg_omega\n"
        "1546 1.0 0.0\n",
        encoding="utf-8",
    )
    (snap / "stepdump.raw.txt").write_text(
        "RUN 1\n"
        "NAMES 1 1 1 0 2 lnd\n"
        "EQNAMES 1 1 equ\n"
        "CALL 1 1546 3ff0000000000000 0000000000000000 0000000000000000 0 0\n"
        "STATE 1 1546 1 0000000000000000\n"
        "DM 1 1546 1 3ff0000000000000\n"
        "AUX 1 1546 1 0000000000000000 0000000000000000 0000000000000000 "
        "0000000000000000 0000000000000000 0000000000000000 0000000000000000 "
        "0000000000000000 0000000000000000 0000000000000000\n"
        "EQU 1 1546 1 0000000000000000\n"
        "DONE\n",
        encoding="utf-8",
    )
    out = assemble(
        snap,
        t_ut,
        win_ut,
        engine={
            "name": "mesa-26.4.1",
            "version": "0.2.0",
            "version_line": "0.2.0",
            "commit": "test-engine-commit",
            "command": ["spyres"],
            "numerics_mode": "strict",
        },
        env=env_ut,
        created_at="2026-12-26T00:00:00.000000Z",
        mesa_dir=mesa_dir,
    )
    assert out.ok
    assert mf.verify(snap) == []
    doc = mf.read_manifest(snap)
    assert doc["request"]["until_termination"] is True
    assert "SPYRES_STEPDUMP_STAGE" not in doc["request"]["env"]
    mv = doc["model_versions"]
    assert mv["expected"] == EXPECTED_MOD_VERSION
    assert mv["start"] == {
        "file": "start.mod",
        "version_number": "c9ff9db",
        "matches_expected": False,
    }
    assert mv["end"] == [
        {
            "file": "trace/lgTmax.mod",
            "version_number": "r26.4.1",
            "matches_expected": True,
        }
    ]
    assert mv["non_matching"] == ["start:start.mod (c9ff9db)"]

    # Invalid [model_versions] rejected by read_manifest.
    mpath = snap / mf.MANIFEST_NAME
    orig_m = mpath.read_text(encoding="utf-8")
    mpath.write_text(
        orig_m.replace('expected = "26.4.1"', 'expected = ""', 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"model_versions\.expected"):
        mf.read_manifest(snap)
    mpath.write_text(orig_m, encoding="utf-8")
