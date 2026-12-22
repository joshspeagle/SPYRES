# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and strict byte-identical restart tests for ``./re`` CLI (#586)."""

from __future__ import annotations

import ast
import hashlib
import os
import pathlib
import subprocess

import pytest
import yaml

from spyres import _restart
from spyres import run as run_cli
from spyres.testing.harness.cli import trace as trace_cli

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]


def _write_photo(path: pathlib.Path, mtime_ns: int | None = None) -> None:
    """Create a dummy photo file with an optional fixed ``mtime_ns``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"photo")
    if mtime_ns is not None:
        os.utime(path, ns=(mtime_ns, mtime_ns))


def test_restart_module_never_imports_spyres_testing() -> None:
    """``src/spyres/_restart.py`` must have zero ``spyres.testing`` imports."""
    src = (REPO_ROOT / "src" / "spyres" / "_restart.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(src, filename="src/spyres/_restart.py")
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("spyres.testing"):
                    bad.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("spyres.testing"):
                bad.append(node.module)
    assert bad == []


def test_resolve_star_photo_latest_tiebreaks_by_number(
    tmp_path: pathlib.Path,
) -> None:
    """Equal-mtime star photos select the largest trailing model index."""
    photos = tmp_path / "photos"
    ts = 1_700_000_000_000_000_000
    _write_photo(photos / "x020", ts)
    _write_photo(photos / "x100", ts)
    _write_photo(photos / "x050", ts)
    _write_photo(photos / ".hidden", ts + 10)
    (photos / "subdir").mkdir()

    got = _restart.resolve_restart_photo(
        "star",
        "",
        output_dir=tmp_path,
        inputs_base_dir=tmp_path,
    )
    assert got == (photos / "x100").resolve()


def test_resolve_star_photo_explicit_and_restart_photo_fallback(
    tmp_path: pathlib.Path,
) -> None:
    """Star resolution honors explicit names, paths, and ``restart_photo``."""
    out_dir = tmp_path / "out"
    in_dir = tmp_path / "in"
    out_dir.mkdir()
    in_dir.mkdir()

    marker = in_dir / "restart_photo"
    _write_photo(marker)
    assert (
        _restart.resolve_restart_photo(
            "star", "", output_dir=out_dir, inputs_base_dir=in_dir
        )
        == marker.resolve()
    )

    p50 = out_dir / "photos" / "x050"
    _write_photo(p50)
    assert (
        _restart.resolve_restart_photo(
            "star", "x050", output_dir=out_dir, inputs_base_dir=in_dir
        )
        == p50.resolve()
    )
    assert (
        _restart.resolve_restart_photo(
            "rsp", str(p50), output_dir=out_dir, inputs_base_dir=in_dir
        )
        == p50.resolve()
    )

    with pytest.raises(FileNotFoundError, match="missing_photo"):
        _restart.resolve_restart_photo(
            "star", "missing_photo", output_dir=out_dir, inputs_base_dir=in_dir
        )


def test_resolve_binary_photo_latest_stem_and_dot_restart(
    tmp_path: pathlib.Path,
) -> None:
    """Binary resolution picks ``b_*``, accepts bare stems, checks ``1_*``."""
    out_dir = tmp_path / "out"
    in_dir = tmp_path / "in"
    photos = out_dir / "photos"
    ts = 1_700_000_000_000_000_000
    _write_photo(photos / "b_x050", ts)
    _write_photo(photos / "1_x050", ts)
    _write_photo(photos / "b_x100", ts)
    _write_photo(photos / "1_x100", ts)
    _write_photo(photos / "1_x150", ts + 10)  # companion without b_x150

    assert (
        _restart.resolve_restart_photo(
            "binary", "", output_dir=out_dir, inputs_base_dir=in_dir
        )
        == (photos / "b_x100").resolve()
    )
    assert (
        _restart.resolve_restart_photo(
            "binary", "x050", output_dir=out_dir, inputs_base_dir=in_dir
        )
        == (photos / "b_x050").resolve()
    )
    assert (
        _restart.resolve_restart_photo(
            "binary", "b_x050", output_dir=out_dir, inputs_base_dir=in_dir
        )
        == (photos / "b_x050").resolve()
    )

    # Missing companion 1_<stem> fails loudly.
    _write_photo(photos / "b_x200", ts + 20)
    with pytest.raises(FileNotFoundError, match="1_x200"):
        _restart.resolve_restart_photo(
            "binary", "x200", output_dir=out_dir, inputs_base_dir=in_dir
        )

    # Non-b_ binary file rejected.
    with pytest.raises(ValueError, match="b_<stem>"):
        _restart.resolve_restart_photo(
            "binary",
            str(photos / "1_x050"),
            output_dir=out_dir,
            inputs_base_dir=in_dir,
        )

    # `.restart` fallback when no photo directory exists in `out_dir2`.
    out_dir2 = tmp_path / "out2"
    in_dir2 = tmp_path / "in2"
    out_dir2.mkdir()
    _write_photo(in_dir2 / "photos" / "b_x025")
    _write_photo(in_dir2 / "photos" / "1_x025")
    (out_dir2 / ".restart").write_text("x025\n", encoding="utf-8")
    assert (
        _restart.resolve_restart_photo(
            "binary", "", output_dir=out_dir2, inputs_base_dir=in_dir2
        )
        == (in_dir2 / "photos" / "b_x025").resolve()
    )


def test_resolve_restart_photo_rejects_astero(tmp_path: pathlib.Path) -> None:
    """Astero does not have upstream ``./re`` restart."""
    with pytest.raises(ValueError, match="astero"):
        _restart.resolve_restart_photo(
            "astero", "", output_dir=tmp_path, inputs_base_dir=tmp_path
        )


def test_run_and_trace_cli_parsers_accept_restart_flags() -> None:
    """Both ``spyres run`` and ``spyres trace`` parse ``--restart`` flags."""
    run_parser = run_cli._build_parser()
    ns_latest = run_parser.parse_args(["work_dir", "--restart"])
    assert ns_latest.restart == ""
    assert ns_latest.restart_stage is None
    ns_named = run_parser.parse_args(
        ["work_dir", "--restart", "x050", "--restart-stage", "stage_2"]
    )
    assert ns_named.restart == "x050"
    assert ns_named.restart_stage == "stage_2"

    trace_parser = trace_cli._build_trace_parser()
    t_latest = trace_parser.parse_args(
        ["star", "make_planets", "--out", "out", "--restart"]
    )
    assert t_latest.restart == ""
    t_named = trace_parser.parse_args(
        [
            "star",
            "make_planets",
            "--out",
            "out",
            "--restart",
            "x050",
            "--restart-stage",
            "2",
        ]
    )
    assert t_named.restart == "x050"
    assert t_named.restart_stage == "2"


def test_run_config_rejects_invalid_restart_combinations(
    tmp_path: pathlib.Path,
) -> None:
    """``--restart-stage`` requires ``--restart``; ``astero`` rejects it."""
    cfg = tmp_path / "spyres.toml"
    cfg.write_text(
        'schema = "spyres-config/1"\n\n'
        "[run]\n"
        'suite = "astero"\n'
        'physics = "mesa-26.4.1"\n'
        'arithmetic = "strict"\n'
        'backend = "rust"\n',
        encoding="utf-8",
    )
    with pytest.raises(run_cli.RunConfigError, match="requires --restart"):
        run_cli.run_config(cfg, restart_stage="stage_1")
    with pytest.raises(run_cli.RunConfigError, match="astero"):
        run_cli.run_config(cfg, restart="")


def _assert_files_byte_identical(
    full_dir: pathlib.Path,
    re_dir: pathlib.Path,
    rel_paths: list[str],
) -> None:
    """Assert every declared artifact matches byte-for-byte."""
    for rel in rel_paths:
        a = (full_dir / rel).read_bytes()
        b = (re_dir / rel).read_bytes()
        assert a == b, f"byte mismatch in {rel}: full={len(a)}B re={len(b)}B"


def _index_models_and_slots(p: pathlib.Path) -> list[tuple[str, str]]:
    """Parse ``(model_number, profile_number)`` from ``profiles.index``."""
    lines = p.read_text(encoding="utf-8").splitlines()[1:]
    return [(ln.split()[0], ln.split()[2]) for ln in lines if ln.strip()]


def _write_single_stage_star_toml(
    work_dir: pathlib.Path, *, max_model_number: int = 6
) -> pathlib.Path:
    """Write a minimal hermetic single-stage bundled-ZAMS star config."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = work_dir / "spyres.toml"
    cfg.write_text(
        'schema = "spyres-config/1"\n'
        'mesa_release = "26.4.1"\n\n'
        "[run]\n"
        'suite = "star"\n'
        'physics = "mesa-26.4.1"\n'
        'arithmetic = "strict"\n'
        'backend = "rust"\n\n'
        "[star_job]\n"
        "show_log_description_at_start = false\n"
        "save_model_when_terminate = true\n"
        'save_model_filename = "final.mod"\n\n'
        "[kap]\n"
        "zbase = 0.02\n\n"
        "[controls]\n"
        "initial_mass = 1.0\n"
        f"max_model_number = {max_model_number}\n"
        "photo_interval = 2\n"
        "profile_interval = 2\n"
        "history_interval = 1\n",
        encoding="utf-8",
    )
    return cfg


def _write_two_stage_star_toml(
    work_dir: pathlib.Path,
    *,
    stage1_max_model: int = 6,
    stage1_req_term: str = "max_model_number",
    stage2_max_model: int = 12,
    stage2_req_term: str = "max_model_number",
) -> pathlib.Path:
    """Write a minimal hermetic 2-stage bundled-ZAMS star config."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = work_dir / "spyres.toml"
    cfg.write_text(
        'schema = "spyres-config/1"\n'
        'mesa_release = "26.4.1"\n\n'
        "[run]\n"
        'suite = "star"\n'
        'physics = "mesa-26.4.1"\n'
        'arithmetic = "strict"\n'
        'backend = "rust"\n\n'
        "[[stages]]\n"
        'name = "stage_1"\n'
        'handoff = "fresh"\n'
        'output_model = "s1.mod"\n\n'
        "[stages.star_job]\n"
        "show_log_description_at_start = false\n"
        "save_model_when_terminate = true\n"
        'save_model_filename = "s1.mod"\n'
        f'required_termination_code_string = "{stage1_req_term}"\n\n'
        "[stages.kap]\n"
        "zbase = 0.02\n\n"
        "[stages.controls]\n"
        "initial_mass = 1.0\n"
        f"max_model_number = {stage1_max_model}\n"
        "photo_interval = 2\n"
        "profile_interval = 2\n"
        "history_interval = 1\n\n"
        "[[stages]]\n"
        'name = "stage_2"\n'
        'handoff = "saved_model"\n'
        'input_model = "s1.mod"\n'
        'output_model = "s2.mod"\n\n'
        "[stages.star_job]\n"
        "show_log_description_at_start = false\n"
        "load_saved_model = true\n"
        'load_model_filename = "s1.mod"\n'
        "save_model_when_terminate = true\n"
        'save_model_filename = "s2.mod"\n'
        f'required_termination_code_string = "{stage2_req_term}"\n\n'
        "[stages.kap]\n"
        "zbase = 0.02\n\n"
        "[stages.controls]\n"
        "initial_mass = 1.0\n"
        f"max_model_number = {stage2_max_model}\n"
        "photo_interval = 2\n"
        "profile_interval = 2\n"
        "history_interval = 1\n",
        encoding="utf-8",
    )
    return cfg


def _write_binary_toml(work_dir: pathlib.Path) -> pathlib.Path:
    """Write a minimal hermetic coupled binary config."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = work_dir / "spyres.toml"
    cfg.write_text(
        'schema = "spyres-config/1"\n'
        'mesa_release = "26.4.1"\n\n'
        "[run]\n"
        'suite = "binary"\n'
        'physics = "mesa-26.4.1"\n'
        'arithmetic = "strict"\n'
        'backend = "rust"\n\n'
        "[binary_job]\n"
        "evolve_both_stars = false\n\n"
        "[binary_controls]\n"
        "m1 = 1.0\n"
        "m2 = 1.4\n"
        "initial_period_in_days = 2.0\n"
        "photo_interval = 2\n"
        "history_interval = 1\n\n"
        "[binary.star1.star_job]\n"
        "show_log_description_at_start = false\n"
        "save_model_when_terminate = true\n"
        'save_model_filename = "final.mod"\n\n'
        "[binary.star1.kap]\n"
        "zbase = 0.02\n\n"
        "[binary.star1.controls]\n"
        'log_directory = "LOGS1"\n'
        "max_model_number = 6\n"
        "profile_interval = 2\n"
        "history_interval = 1\n",
        encoding="utf-8",
    )
    return cfg


def _write_raw_star_dir(work_dir: pathlib.Path) -> pathlib.Path:
    """Write a minimal raw star work directory for ``spyres trace``."""
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "inlist").write_text(
        "&star_job\n"
        "  show_log_description_at_start = .false.\n"
        "  save_model_when_terminate = .true.\n"
        "  save_model_filename = 'final.mod'\n"
        "/\n"
        "&kap\n"
        "  Zbase = 0.02d0\n"
        "/\n"
        "&controls\n"
        "  initial_mass = 1.0d0\n"
        "  max_model_number = 6\n"
        "  photo_interval = 2\n"
        "  profile_interval = 2\n"
        "  history_interval = 1\n"
        "/\n",
        encoding="utf-8",
    )
    (work_dir / "rn").write_text(
        "#!/usr/bin/env bash\ndo_one inlist final.mod\n", encoding="utf-8"
    )
    return work_dir


def _write_raw_binary_dir(work_dir: pathlib.Path) -> pathlib.Path:
    """Write a minimal raw binary work directory for ``spyres trace``."""
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "inlist_project").write_text(
        "&binary_job\n"
        "  evolve_both_stars = .false.\n"
        "/\n"
        "&binary_controls\n"
        "  m1 = 1.0d0\n"
        "  m2 = 1.4d0\n"
        "  initial_period_in_days = 2.0d0\n"
        "  photo_interval = 2\n"
        "  history_interval = 1\n"
        "/\n",
        encoding="utf-8",
    )
    (work_dir / "inlist1").write_text(
        "&star_job\n"
        "  show_log_description_at_start = .false.\n"
        "  save_model_when_terminate = .true.\n"
        "  save_model_filename = 'final.mod'\n"
        "/\n"
        "&kap\n"
        "  Zbase = 0.02d0\n"
        "/\n"
        "&controls\n"
        "  log_directory = 'LOGS1'\n"
        "  max_model_number = 6\n"
        "  profile_interval = 2\n"
        "  history_interval = 1\n"
        "/\n",
        encoding="utf-8",
    )
    (work_dir / "inlist").write_text(
        "&binary_job\n"
        "  read_extra_binary_job_inlist(1) = .true.\n"
        "  extra_binary_job_inlist_name(1) = 'inlist_project'\n"
        "/\n"
        "&binary_controls\n"
        "  read_extra_binary_controls_inlist(1) = .true.\n"
        "  extra_binary_controls_inlist_name(1) = 'inlist_project'\n"
        "/\n",
        encoding="utf-8",
    )
    return work_dir


def test_single_stage_star_single_and_double_interrupt_byte_identical(
    tmp_path: pathlib.Path,
) -> None:
    """Single-stage bundled-ZAMS star matches uninterrupted strictly."""
    full_dir = tmp_path / "full"
    re1_dir = tmp_path / "re1"
    re2_dir = tmp_path / "re2"
    _write_single_stage_star_toml(full_dir)
    _write_single_stage_star_toml(re1_dir)
    _write_single_stage_star_toml(re2_dir)

    _, rc = run_cli.run_config(
        full_dir, numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 0

    _, rc = run_cli.run_config(
        re1_dir, max_steps=2, numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 0 and (re1_dir / "photos" / "x002").is_file()
    _, rc = run_cli.run_config(
        re1_dir, restart="x002", numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 0

    _, rc = run_cli.run_config(
        re2_dir, max_steps=2, numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 0
    _, rc = run_cli.run_config(
        re2_dir,
        max_steps=2,
        restart="x002",
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0 and (re2_dir / "photos" / "x004").is_file()
    _, rc = run_cli.run_config(
        re2_dir, restart="", numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 0

    rels = ["LOGS/history.data", "final.mod"]
    _assert_files_byte_identical(full_dir, re1_dir, rels)
    _assert_files_byte_identical(full_dir, re2_dir, rels)
    assert _index_models_and_slots(
        full_dir / "LOGS/profiles.index"
    ) == _index_models_and_slots(re1_dir / "LOGS/profiles.index")
    assert _index_models_and_slots(
        full_dir / "LOGS/profiles.index"
    ) == _index_models_and_slots(re2_dir / "LOGS/profiles.index")


def test_multi_stage_star_single_and_double_interrupt_byte_identical(
    tmp_path: pathlib.Path,
) -> None:
    """Two-stage bundled-ZAMS star matches uninterrupted across restarts."""
    full_dir = tmp_path / "full"
    re1_dir = tmp_path / "re1"
    re2_dir = tmp_path / "re2"
    _write_two_stage_star_toml(full_dir)
    _write_two_stage_star_toml(
        re1_dir, stage1_max_model=2, stage1_req_term="max_age"
    )
    _write_two_stage_star_toml(
        re2_dir,
        stage1_max_model=2,
        stage1_req_term="max_age",
        stage2_max_model=10,
        stage2_req_term="max_age",
    )

    _, rc = run_cli.run_config(
        full_dir, numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 0

    # Single interrupt mid-stage-1 -> restore config -> resume auto-detecting
    # stage_1 and finishing stage_1 -> stage_2.
    _, rc = run_cli.run_config(
        re1_dir, numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 1 and (re1_dir / "photos" / "x002").is_file()
    assert not (re1_dir / "s1.mod").exists()
    _write_two_stage_star_toml(re1_dir)
    _, rc = run_cli.run_config(
        re1_dir, restart="", numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 0

    # Double interrupt: stage_1 model 2 AND stage_2 model 10 -> complete.
    _, rc = run_cli.run_config(
        re2_dir, numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 1 and (re2_dir / "photos" / "x002").is_file()
    _write_two_stage_star_toml(
        re2_dir, stage2_max_model=10, stage2_req_term="max_age"
    )
    _, rc = run_cli.run_config(
        re2_dir, restart="", numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 1 and (re2_dir / "photos" / "x010").is_file()
    assert not (re2_dir / "s2.mod").exists()
    _write_two_stage_star_toml(re2_dir)
    _, rc = run_cli.run_config(
        re2_dir, restart="", numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 0

    rels = ["LOGS/history.data", "s2.mod"]
    _assert_files_byte_identical(full_dir, re1_dir, rels)
    _assert_files_byte_identical(full_dir, re2_dir, rels)
    assert _index_models_and_slots(
        full_dir / "LOGS/profiles.index"
    ) == _index_models_and_slots(re1_dir / "LOGS/profiles.index")
    assert _index_models_and_slots(
        full_dir / "LOGS/profiles.index"
    ) == _index_models_and_slots(re2_dir / "LOGS/profiles.index")


def test_binary_single_and_double_interrupt_byte_identical(
    tmp_path: pathlib.Path,
) -> None:
    """Coupled binary matches uninterrupted on single and double ``./re``."""
    full_dir = tmp_path / "full"
    re1_dir = tmp_path / "re1"
    re2_dir = tmp_path / "re2"
    _write_binary_toml(full_dir)
    _write_binary_toml(re1_dir)
    _write_binary_toml(re2_dir)

    _, rc = run_cli.run_config(
        full_dir, numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 0

    _, rc = run_cli.run_config(
        re1_dir, max_steps=2, numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 0
    _, rc = run_cli.run_config(
        re1_dir, restart="", numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 0

    _, rc = run_cli.run_config(
        re2_dir, max_steps=2, numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 0
    _, rc = run_cli.run_config(
        re2_dir,
        max_steps=2,
        restart="x002",
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    _, rc = run_cli.run_config(
        re2_dir, restart="", numerics_mode="strict", quiet_warnings=True
    )
    assert rc == 0

    rels = ["binary_history.data", "LOGS1/history.data", "final.mod"]
    _assert_files_byte_identical(full_dir, re1_dir, rels)
    _assert_files_byte_identical(full_dir, re2_dir, rels)
    assert _index_models_and_slots(
        full_dir / "LOGS1/profiles.index"
    ) == _index_models_and_slots(re1_dir / "LOGS1/profiles.index")
    assert _index_models_and_slots(
        full_dir / "LOGS1/profiles.index"
    ) == _index_models_and_slots(re2_dir / "LOGS1/profiles.index")


def test_trace_star_and_binary_restart_cli_byte_identical(
    tmp_path: pathlib.Path,
) -> None:
    """``spyres trace --restart`` matches uninterrupted for star and binary."""
    star_case = _write_raw_star_dir(tmp_path / "star_case")
    s_full_out = tmp_path / "s_full"
    s_re_out = tmp_path / "s_re"
    base_star = [
        "star",
        str(star_case),
        "--respect-intervals",
        "--write-profiles",
        "--keep-artifacts",
        "--numerics-mode",
        "strict",
    ]
    assert trace_cli.trace_main([*base_star, "--out", str(s_full_out)]) == 0
    assert (
        trace_cli.trace_main(
            [*base_star, "--out", str(s_re_out), "--max-steps", "2"]
        )
        == 0
    )
    assert (
        trace_cli.trace_main(
            [
                *base_star,
                "--out",
                str(s_re_out),
                "--restart",
                "--max-steps",
                "2",
            ]
        )
        == 0
    )
    assert (
        trace_cli.trace_main(
            [*base_star, "--out", str(s_re_out), "--restart", "x004"]
        )
        == 0
    )
    _assert_files_byte_identical(
        s_full_out, s_re_out, ["LOGS/history.data", "final.mod"]
    )
    assert _index_models_and_slots(
        s_full_out / "LOGS/profiles.index"
    ) == _index_models_and_slots(s_re_out / "LOGS/profiles.index")

    bin_case = _write_raw_binary_dir(tmp_path / "bin_case")
    b_full_out = tmp_path / "b_full"
    b_re_out = tmp_path / "b_re"
    base_bin = [
        "binary",
        str(bin_case),
        "--respect-intervals",
        "--keep-artifacts",
        "--numerics-mode",
        "strict",
    ]
    assert trace_cli.trace_main([*base_bin, "--out", str(b_full_out)]) == 0
    assert (
        trace_cli.trace_main(
            [*base_bin, "--out", str(b_re_out), "--max-steps", "2"]
        )
        == 0
    )
    assert (
        trace_cli.trace_main([*base_bin, "--out", str(b_re_out), "--restart"])
        == 0
    )
    _assert_files_byte_identical(
        b_full_out,
        b_re_out,
        ["binary_history.data", "LOGS1/history.data", "final.mod"],
    )
    assert _index_models_and_slots(
        b_full_out / "LOGS1/profiles.index"
    ) == _index_models_and_slots(b_re_out / "LOGS1/profiles.index")


def test_cli_restart_oracle_manifest_provenance_and_sha256() -> None:
    """Committed MESA 26.4.1 ./re oracles carry provenance and valid hashes."""
    oracle_dir = (
        REPO_ROOT / "benchmarks" / "fortran_mesa" / "cli_restart_oracles"
    )
    manifest = oracle_dir / "mesa_26_4_1_cli_restart_manifest.tsv"
    assert manifest.is_file()
    committed_paths: list[pathlib.Path] = []
    headers: dict[str, str] = {}
    committed = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            body = line[1:].strip()
            if ":" in body:
                k, v = body.split(":", 1)
                headers[k.strip()] = v.strip()
            continue
        if not line.strip():
            continue
        scen, rel, committed_s, sz_s, sha, _msha = line.split("\t")
        if committed_s != "yes":
            continue
        committed += 1
        path = oracle_dir / scen / rel
        assert path.is_file(), f"{scen}/{rel} missing on disk"
        committed_paths.append(path)
        data = path.read_bytes()
        assert len(data) == int(sz_s), f"{scen}/{rel} size mismatch"
        assert hashlib.sha256(data).hexdigest() == sha, f"{scen}/{rel} sha256"
    if (REPO_ROOT / ".git").exists():
        tracked = set(
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(REPO_ROOT),
                    "ls-files",
                    "benchmarks/fortran_mesa/cli_restart_oracles",
                ],
                text=True,
            ).splitlines()
        )
        missing_tracked = [
            str(p.relative_to(REPO_ROOT))
            for p in committed_paths
            if p.relative_to(REPO_ROOT).as_posix() not in tracked
        ]
        assert not missing_tracked, (
            f"committed oracle files not tracked by git: {missing_tracked}"
        )
    assert headers.get("mesa_version") == "r26.4.1"
    assert headers.get("compiler", "").startswith("gfortran ")
    assert headers.get("sdk_version") == "x86_64-linux-26.6.1"
    assert headers.get("math_backend") == "CRMATH"
    assert committed == 26


def test_cli_restart_checker_wired_in_t1_and_nightly_workflows() -> None:
    """``check_spyres_restart.py`` runs in T1/train CI and nightly campaign."""
    ci_doc = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(
            encoding="utf-8"
        )
    )
    campaign_doc = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "campaign.yml").read_text(
            encoding="utf-8"
        )
    )
    assert isinstance(ci_doc, dict) and isinstance(campaign_doc, dict)

    ci_job = ci_doc["jobs"]["cli-restart"]
    ci_if = str(ci_job["if"])
    assert "startsWith(github.head_ref, 'train-')" in ci_if
    assert "inputs.tier == 't1'" in ci_if
    assert "needs.changes.outputs.engine_runs == 'true'" in ci_if
    ci_runs = "\n".join(
        str(s["run"])
        for s in ci_job["steps"]
        if isinstance(s, dict) and "run" in s
    )
    assert "scripts/ci/check_spyres_restart.py --mesa-dir" in ci_runs

    night_job = campaign_doc["jobs"]["cli-restart"]
    night_if = str(night_job["if"])
    assert "!inputs.harness_only" in night_if
    assert "!inputs.rust_ignored_only" in night_if
    night_runs = "\n".join(
        str(s["run"])
        for s in night_job["steps"]
        if isinstance(s, dict) and "run" in s
    )
    assert "scripts/ci/check_spyres_restart.py --mesa-dir" in night_runs
    assert "cli-restart" in campaign_doc["jobs"]["campaign-report"]["needs"]
