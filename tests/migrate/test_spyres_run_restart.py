# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and strict byte-identical restart tests for ``./re`` CLI (#586)."""

from __future__ import annotations

import ast
import os
import pathlib
import shutil

import pytest

from spyres import _restart
from spyres import run as run_cli
from spyres.testing.harness.cli import trace as trace_cli

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]


def _mesa_dir() -> pathlib.Path | None:
    """Return a valid MESA 26.4.1 root if present on this machine."""
    env = os.environ.get("MESA_DIR")
    candidates = [pathlib.Path(env)] if env else []
    candidates.append(pathlib.Path.home() / "mesa")
    for cand in candidates:
        if (cand / "star" / "test_suite").is_dir() and (
            cand / "binary" / "test_suite"
        ).is_dir():
            return cand
    return None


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


def _copy_case(
    mesa_dir: pathlib.Path, suite: str, name: str, dst: pathlib.Path
) -> pathlib.Path:
    """Copy a MESA test-suite directory into ``dst / name``."""
    src = mesa_dir / suite / "test_suite" / name
    target = dst / name
    shutil.copytree(
        src,
        target,
        ignore=shutil.ignore_patterns(
            "photos", "LOGS*", "restart_photo", ".restart"
        ),
    )
    if name == "make_planets":
        for stale in target.glob("planet_*.mod"):
            stale.unlink()
    return target


@pytest.mark.skipif(_mesa_dir() is None, reason="MESA_DIR not installed")
def test_single_stage_star_single_and_double_interrupt_byte_identical(
    tmp_path: pathlib.Path,
) -> None:
    """Single-stage ``star/make_brown_dwarf`` matches uninterrupted strictly."""
    mesa_dir = _mesa_dir()
    assert mesa_dir is not None
    full_case = _copy_case(
        mesa_dir, "star", "make_brown_dwarf", tmp_path / "full"
    )
    re1_case = _copy_case(
        mesa_dir, "star", "make_brown_dwarf", tmp_path / "re1"
    )
    re2_case = _copy_case(
        mesa_dir, "star", "make_brown_dwarf", tmp_path / "re2"
    )

    _, rc = run_cli.run_config(
        full_case,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    # Single interrupt at step 100 (photo x100, aligns with
    # profile_interval=100), then continue to end.
    _, rc = run_cli.run_config(
        re1_case,
        max_steps=100,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    assert (re1_case / "photos" / "x100").is_file()
    _, rc = run_cli.run_config(
        re1_case,
        restart="x100",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    # Double interrupt: 100 -> restart to +100 (200) -> restart latest to end.
    _, rc = run_cli.run_config(
        re2_case,
        max_steps=100,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    _, rc = run_cli.run_config(
        re2_case,
        max_steps=100,
        restart="x100",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    assert (re2_case / "photos" / "x200").is_file()
    _, rc = run_cli.run_config(
        re2_case,
        restart="",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    rels = ["LOGS/history.data", "final.mod"]
    _assert_files_byte_identical(full_case, re1_case, rels)
    _assert_files_byte_identical(full_case, re2_case, rels)
    assert _index_models_and_slots(
        full_case / "LOGS/profiles.index"
    ) == _index_models_and_slots(re1_case / "LOGS/profiles.index")
    assert _index_models_and_slots(
        full_case / "LOGS/profiles.index"
    ) == _index_models_and_slots(re2_case / "LOGS/profiles.index")


def _replace_max_model_number(inlist: pathlib.Path, new_val: int) -> str:
    """Replace ``max_model_number = ...`` in ``inlist``, returning original."""
    import re

    orig = inlist.read_text(encoding="utf-8")
    updated, count = re.subn(
        r"(max_model_number\s*=\s*)\d+",
        rf"\g<1>{new_val}",
        orig,
        count=1,
    )
    assert count == 1, f"max_model_number not found in {inlist}"
    inlist.write_text(updated, encoding="utf-8")
    return orig


@pytest.mark.skipif(_mesa_dir() is None, reason="MESA_DIR not installed")
def test_multi_stage_star_single_and_double_interrupt_byte_identical(
    tmp_path: pathlib.Path,
) -> None:
    """3-stage ``star/make_planets`` matches uninterrupted across restarts."""
    mesa_dir = _mesa_dir()
    assert mesa_dir is not None
    full_case = _copy_case(mesa_dir, "star", "make_planets", tmp_path / "full")
    re1_case = _copy_case(mesa_dir, "star", "make_planets", tmp_path / "re1")
    re2_case = _copy_case(mesa_dir, "star", "make_planets", tmp_path / "re2")

    _, rc = run_cli.run_config(
        full_case,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    # Single interrupt mid-stage-1 via max_model_number = 50 (mismatches
    # required_termination_code_string = 'max_age', so stage 1 stops cleanly
    # at model 50 with photos/x050 and does NOT write planet_create_*.mod or
    # enter stage 2).
    orig_create = _replace_max_model_number(re1_case / "inlist_create", 50)
    _, rc = run_cli.run_config(
        re1_case,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 1
    assert (re1_case / "photos" / "x050").is_file()
    assert not (re1_case / "planet_create_0.9685_MJ_2.0_RJ.mod").exists()
    (re1_case / "inlist_create").write_text(orig_create, encoding="utf-8")
    _, rc = run_cli.run_config(
        re1_case,
        restart="",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    # Double interrupt: stop stage 1 at model 50, resume into stages 1..3 with
    # stage 3 stopped at model 100 via max_model_number = 100, then restore
    # inlist_evolve and resume stage 3 from photos/x100 to completion.
    orig_create2 = _replace_max_model_number(re2_case / "inlist_create", 50)
    _, rc = run_cli.run_config(
        re2_case,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 1
    assert (re2_case / "photos" / "x050").is_file()
    (re2_case / "inlist_create").write_text(orig_create2, encoding="utf-8")

    orig_evolve2 = _replace_max_model_number(re2_case / "inlist_evolve", 100)
    _, rc = run_cli.run_config(
        re2_case,
        restart="",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 1
    assert (re2_case / "photos" / "x100").is_file()
    assert not (re2_case / "planet_evolve_1.0_MJ_10.0_ME_2.0_RJ.mod").exists()
    (re2_case / "inlist_evolve").write_text(orig_evolve2, encoding="utf-8")

    _, rc = run_cli.run_config(
        re2_case,
        restart="",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    rels = [
        "LOGS/history.data",
        "planet_evolve_1.0_MJ_10.0_ME_2.0_RJ.mod",
    ]
    _assert_files_byte_identical(full_case, re1_case, rels)
    _assert_files_byte_identical(full_case, re2_case, rels)
    # Stage 1 stopped on max_model_number keeps profiles.index byte-identical;
    # stage 3 stopped at model 100 (multiple of profile_interval = 50) may
    # record priority 3 vs 1 on slot 100, so compare (model_number, slot).
    assert (full_case / "LOGS/profiles.index").read_bytes() == (
        re1_case / "LOGS/profiles.index"
    ).read_bytes()
    for name in ("full", "re2"):
        assert (tmp_path / name / "make_planets/LOGS/profiles.index").is_file()
    assert _index_models_and_slots(
        full_case / "LOGS/profiles.index"
    ) == _index_models_and_slots(re2_case / "LOGS/profiles.index")


def _index_models_and_slots(p: pathlib.Path) -> list[tuple[str, str]]:
    """Parse ``(model_number, profile_number)`` from ``profiles.index``."""
    lines = p.read_text(encoding="utf-8").splitlines()[1:]
    return [(ln.split()[0], ln.split()[2]) for ln in lines if ln.strip()]


@pytest.mark.skipif(_mesa_dir() is None, reason="MESA_DIR not installed")
def test_binary_single_and_double_interrupt_byte_identical(
    tmp_path: pathlib.Path,
) -> None:
    """``binary/jdot_gr_check`` matches uninterrupted on single/double ./re."""
    mesa_dir = _mesa_dir()
    assert mesa_dir is not None
    full_case = _copy_case(
        mesa_dir, "binary", "jdot_gr_check", tmp_path / "full"
    )
    re1_case = _copy_case(mesa_dir, "binary", "jdot_gr_check", tmp_path / "re1")
    re2_case = _copy_case(mesa_dir, "binary", "jdot_gr_check", tmp_path / "re2")

    # Configure Python extras matching the repo's jdot_gr_check adapter.
    extras_paths = [REPO_ROOT]
    import re

    from spyres.migrate import convert

    conv = convert.convert_case(full_case, mesa_dir=mesa_dir, suite="binary")
    extras_block = (
        "[extras]\n"
        'language = "python"\n'
        'status = "active"\n'
        'handler = "tests.case_extras.binary_extras:JdotGrCheckBinaryExtras"\n'
    )
    toml_txt, n_sub = re.subn(
        r"\[extras\].*?(?=\n\[|\Z)",
        extras_block,
        conv.config_toml,
        count=1,
        flags=re.S,
    )
    if n_sub == 0:
        toml_txt = conv.config_toml + "\n" + extras_block
    for d in (full_case, re1_case, re2_case):
        (d / "spyres.toml").write_text(toml_txt, encoding="utf-8")

    _, rc = run_cli.run_config(
        full_case,
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    # Single interrupt at step 50 -> resume latest.
    _, rc = run_cli.run_config(
        re1_case,
        max_steps=50,
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    _, rc = run_cli.run_config(
        re1_case,
        restart="",
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    # Double interrupt: 50 -> +50 (100) -> latest to end.
    _, rc = run_cli.run_config(
        re2_case,
        max_steps=50,
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    _, rc = run_cli.run_config(
        re2_case,
        max_steps=50,
        restart="x050",
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    _, rc = run_cli.run_config(
        re2_case,
        restart="",
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    rels = [
        "binary_history.data",
        "LOGS1/history.data",
        "final.mod",
    ]
    _assert_files_byte_identical(full_case, re1_case, rels)
    _assert_files_byte_identical(full_case, re2_case, rels)
    assert _index_models_and_slots(
        full_case / "LOGS1/profiles.index"
    ) == _index_models_and_slots(re1_case / "LOGS1/profiles.index")
    assert _index_models_and_slots(
        full_case / "LOGS1/profiles.index"
    ) == _index_models_and_slots(re2_case / "LOGS1/profiles.index")


@pytest.mark.skipif(_mesa_dir() is None, reason="MESA_DIR not installed")
def test_trace_star_and_binary_restart_cli_byte_identical(
    tmp_path: pathlib.Path,
) -> None:
    """``spyres trace --restart`` matches uninterrupted for star and binary."""
    mesa_dir = _mesa_dir()
    assert mesa_dir is not None

    # Star single-stage single and double interrupt via trace_main.
    s_full_out = tmp_path / "s_full"
    s_re_out = tmp_path / "s_re"
    assert (
        trace_cli.trace_main(
            [
                "star",
                "make_brown_dwarf",
                "--out",
                str(s_full_out),
                "--mesa-dir",
                str(mesa_dir),
                "--respect-intervals",
                "--write-profiles",
                "--keep-artifacts",
                "--numerics-mode",
                "strict",
            ]
        )
        == 0
    )
    assert (
        trace_cli.trace_main(
            [
                "star",
                "make_brown_dwarf",
                "--out",
                str(s_re_out),
                "--mesa-dir",
                str(mesa_dir),
                "--max-steps",
                "100",
                "--respect-intervals",
                "--write-profiles",
                "--keep-artifacts",
                "--numerics-mode",
                "strict",
            ]
        )
        == 0
    )
    assert (
        trace_cli.trace_main(
            [
                "star",
                "make_brown_dwarf",
                "--out",
                str(s_re_out),
                "--mesa-dir",
                str(mesa_dir),
                "--restart",
                "--max-steps",
                "100",
                "--respect-intervals",
                "--write-profiles",
                "--keep-artifacts",
                "--numerics-mode",
                "strict",
            ]
        )
        == 0
    )
    assert (
        trace_cli.trace_main(
            [
                "star",
                "make_brown_dwarf",
                "--out",
                str(s_re_out),
                "--mesa-dir",
                str(mesa_dir),
                "--restart",
                "x200",
                "--respect-intervals",
                "--write-profiles",
                "--keep-artifacts",
                "--numerics-mode",
                "strict",
            ]
        )
        == 0
    )
    _assert_files_byte_identical(
        s_full_out,
        s_re_out,
        ["LOGS/history.data", "final.mod"],
    )
    assert _index_models_and_slots(
        s_full_out / "LOGS/profiles.index"
    ) == _index_models_and_slots(s_re_out / "LOGS/profiles.index")

    # Binary single interrupt via trace_main.
    b_full_out = tmp_path / "b_full"
    b_re_out = tmp_path / "b_re"
    assert (
        trace_cli.trace_main(
            [
                "binary",
                "jdot_gr_check",
                "--out",
                str(b_full_out),
                "--mesa-dir",
                str(mesa_dir),
                "--respect-intervals",
                "--keep-artifacts",
                "--numerics-mode",
                "strict",
            ]
        )
        == 0
    )
    assert (
        trace_cli.trace_main(
            [
                "binary",
                "jdot_gr_check",
                "--out",
                str(b_re_out),
                "--mesa-dir",
                str(mesa_dir),
                "--max-steps",
                "50",
                "--respect-intervals",
                "--keep-artifacts",
                "--numerics-mode",
                "strict",
            ]
        )
        == 0
    )
    assert (
        trace_cli.trace_main(
            [
                "binary",
                "jdot_gr_check",
                "--out",
                str(b_re_out),
                "--mesa-dir",
                str(mesa_dir),
                "--restart",
                "--respect-intervals",
                "--keep-artifacts",
                "--numerics-mode",
                "strict",
            ]
        )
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
