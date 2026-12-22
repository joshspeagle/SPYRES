#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone MESA ``26.4.1`` ``./re`` restart acceptance checker (#586).

Verifies strict-mode single- and double-interrupt byte equality against
uninterrupted runs for:
- single-stage star (``star/make_brown_dwarf``)
- 3-stage star (``star/make_planets``)
- coupled binary (``binary/jdot_gr_check``)
- ``spyres trace --restart`` (star and binary)

Usage:
    python scripts/ci/check_spyres_restart.py --mesa-dir /path/to/mesa
"""

from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import sys
import tempfile

from spyres import run as run_cli
from spyres.migrate import convert
from spyres.testing.harness.cli import trace as trace_cli

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]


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


def _assert_files_byte_identical(
    full_dir: pathlib.Path,
    re_dir: pathlib.Path,
    rel_paths: list[str],
) -> None:
    """Assert every declared artifact matches byte-for-byte."""
    for rel in rel_paths:
        a = (full_dir / rel).read_bytes()
        b = (re_dir / rel).read_bytes()
        if a != b:
            raise AssertionError(
                f"byte mismatch in {rel}: full={len(a)}B re={len(b)}B"
            )


def _index_models_and_slots(p: pathlib.Path) -> list[tuple[str, str]]:
    """Parse ``(model_number, profile_number)`` from ``profiles.index``."""
    lines = p.read_text(encoding="utf-8").splitlines()[1:]
    return [(ln.split()[0], ln.split()[2]) for ln in lines if ln.strip()]


def _replace_max_model_number(inlist: pathlib.Path, new_val: int) -> str:
    """Replace ``max_model_number = ...`` in ``inlist``, returning original."""
    orig = inlist.read_text(encoding="utf-8")
    updated, count = re.subn(
        r"(max_model_number\s*=\s*)\d+",
        rf"\g<1>{new_val}",
        orig,
        count=1,
    )
    if count != 1:
        raise AssertionError(f"max_model_number not found in {inlist}")
    inlist.write_text(updated, encoding="utf-8")
    return orig


def check_single_stage_star(mesa_dir: pathlib.Path, root: pathlib.Path) -> None:
    """Check single/double interrupt on ``star/make_brown_dwarf``."""
    full_case = _copy_case(mesa_dir, "star", "make_brown_dwarf", root / "full")
    re1_case = _copy_case(mesa_dir, "star", "make_brown_dwarf", root / "re1")
    re2_case = _copy_case(mesa_dir, "star", "make_brown_dwarf", root / "re2")

    _, rc = run_cli.run_config(
        full_case,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    _, rc = run_cli.run_config(
        re1_case,
        max_steps=100,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0 and (re1_case / "photos" / "x100").is_file()
    _, rc = run_cli.run_config(
        re1_case,
        restart="x100",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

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
    assert rc == 0 and (re2_case / "photos" / "x200").is_file()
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


def check_multi_stage_star(mesa_dir: pathlib.Path, root: pathlib.Path) -> None:
    """Check single/double interrupt across 3-stage ``star/make_planets``."""
    full_case = _copy_case(mesa_dir, "star", "make_planets", root / "full")
    re1_case = _copy_case(mesa_dir, "star", "make_planets", root / "re1")
    re2_case = _copy_case(mesa_dir, "star", "make_planets", root / "re2")

    _, rc = run_cli.run_config(
        full_case,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    orig_create = _replace_max_model_number(re1_case / "inlist_create", 50)
    _, rc = run_cli.run_config(
        re1_case,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 1 and (re1_case / "photos" / "x050").is_file()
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

    orig_create2 = _replace_max_model_number(re2_case / "inlist_create", 50)
    _, rc = run_cli.run_config(
        re2_case,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 1 and (re2_case / "photos" / "x050").is_file()
    (re2_case / "inlist_create").write_text(orig_create2, encoding="utf-8")

    orig_evolve2 = _replace_max_model_number(re2_case / "inlist_evolve", 100)
    _, rc = run_cli.run_config(
        re2_case,
        restart="",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 1 and (re2_case / "photos" / "x100").is_file()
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
    assert (full_case / "LOGS/profiles.index").read_bytes() == (
        re1_case / "LOGS/profiles.index"
    ).read_bytes()
    assert _index_models_and_slots(
        full_case / "LOGS/profiles.index"
    ) == _index_models_and_slots(re2_case / "LOGS/profiles.index")


def check_binary(mesa_dir: pathlib.Path, root: pathlib.Path) -> None:
    """Check single/double interrupt on ``binary/jdot_gr_check``."""
    full_case = _copy_case(mesa_dir, "binary", "jdot_gr_check", root / "full")
    re1_case = _copy_case(mesa_dir, "binary", "jdot_gr_check", root / "re1")
    re2_case = _copy_case(mesa_dir, "binary", "jdot_gr_check", root / "re2")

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

    extras_paths = [REPO_ROOT]
    _, rc = run_cli.run_config(
        full_case,
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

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

    rels = ["binary_history.data", "LOGS1/history.data", "final.mod"]
    _assert_files_byte_identical(full_case, re1_case, rels)
    _assert_files_byte_identical(full_case, re2_case, rels)
    assert _index_models_and_slots(
        full_case / "LOGS1/profiles.index"
    ) == _index_models_and_slots(re1_case / "LOGS1/profiles.index")
    assert _index_models_and_slots(
        full_case / "LOGS1/profiles.index"
    ) == _index_models_and_slots(re2_case / "LOGS1/profiles.index")


def check_trace_cli(mesa_dir: pathlib.Path, root: pathlib.Path) -> None:
    """Check ``spyres trace --restart`` for star and binary."""
    s_full_out = root / "s_full"
    s_re_out = root / "s_re"
    base_star = [
        "star",
        "make_brown_dwarf",
        "--mesa-dir",
        str(mesa_dir),
        "--respect-intervals",
        "--write-profiles",
        "--keep-artifacts",
        "--numerics-mode",
        "strict",
    ]
    assert trace_cli.trace_main([*base_star, "--out", str(s_full_out)]) == 0
    assert (
        trace_cli.trace_main(
            [*base_star, "--out", str(s_re_out), "--max-steps", "100"]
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
                "100",
            ]
        )
        == 0
    )
    assert (
        trace_cli.trace_main(
            [*base_star, "--out", str(s_re_out), "--restart", "x200"]
        )
        == 0
    )
    _assert_files_byte_identical(
        s_full_out, s_re_out, ["LOGS/history.data", "final.mod"]
    )
    assert _index_models_and_slots(
        s_full_out / "LOGS/profiles.index"
    ) == _index_models_and_slots(s_re_out / "LOGS/profiles.index")

    b_full_out = root / "b_full"
    b_re_out = root / "b_re"
    base_bin = [
        "binary",
        "jdot_gr_check",
        "--mesa-dir",
        str(mesa_dir),
        "--respect-intervals",
        "--keep-artifacts",
        "--numerics-mode",
        "strict",
    ]
    assert trace_cli.trace_main([*base_bin, "--out", str(b_full_out)]) == 0
    assert (
        trace_cli.trace_main(
            [*base_bin, "--out", str(b_re_out), "--max-steps", "50"]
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


def main(argv: list[str] | None = None) -> int:
    """Run all standalone MESA ``26.4.1`` ``./re`` restart checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        required=True,
        help="Path to a MESA 26.4.1 installation root.",
    )
    ns = parser.parse_args(argv)
    mesa_dir = ns.mesa_dir.expanduser().resolve()
    with tempfile.TemporaryDirectory(prefix="spyres_re_check_") as tmp:
        root = pathlib.Path(tmp)
        for label, fn in (
            ("single_stage_star", check_single_stage_star),
            ("multi_stage_star", check_multi_stage_star),
            ("binary", check_binary),
            ("trace_cli", check_trace_cli),
        ):
            print(f"checking {label}...", flush=True)
            fn(mesa_dir, root / label)
            print(f"PASS {label}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
