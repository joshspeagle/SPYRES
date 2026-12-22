#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone MESA ``26.4.1`` ``./re`` restart acceptance checker (#586).

Compares strict-mode SPYRES ``./re`` single- and double-interrupt runs
byte-for-byte against the committed real MESA ``26.4.1`` ``./re`` outputs
under ``benchmarks/fortran_mesa/cli_restart_oracles/`` (masking only the
provenance header keys in ``DEFAULT_IGNORED_HEADER_KEYS``, including
``math_backend`` on ``binary_history.data``, and requiring byte-for-byte
equality on line 4 through EOF), and also retains SPYRES uninterrupted
self-consistency and ``spyres trace`` checks as extra coverage:
- ``star/make_brown_dwarf`` (single ``x100`` and double ``x100``/``x200``)
- ``star/make_planets`` (stage-1 ``x050``, stage-3 ``x100``, stage-3 double
  ``x050``/``x100``)
- ``binary/jdot_gr_check`` (single ``x050`` and double ``x050``/``x100``)
- ``spyres trace --restart`` (star and binary)

Usage:
    python scripts/ci/check_spyres_restart.py --mesa-dir /path/to/mesa
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import pathlib
import re
import shutil
import sys
import tempfile
from collections.abc import Callable

from spyres import run as run_cli
from spyres.migrate import convert
from spyres.testing.compare.history.types import DEFAULT_IGNORED_HEADER_KEYS
from spyres.testing.harness.cli import trace as trace_cli

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
ORACLE_DIR: pathlib.Path = (
    REPO_ROOT / "benchmarks" / "fortran_mesa" / "cli_restart_oracles"
)
MANIFEST_PATH: pathlib.Path = (
    ORACLE_DIR / "mesa_26_4_1_cli_restart_manifest.tsv"
)


@dataclasses.dataclass(frozen=True)
class ManifestRow:
    """Single row parsed from ``mesa_26_4_1_cli_restart_manifest.tsv``."""

    scenario: str
    relpath: str
    committed: bool
    size_bytes: int
    sha256: str
    masked_sha256: str


def _mask_history_line3(raw: bytes) -> bytes:
    """Replace only ``DEFAULT_IGNORED_HEADER_KEYS`` values on line 3."""
    lines = raw.splitlines(keepends=True)
    if len(lines) < 3:
        return raw
    hdr_cols = lines[1].decode("utf-8").split()
    hdr_vals = lines[2].decode("utf-8").split()
    if len(hdr_cols) != len(hdr_vals):
        raise AssertionError(
            f"history header column/value count mismatch: "
            f"{len(hdr_cols)} != {len(hdr_vals)}"
        )
    text = lines[2].decode("utf-8")
    out: list[str] = []
    pos = 0
    for col, val in zip(hdr_cols, hdr_vals, strict=True):
        idx = text.find(val, pos)
        if idx < 0:
            raise AssertionError(f"header value {val!r} not found at pos {pos}")
        out.append(text[pos:idx])
        out.append(
            "<PROVENANCE>" if col in DEFAULT_IGNORED_HEADER_KEYS else val
        )
        pos = idx + len(val)
    out.append(text[pos:])
    lines[2] = "".join(out).encode("utf-8")
    return b"".join(lines)


def _verify_oracle_manifest() -> list[ManifestRow]:
    """Validate provenance headers and raw SHA-256 of committed oracles."""
    headers: dict[str, str] = {}
    rows: list[ManifestRow] = []
    for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            body = line[1:].strip()
            if ":" in body:
                k, v = body.split(":", 1)
                headers[k.strip()] = v.strip()
            continue
        if not line.strip():
            continue
        scen, rel, committed_s, sz_s, sha, msha = line.split("\t")
        rows.append(
            ManifestRow(
                scenario=scen,
                relpath=rel,
                committed=(committed_s == "yes"),
                size_bytes=int(sz_s),
                sha256=sha,
                masked_sha256=msha,
            )
        )
    for req_key in (
        "mesa_version",
        "mesa_git_commit",
        "compiler",
        "sdk_version",
        "math_backend",
        "recipe",
    ):
        if not headers.get(req_key):
            raise AssertionError(f"manifest missing header {req_key!r}")
    for row in rows:
        if not row.committed:
            continue
        path = ORACLE_DIR / row.scenario / row.relpath
        raw = path.read_bytes()
        if len(raw) != row.size_bytes:
            raise AssertionError(
                f"oracle size mismatch for {path}: "
                f"{len(raw)} != {row.size_bytes}"
            )
        digest = hashlib.sha256(raw).hexdigest()
        if digest != row.sha256:
            raise AssertionError(
                f"oracle sha256 mismatch for {path}: {digest} != {row.sha256}"
            )
        if path.name in ("history.data", "binary_history.data"):
            mdigest = hashlib.sha256(_mask_history_line3(raw)).hexdigest()
            if mdigest != row.masked_sha256:
                raise AssertionError(
                    f"oracle masked_sha256 mismatch for {path}: "
                    f"{mdigest} != {row.masked_sha256}"
                )
    return rows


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
            "photos",
            "LOGS*",
            "restart_photo",
            ".restart",
            "binary_history.data",
            "final.mod",
        ),
    )
    if name == "make_planets":
        for stale in target.glob("planet_*.mod"):
            stale.unlink()
    return target


def _assert_files_byte_identical(
    ref_dir: pathlib.Path,
    run_dir: pathlib.Path,
    rel_paths: list[str],
    *,
    label: str = "",
) -> None:
    """Assert every declared artifact matches byte-for-byte."""
    prefix = f"[{label}] " if label else ""
    for rel in rel_paths:
        a = (ref_dir / rel).read_bytes()
        b = (run_dir / rel).read_bytes()
        if a != b:
            raise AssertionError(
                f"{prefix}byte mismatch in {rel}: ref={len(a)}B run={len(b)}B"
            )


def _assert_history_matches_mesa(
    mesa_path: pathlib.Path,
    spyres_path: pathlib.Path,
    *,
    label: str,
) -> None:
    """Assert history matches MESA modulo ``DEFAULT_IGNORED_HEADER_KEYS``."""
    m_lines = mesa_path.read_bytes().splitlines(keepends=True)
    s_lines = spyres_path.read_bytes().splitlines(keepends=True)
    if len(m_lines) != len(s_lines):
        raise AssertionError(
            f"[{label}] line count mismatch in {spyres_path.name}: "
            f"mesa={len(m_lines)} spyres={len(s_lines)}"
        )
    if len(m_lines) < 4:
        raise AssertionError(
            f"[{label}] history too short in {spyres_path.name}: "
            f"{len(m_lines)} lines"
        )
    m_nums = m_lines[0].decode("utf-8").split()
    s_nums = s_lines[0].decode("utf-8").split()
    m_cols = m_lines[1].decode("utf-8").split()
    s_cols = s_lines[1].decode("utf-8").split()
    m_vals = m_lines[2].decode("utf-8").split()
    s_vals = s_lines[2].decode("utf-8").split()
    if m_nums != [str(i) for i in range(1, len(m_cols) + 1)]:
        raise AssertionError(
            f"[{label}] MESA header index mismatch in {spyres_path.name}"
        )
    if s_nums != [str(i) for i in range(1, len(s_cols) + 1)]:
        raise AssertionError(
            f"[{label}] SPYRES header index mismatch in {spyres_path.name}"
        )
    if len(m_vals) != len(m_cols) or len(s_vals) != len(s_cols):
        raise AssertionError(
            f"[{label}] header column/value count mismatch in "
            f"{spyres_path.name}: mesa={len(m_cols)}/{len(m_vals)} "
            f"spyres={len(s_cols)}/{len(s_vals)}"
        )
    if m_cols == s_cols:
        if m_lines[0] != s_lines[0]:
            raise AssertionError(
                f"[{label}] byte mismatch in {spyres_path.name} line 1:"
                f"\n  mesa:   {m_lines[0][:180]!r}"
                f"\n  spyres: {s_lines[0][:180]!r}"
            )
        if m_lines[1] != s_lines[1]:
            raise AssertionError(
                f"[{label}] byte mismatch in {spyres_path.name} line 2:"
                f"\n  mesa:   {m_lines[1][:180]!r}"
                f"\n  spyres: {s_lines[1][:180]!r}"
            )
    else:
        sym_diff = set(m_cols) ^ set(s_cols)
        if not sym_diff <= DEFAULT_IGNORED_HEADER_KEYS:
            raise AssertionError(
                f"[{label}] non-provenance header schema diff in "
                f"{spyres_path.name}: {sorted(sym_diff)}"
            )
    m_non_prov = [
        (c, v)
        for c, v in zip(m_cols, m_vals, strict=True)
        if c not in DEFAULT_IGNORED_HEADER_KEYS
    ]
    s_non_prov = [
        (c, v)
        for c, v in zip(s_cols, s_vals, strict=True)
        if c not in DEFAULT_IGNORED_HEADER_KEYS
    ]
    if m_non_prov != s_non_prov:
        raise AssertionError(
            f"[{label}] non-provenance header mismatch in {spyres_path.name}:"
            f"\n  mesa:   {m_non_prov!r}\n  spyres: {s_non_prov!r}"
        )
    for idx in range(3, len(m_lines)):
        if m_lines[idx] != s_lines[idx]:
            raise AssertionError(
                f"[{label}] byte mismatch in {spyres_path.name} line {idx + 1}:"
                f"\n  mesa:   {m_lines[idx][:180]!r}"
                f"\n  spyres: {s_lines[idx][:180]!r}"
            )


def _assert_scenario_matches_mesa(
    scenario: str,
    run_dir: pathlib.Path,
    manifest_rows: list[ManifestRow],
    *,
    rel_map: dict[str, str] | None = None,
) -> None:
    """Compare one SPYRES run directory against committed MESA outputs."""
    oracle_root = ORACLE_DIR / scenario
    scen_rows = [r for r in manifest_rows if r.scenario == scenario]
    for row in scen_rows:
        if row.committed:
            if rel_map is not None:
                if row.relpath not in rel_map:
                    continue
                run_rel = rel_map[row.relpath]
            else:
                run_rel = row.relpath
            mesa_file = oracle_root / row.relpath
            spyres_file = run_dir / run_rel
            if mesa_file.name in ("history.data", "binary_history.data"):
                _assert_history_matches_mesa(
                    mesa_file, spyres_file, label=f"{scenario}:{run_rel}"
                )
            else:
                a = mesa_file.read_bytes()
                b = spyres_file.read_bytes()
                if a != b:
                    raise AssertionError(
                        f"[{scenario}:{run_rel}] byte mismatch vs MESA: "
                        f"mesa={len(a)}B spyres={len(b)}B"
                    )
        elif rel_map is None:
            prof = run_dir / row.relpath
            if not prof.is_file() or prof.stat().st_size <= 0:
                raise AssertionError(
                    f"[{scenario}:{row.relpath}] missing or empty profile"
                )


def _index_models_and_slots(p: pathlib.Path) -> list[tuple[str, str]]:
    """Parse ``(model_number, profile_number)`` from ``profiles.index``."""
    lines = p.read_text(encoding="utf-8").splitlines()[1:]
    return [(ln.split()[0], ln.split()[2]) for ln in lines if ln.strip()]


def _set_max_model_number(inlist: pathlib.Path, new_val: int) -> str:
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


def _patch_binary_max_model_number(
    toml_txt: str, max_model_number: int | None
) -> str:
    """Set or omit ``max_model_number`` in ``[binary.star1.controls]``."""
    cleaned = re.sub(
        r"^[ \t]*max_model_number[ \t]*=[ \t]*\d+[ \t]*\n",
        "",
        toml_txt,
        flags=re.M,
    )
    if max_model_number is None:
        return cleaned
    updated, count = re.subn(
        r"(\[binary\.star1\.controls\][ \t]*\n)",
        rf"\1max_model_number = {max_model_number}\n",
        cleaned,
        count=1,
    )
    if count != 1:
        raise AssertionError("[binary.star1.controls] not found in spyres.toml")
    return updated


def check_single_stage_star(
    mesa_dir: pathlib.Path,
    root: pathlib.Path,
    manifest_rows: list[ManifestRow],
) -> None:
    """Check ``star/make_brown_dwarf`` vs MESA ``./re`` and uninterrupted."""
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

    orig1 = _set_max_model_number(re1_case / "inlist_make_brown_dwarf", 100)
    _, rc = run_cli.run_config(
        re1_case,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert (re1_case / "photos" / "x100").is_file()
    assert not (re1_case / "final.mod").exists()
    (re1_case / "inlist_make_brown_dwarf").write_text(orig1, encoding="utf-8")
    _, rc = run_cli.run_config(
        re1_case,
        restart="x100",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    orig2 = _set_max_model_number(re2_case / "inlist_make_brown_dwarf", 100)
    _, rc = run_cli.run_config(
        re2_case,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert (re2_case / "photos" / "x100").is_file()
    _set_max_model_number(re2_case / "inlist_make_brown_dwarf", 200)
    _, rc = run_cli.run_config(
        re2_case,
        restart="x100",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert (re2_case / "photos" / "x200").is_file()
    assert not (re2_case / "final.mod").exists()
    (re2_case / "inlist_make_brown_dwarf").write_text(orig2, encoding="utf-8")
    _, rc = run_cli.run_config(
        re2_case,
        restart="",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    _assert_scenario_matches_mesa(
        "make_brown_dwarf_re1", re1_case, manifest_rows
    )
    _assert_scenario_matches_mesa(
        "make_brown_dwarf_re2", re2_case, manifest_rows
    )
    rels = ["LOGS/history.data", "final.mod"]
    _assert_files_byte_identical(
        full_case, re1_case, rels, label="make_brown_dwarf_re1_self"
    )
    _assert_files_byte_identical(
        full_case, re2_case, rels, label="make_brown_dwarf_re2_self"
    )


def check_multi_stage_star(
    mesa_dir: pathlib.Path,
    root: pathlib.Path,
    manifest_rows: list[ManifestRow],
) -> None:
    """Check 3-stage ``star/make_planets`` vs MESA ``./re`` and self."""
    full_case = _copy_case(mesa_dir, "star", "make_planets", root / "full")
    s1_only = _copy_case(mesa_dir, "star", "make_planets", root / "s1_only")
    re1_case = _copy_case(mesa_dir, "star", "make_planets", root / "re1")
    re3_1 = _copy_case(mesa_dir, "star", "make_planets", root / "re3_1")
    re3_2 = _copy_case(mesa_dir, "star", "make_planets", root / "re3_2")

    _, rc = run_cli.run_config(
        full_case,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    # Stage-1 standalone oracle check (captures stage1/LOGS/* before stage 2).
    shutil.copy2(s1_only / "inlist_create_header", s1_only / "inlist")
    (s1_only / "rn").write_text(
        "#!/usr/bin/env bash\ndo_one inlist_create_header "
        "planet_create_0.9685_MJ_2.0_RJ.mod\n",
        encoding="utf-8",
    )
    orig_s1_only = _set_max_model_number(s1_only / "inlist_create", 50)
    _, rc = run_cli.run_config(
        s1_only,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert (s1_only / "photos" / "x050").is_file()
    (s1_only / "inlist_create").write_text(orig_s1_only, encoding="utf-8")
    _, rc = run_cli.run_config(
        s1_only,
        restart="x050",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    _assert_scenario_matches_mesa(
        "make_planets_stage1_re1",
        s1_only,
        manifest_rows,
        rel_map={
            "stage1/LOGS/history.data": "LOGS/history.data",
            "stage1/LOGS/profiles.index": "LOGS/profiles.index",
            "stage1/planet_create_0.9685_MJ_2.0_RJ.mod": (
                "planet_create_0.9685_MJ_2.0_RJ.mod"
            ),
        },
    )

    # Full 3-stage run interrupted in stage 1 at model 50.
    orig_create = _set_max_model_number(re1_case / "inlist_create", 50)
    _, rc = run_cli.run_config(
        re1_case,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert (re1_case / "photos" / "x050").is_file()
    assert not (re1_case / "planet_create_0.9685_MJ_2.0_RJ.mod").exists()
    (re1_case / "inlist_create").write_text(orig_create, encoding="utf-8")
    _, rc = run_cli.run_config(
        re1_case,
        restart="x050",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    _assert_scenario_matches_mesa(
        "make_planets_stage1_re1",
        re1_case,
        manifest_rows,
        rel_map={
            "LOGS/history.data": "LOGS/history.data",
            "LOGS/profiles.index": "LOGS/profiles.index",
            "planet_evolve_1.0_MJ_10.0_ME_2.0_RJ.mod": (
                "planet_evolve_1.0_MJ_10.0_ME_2.0_RJ.mod"
            ),
        },
    )

    # Stage-3 single interrupt at model 100.
    orig_ev1 = _set_max_model_number(re3_1 / "inlist_evolve", 100)
    _, rc = run_cli.run_config(
        re3_1,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert (re3_1 / "photos" / "x100").is_file()
    assert not (re3_1 / "planet_evolve_1.0_MJ_10.0_ME_2.0_RJ.mod").exists()
    (re3_1 / "inlist_evolve").write_text(orig_ev1, encoding="utf-8")
    _, rc = run_cli.run_config(
        re3_1,
        restart="x100",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    _assert_scenario_matches_mesa(
        "make_planets_stage3_re1", re3_1, manifest_rows
    )

    # Stage-3 double interrupt at models 50 and 100.
    orig_ev2 = _set_max_model_number(re3_2 / "inlist_evolve", 50)
    _, rc = run_cli.run_config(
        re3_2,
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert (re3_2 / "photos" / "x050").is_file()
    _set_max_model_number(re3_2 / "inlist_evolve", 100)
    _, rc = run_cli.run_config(
        re3_2,
        restart="x050",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert (re3_2 / "photos" / "x100").is_file()
    assert not (re3_2 / "planet_evolve_1.0_MJ_10.0_ME_2.0_RJ.mod").exists()
    (re3_2 / "inlist_evolve").write_text(orig_ev2, encoding="utf-8")
    _, rc = run_cli.run_config(
        re3_2,
        restart="",
        mesa_dir=mesa_dir,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    _assert_scenario_matches_mesa(
        "make_planets_stage3_re2", re3_2, manifest_rows
    )

    rels = [
        "LOGS/history.data",
        "planet_evolve_1.0_MJ_10.0_ME_2.0_RJ.mod",
    ]
    _assert_files_byte_identical(
        full_case, re1_case, rels, label="make_planets_stage1_self"
    )
    _assert_files_byte_identical(
        full_case, re3_1, rels, label="make_planets_stage3_re1_self"
    )
    _assert_files_byte_identical(
        full_case, re3_2, rels, label="make_planets_stage3_re2_self"
    )


def check_binary(
    mesa_dir: pathlib.Path,
    root: pathlib.Path,
    manifest_rows: list[ManifestRow],
) -> None:
    """Check ``binary/jdot_gr_check`` vs MESA ``./re`` and uninterrupted."""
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

    extras_paths = [REPO_ROOT]
    (full_case / "spyres.toml").write_text(toml_txt, encoding="utf-8")
    _, rc = run_cli.run_config(
        full_case,
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    (re1_case / "spyres.toml").write_text(
        _patch_binary_max_model_number(toml_txt, 50), encoding="utf-8"
    )
    _, rc = run_cli.run_config(
        re1_case,
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    assert (re1_case / "photos" / "b_x050").is_file()
    assert (re1_case / "photos" / "1_x050").is_file()
    (re1_case / "spyres.toml").write_text(
        _patch_binary_max_model_number(toml_txt, None), encoding="utf-8"
    )
    _, rc = run_cli.run_config(
        re1_case,
        restart="x050",
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    (re2_case / "spyres.toml").write_text(
        _patch_binary_max_model_number(toml_txt, 50), encoding="utf-8"
    )
    _, rc = run_cli.run_config(
        re2_case,
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    (re2_case / "spyres.toml").write_text(
        _patch_binary_max_model_number(toml_txt, 100), encoding="utf-8"
    )
    _, rc = run_cli.run_config(
        re2_case,
        restart="x050",
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    assert (re2_case / "photos" / "b_x100").is_file()
    assert (re2_case / "photos" / "1_x100").is_file()
    (re2_case / "spyres.toml").write_text(
        _patch_binary_max_model_number(toml_txt, None), encoding="utf-8"
    )
    _, rc = run_cli.run_config(
        re2_case,
        restart="",
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    # Extra self-consistency: periodic photo (`max_steps=50`) vs uninterrupted.
    # `full_case` runs 231 steps without a terminating `max_model_number`.
    self_case = _copy_case(mesa_dir, "binary", "jdot_gr_check", root / "self")
    (self_case / "spyres.toml").write_text(toml_txt, encoding="utf-8")
    _, rc = run_cli.run_config(
        self_case,
        max_steps=50,
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0
    _, rc = run_cli.run_config(
        self_case,
        restart="",
        extras_paths=extras_paths,
        numerics_mode="strict",
        quiet_warnings=True,
    )
    assert rc == 0

    _assert_scenario_matches_mesa("jdot_gr_check_re1", re1_case, manifest_rows)
    _assert_scenario_matches_mesa("jdot_gr_check_re2", re2_case, manifest_rows)
    rels = ["binary_history.data", "LOGS1/history.data", "final.mod"]
    _assert_files_byte_identical(
        full_case, self_case, rels, label="jdot_gr_check_self"
    )
    assert _index_models_and_slots(
        full_case / "LOGS1/profiles.index"
    ) == _index_models_and_slots(self_case / "LOGS1/profiles.index")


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
    manifest_rows = _verify_oracle_manifest()
    print(
        f"verified {sum(1 for r in manifest_rows if r.committed)} committed "
        f"MESA 26.4.1 oracle files",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="spyres_re_check_") as tmp:
        root = pathlib.Path(tmp)
        checks: list[tuple[str, Callable[[pathlib.Path], None]]] = [
            (
                "single_stage_star",
                lambda d: check_single_stage_star(mesa_dir, d, manifest_rows),
            ),
            (
                "multi_stage_star",
                lambda d: check_multi_stage_star(mesa_dir, d, manifest_rows),
            ),
            (
                "binary",
                lambda d: check_binary(mesa_dir, d, manifest_rows),
            ),
            (
                "trace_cli",
                lambda d: check_trace_cli(mesa_dir, d),
            ),
        ]
        for label, fn in checks:
            print(f"checking {label}...", flush=True)
            fn(root / label)
            print(f"PASS {label}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
