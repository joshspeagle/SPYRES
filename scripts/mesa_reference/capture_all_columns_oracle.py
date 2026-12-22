#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture MESA 26.4.1 reference outputs for 606 unexercised columns (#2004).

Copies ``star/test_suite/1.5M_with_diffusion`` and
``binary/test_suite/evolve_both_stars`` into a scratch directory (never
mutating ``$MESA_DIR``), enables every unexercised ``history``, ``profile``,
and ``binary_history`` column from ``benchmarks/migration_map/columns.toml``,
builds and runs both cases for a bounded 3-model evolution, and stores compact
pinned reference TSV snapshots plus a JSON manifest under ``--out-dir``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tomllib
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
COLUMNS_TOML: pathlib.Path = (
    REPO_ROOT / "benchmarks" / "migration_map" / "columns.toml"
)
DEFAULT_OUT_DIR: pathlib.Path = (
    REPO_ROOT / "benchmarks" / "fortran_mesa" / "all_columns_oracle"
)

STAR_CASE = "1.5M_with_diffusion"
STAR_INLIST = "inlist_1.5M_with_diffusion"
VFLAG_STAR_CASE = "wd_stable_h_burn"
VFLAG_STAR_INLIST = "inlist_wd_stable_h_burn"
BINARY_CASE = "evolve_both_stars"
MAX_MODEL_NUMBER = 3

# Concrete valid arguments for directive and prefix rows in columns.toml.
HISTORY_DIRECTIVE_LINES: dict[str, str] = {
    "add_average_abundances": "add_average_abundances",
    "add_bc": "add_bc",
    "add_eps_neu_rates": "add_eps_neu_rates",
    "add_eps_nuc_rates": "add_eps_nuc_rates",
    "add_log_average_abundances": "add_log_average_abundances",
    "add_log_center_abundances": "add_log_center_abundances",
    "add_log_lum_band": "add_log_lum_band",
    "add_log_surface_abundances": "add_log_surface_abundances",
    "add_log_total_mass": "add_log_total_mass",
    "add_lum_band": "add_lum_band",
    "add_raw_rates": "add_raw_rates",
    "add_screened_rates": "add_screened_rates",
    "burn_relr_regions": "burn_relr_regions 2",
    "include": "include 'extra_history_columns.list'",
}
HISTORY_PREFIX_LINES: dict[str, str] = {
    "abs_mag": "abs_mag V",
    "average": "average h1",
    "bc": "bc V",
    "cz_log_xa": "cz_log_xa h1",
    "cz_top_log_xa": "cz_top_log_xa h1",
    "eps_neu_rate": "eps_neu_rate rpp_to_he3",
    "eps_nuc_rate": "eps_nuc_rate rpp_to_he3",
    "log_center": "log_center h1",
    "log_lum_band": "log_lum_band V",
    "log_surface": "log_surface h1",
    "log_total_mass": "log_total_mass h1",
    "lum_band": "lum_band V",
    "max_eps_nuc_log_xa": "max_eps_nuc_log_xa h1",
    "raw_rate": "raw_rate rpp_to_he3",
    "screened_rate": "screened_rate rpp_to_he3",
}
PROFILE_DIRECTIVE_LINES: dict[str, str] = {
    "add_eps_neu_rates": "add_eps_neu_rates",
    "add_eps_nuc_rates": "add_eps_nuc_rates",
    "add_raw_rates": "add_raw_rates",
    "add_screened_rates": "add_screened_rates",
    "include": "include 'extra_profile_columns.list'",
}
PROFILE_PREFIX_LINES: dict[str, str] = {
    "diffusion_D": "diffusion_D h1",
    "diffusion_dX": "diffusion_dX h1",
    "eps_neu_rate": "eps_neu_rate rpp_to_he3",
    "eps_nuc_rate": "eps_nuc_rate rpp_to_he3",
    "extra": "extra 1",
    "extra_diffusion_factor": "extra_diffusion_factor h1",
    "ionization": "ionization he4",
    "log": "log h1",
    "log_concentration": "log_concentration h1",
    "log_g_rad": "log_g_rad h1",
    "raw_rate": "raw_rate rpp_to_he3",
    "screened_rate": "screened_rate rpp_to_he3",
    "typical_charge": "typical_charge he4",
    "v_rad": "v_rad h1",
    "xadot": "xadot h1",
    "xaprev": "xaprev h1",
}
BINARY_DIRECTIVE_LINES: dict[str, str] = {
    "include": "include 'extra_binary_history_columns.list'",
}

# Columns omitted from a list only when explicitly skipped via flag.
SKIP_DEFAULT: frozenset[str] = frozenset()


def _load_target_rows() -> dict[str, list[dict[str, Any]]]:
    data = tomllib.loads(COLUMNS_TOML.read_text(encoding="utf-8"))
    by_table: dict[str, list[dict[str, Any]]] = {
        "history": [],
        "profile": [],
        "binary_history": [],
    }
    summary_path = DEFAULT_OUT_DIR / "comparison_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        target_names: set[str] = (
            set(summary.get("matched_columns", []))
            | set(summary.get("mismatches", {}))
            | set(summary.get("upstream_stubbed_color_prefixes", []))
            | set(summary.get("fail_closed_unset_inputs", {}))
            | set(summary.get("wall_clock_non_deterministic", {}))
            | set(summary.get("header_items_omitted_when_zero", {}))
        )
        for row in data["rows"]:
            full_name = str(row.get("mesa_name", ""))
            if full_name in target_names:
                table = full_name.split(":", 1)[0]
                if table in by_table:
                    by_table[table].append(row)
        return by_table
    for row in data["rows"]:
        if row.get("status") == "ported" and "not exercised" in row.get(
            "evidence", ""
        ):
            table = str(row["mesa_name"]).split(":", 1)[0]
            if table in by_table:
                by_table[table].append(row)
    return by_table


def _build_column_lines(
    table: str,
    rows: list[dict[str, Any]],
    *,
    skip: frozenset[str] = SKIP_DEFAULT,
) -> tuple[list[str], list[str]]:
    if table == "history":
        base = ["model_number", "star_age"]
        dmap, pmap = HISTORY_DIRECTIVE_LINES, HISTORY_PREFIX_LINES
    elif table == "profile":
        base = ["zone", "mass"]
        dmap, pmap = PROFILE_DIRECTIVE_LINES, PROFILE_PREFIX_LINES
    else:
        base = ["model_number", "age"]
        dmap, pmap = BINARY_DIRECTIVE_LINES, {}

    lines = list(base)
    skipped: list[str] = []
    for row in rows:
        full_name = str(row["mesa_name"])
        short = full_name.split(":", 1)[1]
        if full_name in skip or short in skip:
            skipped.append(full_name)
            continue
        tr = str(row["transform"])
        if tr.startswith("header_item"):
            continue
        if tr.startswith("directive:"):
            lines.append(dmap[short])
        elif tr.startswith("prefix:"):
            lines.append(pmap[short])
        else:
            lines.append(short)
    return lines, skipped


def _patch_inlist_controls(
    inlist_path: pathlib.Path,
    replacements: dict[str, str],
    additions: dict[str, list[str]] | None = None,
) -> None:
    text = inlist_path.read_text(encoding="utf-8")
    out_lines: list[str] = []
    seen: set[str] = set()
    cur_sec = ""
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("&"):
            cur_sec = stripped[1:].split()[0].lower()
            out_lines.append(line)
            continue
        if stripped.startswith("/") and additions and cur_sec in additions:
            for add_key, add_line in [
                (a.split("=", 1)[0].strip().lower(), a)
                for a in additions[cur_sec]
            ]:
                if add_key not in seen:
                    out_lines.append(f"   {add_line}\n")
                    seen.add(add_key)
            cur_sec = ""
            out_lines.append(line)
            continue
        replaced = False
        low = stripped.lower()
        for key, val_line in replacements.items():
            if low.startswith(f"{key} ") or low.startswith(f"{key}="):
                out_lines.append(f"   {val_line}\n")
                seen.add(key)
                replaced = True
                break
        if not replaced:
            out_lines.append(line)
    inlist_path.write_text("".join(out_lines), encoding="utf-8")


def prepare_star_work(
    mesa_dir: pathlib.Path,
    work_dir: pathlib.Path,
    rows: list[dict[str, Any]],
    *,
    skip: frozenset[str] = SKIP_DEFAULT,
    enable_colors: bool = True,
) -> list[str]:
    """Stage star work dir with all target history/profile columns enabled."""
    src = mesa_dir / "star" / "test_suite" / STAR_CASE
    if work_dir.exists():
        shutil.rmtree(work_dir)
    shutil.copytree(src, work_dir)
    h_rows = [r for r in rows if r["mesa_name"].startswith("history:")]
    p_rows = [r for r in rows if r["mesa_name"].startswith("profile:")]
    h_lines, h_skip = _build_column_lines("history", h_rows, skip=skip)
    p_lines, p_skip = _build_column_lines("profile", p_rows, skip=skip)

    (work_dir / "extra_history_columns.list").write_text(
        "num_zones\n", encoding="utf-8"
    )
    (work_dir / "extra_profile_columns.list").write_text(
        "logT\n", encoding="utf-8"
    )
    (work_dir / "history_columns.list").write_text(
        "\n".join(h_lines) + "\n", encoding="utf-8"
    )
    (work_dir / "profile_columns.list").write_text(
        "\n".join(p_lines) + "\n", encoding="utf-8"
    )
    additions: dict[str, list[str]] = {
        "star_job": [
            "history_columns_file = 'history_columns.list'",
            "profile_columns_file = 'profile_columns.list'",
        ],
        "controls": [
            f"max_model_number = {MAX_MODEL_NUMBER}",
            "history_interval = 1",
            "profile_interval = 1",
            "write_profiles_flag = .true.",
            "max_num_profile_models = 10",
            "zero_when_allocate = .true.",
        ],
    }
    inlist_p = work_dir / STAR_INLIST
    _patch_inlist_controls(
        inlist_p,
        {
            "pgstar_flag": "pgstar_flag = .false.",
            "save_pgstar_files_when_terminate": (
                "save_pgstar_files_when_terminate = .false."
            ),
            "max_model_number": f"max_model_number = {MAX_MODEL_NUMBER}",
            "history_interval": "history_interval = 1",
            "profile_interval": "profile_interval = 1",
            "write_profiles_flag": "write_profiles_flag = .true.",
            "max_num_profile_models": "max_num_profile_models = 10",
            "zero_when_allocate": "zero_when_allocate = .true.",
            "required_termination_code_string": (
                "required_termination_code_string = ''"
            ),
        },
        additions=additions,
    )
    if enable_colors:
        hdr_p = work_dir / f"{STAR_INLIST}_header"
        if hdr_p.is_file():
            htxt = hdr_p.read_text(encoding="utf-8")
            if "&colors" not in htxt.lower():
                htxt = (
                    htxt
                    + "\n&colors\n"
                    + "   read_extra_colors_inlist(1) = .true.\n"
                    + f"   extra_colors_inlist_name(1) = '{STAR_INLIST}'\n"
                    + "/\n"
                )
                hdr_p.write_text(htxt, encoding="utf-8")
        txt = inlist_p.read_text(encoding="utf-8")
        if "&colors" not in txt.lower():
            txt = (
                txt
                + "\n&colors\n"
                + "   use_colors = .true.\n"
                + "   make_csv = .false.\n"
                + "   instrument = 'data/colors_data/filters/Generic/Johnson'\n"
                + "   stellar_atm = 'data/colors_data/stellar_models/"
                + "Kurucz2003all/'\n"
                + "   vega_sed = 'data/colors_data/stellar_models/"
                + "vega_flam.csv'\n"
                + "   mag_system = 'Vega'\n"
                + "/\n"
            )
            inlist_p.write_text(txt, encoding="utf-8")
    return h_skip + p_skip


def prepare_vflag_star_work(
    mesa_dir: pathlib.Path,
    work_dir: pathlib.Path,
) -> None:
    """Stage ``v_flag = .true.`` star work dir for nonzero ``grav_eff``."""
    src = mesa_dir / "star" / "test_suite" / VFLAG_STAR_CASE
    if work_dir.exists():
        shutil.rmtree(work_dir)
    shutil.copytree(src, work_dir)
    (work_dir / "history_columns.list").write_text(
        "model_number\nstar_age\n", encoding="utf-8"
    )
    (work_dir / "profile_columns.list").write_text(
        "zone\nmass\ngrav_eff\ngrav\nv_kms\n", encoding="utf-8"
    )
    _patch_inlist_controls(
        work_dir / VFLAG_STAR_INLIST,
        {
            "pgstar_flag": "pgstar_flag = .false.",
            "required_termination_code_string": (
                "required_termination_code_string = ''"
            ),
            "max_model_number": f"max_model_number = {MAX_MODEL_NUMBER}",
            "profile_interval": "profile_interval = 1",
            "write_profiles_flag": "write_profiles_flag = .true.",
            "max_num_profile_models": "max_num_profile_models = 10",
        },
        additions={
            "star_job": [
                "history_columns_file = 'history_columns.list'",
                "profile_columns_file = 'profile_columns.list'",
            ],
            "controls": [
                f"max_model_number = {MAX_MODEL_NUMBER}",
                "profile_interval = 1",
                "write_profiles_flag = .true.",
                "max_num_profile_models = 10",
            ],
        },
    )


def prepare_binary_work(
    mesa_dir: pathlib.Path,
    work_dir: pathlib.Path,
    rows: list[dict[str, Any]],
    *,
    skip: frozenset[str] = SKIP_DEFAULT,
) -> list[str]:
    """Stage binary work dir with all target binary_history columns enabled."""
    src = mesa_dir / "binary" / "test_suite" / BINARY_CASE
    if work_dir.exists():
        shutil.rmtree(work_dir)
    shutil.copytree(src, work_dir)
    b_lines, b_skip = _build_column_lines("binary_history", rows, skip=skip)
    (work_dir / "extra_binary_history_columns.list").write_text(
        "period_days\n", encoding="utf-8"
    )
    (work_dir / "binary_history_columns.list").write_text(
        "\n".join(b_lines) + "\n", encoding="utf-8"
    )
    _patch_inlist_controls(
        work_dir / "inlist_project",
        {
            "binary_history_columns_file": (
                "binary_history_columns_file = 'binary_history_columns.list'"
            ),
            "history_interval": "history_interval = 1",
            "pgbinary_flag": "pgbinary_flag = .false.",
        },
        additions={
            "binary_job": [
                "binary_history_columns_file = 'binary_history_columns.list'"
            ],
            "binary_controls": [
                "history_interval = 1",
                "log_directory = 'LOGS'",
                "history_name = 'binary_history.data'",
            ],
        },
    )
    for comp in ("inlist1", "inlist2"):
        p = work_dir / comp
        if p.is_file():
            _patch_inlist_controls(
                p,
                {
                    "max_model_number": (
                        f"max_model_number = {MAX_MODEL_NUMBER}"
                    ),
                    "pgstar_flag": "pgstar_flag = .false.",
                },
                additions={
                    "controls": [f"max_model_number = {MAX_MODEL_NUMBER}"]
                },
            )
    return b_skip


def _run_mesa_work(
    work_dir: pathlib.Path,
    mesa_dir: pathlib.Path,
    mesasdk_root: pathlib.Path,
) -> tuple[int, str]:
    env = dict(os.environ)
    env["MESA_DIR"] = str(mesa_dir)
    env["MESASDK_ROOT"] = str(mesasdk_root)
    env["OMP_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["MESA_SKIP_OPTIONAL"] = "t"
    mk_cmd = [
        "bash",
        "-c",
        (
            f'source "{SCRIPT_DIR / "env_mesa.sh"}" && '
            'cd "$1" && make -C make MESA_DIR="$MESA_DIR"'
        ),
        "_",
        str(work_dir),
    ]
    mk = subprocess.run(mk_cmd, env=env, capture_output=True, text=True)
    if mk.returncode != 0:
        return mk.returncode, f"BUILD FAILED:\n{mk.stdout}\n{mk.stderr}"
    rn_cmd = [
        "bash",
        "-c",
        (f'source "{SCRIPT_DIR / "env_mesa.sh"}" && cd "$1" && ./rn'),
        "_",
        str(work_dir),
    ]
    rn = subprocess.run(rn_cmd, env=env, capture_output=True, text=True)
    return rn.returncode, f"{rn.stdout}\n{rn.stderr}"


SCRIPT_DIR: pathlib.Path = pathlib.Path(__file__).resolve().parent


def _parse_mesa_table(
    path: pathlib.Path,
) -> tuple[dict[str, str], list[str], list[list[str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    # Lines 2/3 hold header names/values; lines 5/6 hold col nums/names.
    hdr_names = lines[1].split()
    hdr_vals = lines[2].split()
    header = dict(zip(hdr_names, hdr_vals, strict=False))
    cols = lines[5].split()
    rows = [ln.split() for ln in lines[6:] if ln.strip()]
    return header, cols, rows


def _write_compact_tsv(
    src_path: pathlib.Path,
    dst_path: pathlib.Path,
    *,
    sample_indices: list[int] | None = None,
) -> str:
    header, cols, rows = _parse_mesa_table(src_path)
    picked = (
        rows
        if sample_indices is None
        else [rows[i] for i in sample_indices if 0 <= i < len(rows)]
    )
    out = [
        f"# header_json\t{json.dumps(header, sort_keys=True)}",
        "\t".join(cols),
    ]
    for r in picked:
        out.append("\t".join(r))
    text = "\n".join(out) + "\n"
    dst_path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Prepare staged work dirs and optionally build/run MESA 26.4.1."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("MESA_DIR", "")),
    )
    ap.add_argument(
        "--mesasdk-root",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("MESASDK_ROOT", "")),
    )
    ap.add_argument(
        "--scratch-dir",
        type=pathlib.Path,
        required=True,
    )
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR,
    )
    ap.add_argument(
        "--prepare-only",
        action="store_true",
    )
    ap.add_argument(
        "--skip",
        action="append",
        default=[],
        help="Column name to skip (repeatable).",
    )
    ap.add_argument(
        "--no-colors",
        action="store_true",
    )
    ns = ap.parse_args(argv)
    by_table = _load_target_rows()
    skip = frozenset(ns.skip)
    star_work = ns.scratch_dir / "star_all_cols"
    vflag_work = ns.scratch_dir / "star_vflag_grav_eff"
    bin_work = ns.scratch_dir / "binary_all_cols"
    ns.scratch_dir.mkdir(parents=True, exist_ok=True)
    star_skipped = prepare_star_work(
        ns.mesa_dir,
        star_work,
        by_table["history"] + by_table["profile"],
        skip=skip,
        enable_colors=not ns.no_colors,
    )
    prepare_vflag_star_work(ns.mesa_dir, vflag_work)
    bin_skipped = prepare_binary_work(
        ns.mesa_dir,
        bin_work,
        by_table["binary_history"],
        skip=skip,
    )
    print(
        f"Prepared star_work={star_work} (skipped={len(star_skipped)}), "
        f"vflag_work={vflag_work}, bin_work={bin_work} "
        f"(skipped={len(bin_skipped)})"
    )
    if ns.prepare_only:
        return 0

    s_rc, s_log = _run_mesa_work(star_work, ns.mesa_dir, ns.mesasdk_root)
    (ns.scratch_dir / "star.log").write_text(s_log, encoding="utf-8")
    print(f"star rc={s_rc} log={ns.scratch_dir / 'star.log'}")
    v_rc, v_log = _run_mesa_work(vflag_work, ns.mesa_dir, ns.mesasdk_root)
    (ns.scratch_dir / "vflag.log").write_text(v_log, encoding="utf-8")
    print(f"vflag rc={v_rc} log={ns.scratch_dir / 'vflag.log'}")
    b_rc, b_log = _run_mesa_work(bin_work, ns.mesa_dir, ns.mesasdk_root)
    (ns.scratch_dir / "binary.log").write_text(b_log, encoding="utf-8")
    print(f"binary rc={b_rc} log={ns.scratch_dir / 'binary.log'}")
    if s_rc != 0 or v_rc != 0 or b_rc != 0:
        return 1

    ns.out_dir.mkdir(parents=True, exist_ok=True)
    h_src = star_work / "LOGS" / "history.data"
    profs = sorted((star_work / "LOGS").glob("profile*.data"))
    v_profs = sorted((vflag_work / "LOGS").glob("profile*.data"))
    b_src = bin_work / "LOGS" / "binary_history.data"
    if not h_src.is_file() or not profs or not v_profs or not b_src.is_file():
        print(
            f"Missing outputs: hist={h_src.is_file()} profs={len(profs)} "
            f"v_profs={len(v_profs)} bin={b_src.is_file()}",
            file=sys.stderr,
        )
        return 1
    p_src = profs[-1]
    vp_src = v_profs[-1]
    _, _, p_rows = _parse_mesa_table(p_src)
    nz = len(p_rows)
    sample_idx = sorted({0, nz // 4, nz // 2, (3 * nz) // 4, max(nz - 1, 0)})
    _, _, vp_rows = _parse_mesa_table(vp_src)
    vnz = len(vp_rows)
    v_sample_idx = sorted(
        {0, vnz // 4, vnz // 2, (3 * vnz) // 4, max(vnz - 1, 0)}
    )
    meta = {
        "schema_version": 1,
        "mesa_release": "26.4.1",
        "star_case": STAR_CASE,
        "star_zero_when_allocate": True,
        "vflag_star_case": VFLAG_STAR_CASE,
        "vflag_profile_source": vp_src.name,
        "vflag_profile_nz": vnz,
        "vflag_profile_sample_indices": v_sample_idx,
        "binary_case": BINARY_CASE,
        "max_model_number": MAX_MODEL_NUMBER,
        "profile_source": p_src.name,
        "profile_nz": nz,
        "profile_sample_indices": sample_idx,
        "skipped": sorted(star_skipped + bin_skipped),
        "files": {
            "history.tsv": _write_compact_tsv(
                h_src, ns.out_dir / "history.tsv"
            ),
            "profile_sample.tsv": _write_compact_tsv(
                p_src,
                ns.out_dir / "profile_sample.tsv",
                sample_indices=sample_idx,
            ),
            "vflag_profile_sample.tsv": _write_compact_tsv(
                vp_src,
                ns.out_dir / "vflag_profile_sample.tsv",
                sample_indices=v_sample_idx,
            ),
            "binary_history.tsv": _write_compact_tsv(
                b_src, ns.out_dir / "binary_history.tsv"
            ),
        },
    }
    (ns.out_dir / "manifest.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote reference outputs to {ns.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
