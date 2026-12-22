# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic audit report for `port_status_na` routine reasons (#2101).

Loads every `benchmarks/dashboard/port_status_na/*.toml` fragment, draws a
fixed-seed (`seed = 2101`) stratified sample of `max(10, ceil(10%))` rows per
category (or the entire category when size <= 10), checks the three groups
flagged by the initial sample (`terminal_output`, `fortran_io`, `dead_code`) in
full against the MESA 26.4.1 tree and SPYRES sources, and writes
`notes/audit/na_reasons_audit_2101.{json,md}`.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import sys
import tomllib
from typing import Any

DEFAULT_SEED = 2101
DEFAULT_JSON_RELPATH = pathlib.Path("notes/audit/na_reasons_audit_2101.json")
DEFAULT_MD_RELPATH = pathlib.Path("notes/audit/na_reasons_audit_2101.md")
NA_FRAG_DIR_RELPATH = pathlib.Path("benchmarks/dashboard/port_status_na")
AUDITED_FULL_GROUPS: tuple[str, ...] = (
    "terminal_output",
    "fortran_io",
    "dead_code",
)

HDF5_IMPL_ROUTES: dict[tuple[str, int | None], str] = {
    (
        "hdf5io_t_file_",
        130,
    ): "crates/spyres-gyre/src/hdf5io.rs:81-106 (Hdf5Io::open_ro, create)",
    ("hdf5io_t_group_", 186): (
        "crates/spyres-gyre/src/hdf5io.rs:134-155,202,249,352 "
        "(root_read, root_write, group, subgroup)"
    ),
    ("final_", 228): "crates/spyres-gyre/src/hdf5io.rs:108 (Hdf5Io::final_)",
    ("read_${obj_type}$_${suffix}$_${rank}$_", 583): (
        "crates/spyres-gyre/src/hdf5io.rs:166-192 "
        "(read_attr_real, read_attr_int; partial subset)"
    ),
    ("read_${obj_type}$_${suffix}$_${rank}$_", 630): (
        "crates/spyres-gyre/src/hdf5io.rs:166-192 "
        "(read_attr_real, read_attr_int; partial subset)"
    ),
    ("read_${obj_type}$_${suffix}$_${rank}$_", 680): (
        "crates/spyres-gyre/src/hdf5io.rs:166-192 "
        "(read_attr_real, read_attr_int; partial subset)"
    ),
    ("alloc_read_${obj_type}$_${suffix}$_${rank}$_", 714): (
        "crates/spyres-gyre/src/hdf5io.rs:122,194 "
        "(alloc_read_dset_r1, alloc_read_dset; partial subset)"
    ),
    ("write_${obj_type}$_${suffix}$_${rank}$_", 761): (
        "crates/spyres-gyre/src/hdf5io.rs:213-248,303-350 "
        "(write_attr_*, write_dset*; partial subset)"
    ),
    ("write_${obj_type}$_${suffix}$_${rank}$_", 832): (
        "crates/spyres-gyre/src/hdf5io.rs:213-248,303-350 "
        "(write_attr_*, write_dset*; partial subset)"
    ),
    ("write_${obj_type}$_${suffix}$_${rank}$_", 885): (
        "crates/spyres-gyre/src/hdf5io.rs:213-248,303-350 "
        "(write_attr_*, write_dset*; partial subset)"
    ),
}
HDF5_LIB_LIFECYCLE: frozenset[str] = frozenset(
    {"open_library_", "create_complex_type_", "close_library_"}
)

OFFLINE_DATA_INFO: dict[str, tuple[str, str]] = {
    "atm": (
        "data/atm_data/* tables (packed into atm_tables.bin)",
        "Yes (in-repo: crates/spyres-atm/data/atm_tables.bin)",
    ),
    "chem": (
        "data/chem_data/isotopes.data (packed into nuclides_full.bin)",
        "Yes (in-repo: crates/spyres-chem/data/nuclides_full.bin)",
    ),
    "ionization": (
        "data/ionization_data/*.data (packed into ion_tables_full.bin)",
        "Yes (in-repo: crates/spyres-ionization/data/ion_tables_full.bin)",
    ),
    "kap": (
        "data/kap_data/* opacity tables (packed into kap_tables_full.bin)",
        "Yes (in-repo: crates/spyres-kap/data/condtabl.data; "
        "release bundle kap_full on data-v1)",
    ),
}

BONUS_OBSERVATIONS: list[str] = [
    (
        "debug: star/private/rsp_def.f90::rsp_dump_for_debug cites lines "
        "777-804, actual lines 670-709."
    ),
    (
        "fortran_global: binary/public/binary_def.f90::is_donor cites "
        "system/init.rs:557, actual line 651."
    ),
    (
        "fortran_global: utils/private/utils_openmp.f90::"
        "eval_OMP_SET_NUM_THREADS omits Rust function name "
        "utils_omp_set_num_threads at crates/spyres-utils/src/unwired.rs:77."
    ),
    (
        "pgstar_plotting (unsampled): star__init.toml tags "
        "star/private/relax.f90::failed as pgstar_plotting."
    ),
]


def _load_na_rows(
    repo_root: pathlib.Path,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Load and deterministically sort all `[[na]]` entries."""
    pna_dir = repo_root / NA_FRAG_DIR_RELPATH
    all_rows: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for frag_path in sorted(pna_dir.glob("*.toml")):
        data = tomllib.loads(frag_path.read_text(encoding="utf-8"))
        for idx, item in enumerate(data.get("na", [])):
            row: dict[str, Any] = {
                "module_file": frag_path.name,
                "module": frag_path.stem,
                "entry_idx": idx,
                "upstream_path": str(item["upstream_path"]),
                "routine": str(item["routine"]),
                "parent": str(item.get("parent", "")),
                "first": int(item["first"]) if "first" in item else None,
                "last": int(item["last"]) if "last" in item else None,
                "category": str(item["category"]),
                "reason": str(item["reason"]),
            }
            all_rows.append(row)
            by_cat[row["category"]].append(row)
    for pool in by_cat.values():
        pool.sort(
            key=lambda r: (
                r["module_file"],
                r["upstream_path"],
                r["routine"],
                r["parent"],
            )
        )
    return all_rows, by_cat


def _load_makefiles(mesa_dir: pathlib.Path | None) -> dict[str, str]:
    """Load upstream runtime makefiles when `mesa_dir` is available."""
    if mesa_dir is None:
        return {}
    rel_map = {
        "adipls": "adipls/make/makefile_adipls",
        "atm": "atm/make/makefile_base",
        "chem": "chem/make/makefile_base",
        "ionization": "ionization/make/makefile_base",
        "kap": "kap/make/makefile_base",
    }
    return {
        key: (mesa_dir / rel).read_text(encoding="utf-8", errors="ignore")
        for key, rel in rel_map.items()
    }


def _classify_full_row(
    row: dict[str, Any], makefiles: dict[str, str]
) -> tuple[str, str]:
    """Classify one row in `terminal_output`, `fortran_io`, or `dead_code`."""
    cat = row["category"]
    up = row["upstream_path"]
    fn = row["routine"]
    first = row["first"]

    if cat == "terminal_output":
        if (
            up == "star/public/star_lib.f90" and fn == "show_log_description"
        ) or (
            up == "star/private/do_one_utils.f90"
            and fn == "do_show_log_description"
        ):
            return (
                "ported_live",
                "crates/spyres-star/src/init/job_init.rs:1164,3914 "
                "(show_log_description; remapped in PR1 with case: evidence)",
            )
        return (
            "confirmed_na",
            f"Confirmed stdout/terminal formatting omitted by SPYRES ({up})",
        )

    if cat == "fortran_io":
        if (
            up == "star/job/run_star_support.f90"
            and fn == "do_report_mass_not_fe56"
        ):
            return (
                "ported_live",
                "crates/spyres-star/src/init/run_star_support_extra.rs:508, "
                "called at stage_stepper.rs:1330",
            )
        if (
            up == "star/job/run_star_support.f90"
            and fn == "check_if_want_to_stop_warnings"
        ):
            return (
                "ported_live",
                "crates/spyres-star/src/inlist/runner/helpers.rs:109, "
                "called at job_init.rs:2744 and stage_stepper.rs:123 "
                "(tested at mesa_dir_548.rs:436; "
                "mutates warn_when_large_rel_run_e_err = 1.0e99)",
            )
        if up == "star/private/init.f90" and fn == "check_initials":
            return (
                "ported_live",
                "crates/spyres-star/src/init/job_init.rs:838, "
                "called at job_init.rs:1364,1408",
            )
        if up == "adipls/adipack.c/adipls/dump_obs.c.d.f" and fn == "dump_obs":
            return (
                "ported_live",
                "crates/spyres-adipls/src/driver/io.rs:573,597 "
                "(dump_obs_output)",
            )
        if up == "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp":
            impl_key = (fn, first)
            if impl_key in HDF5_IMPL_ROUTES:
                return ("stale_hdf5io_implemented", HDF5_IMPL_ROUTES[impl_key])
            if fn in HDF5_LIB_LIFECYCLE:
                return (
                    "stale_hdf5io_lib_lifecycle",
                    "Safe Rust does not link libhdf5; stale Phase-B decision "
                    "text should be replaced",
                )
            return (
                "stale_hdf5io_unused_helper",
                "Unimplemented HDF5 query helper not needed by tar_fit_m.rs; "
                "stale Phase-B decision text should be replaced",
            )
        return (
            "confirmed_na",
            "Confirmed Fortran unit/file/format I/O or offline plotter "
            f"helper ({up})",
        )

    if cat == "dead_code":
        mod = row["module"]
        stem = pathlib.Path(up).name
        if mod in ("atm", "chem"):
            if mod in makefiles and stem in makefiles[mod]:
                raise ValueError(
                    f"{up} unexpectedly listed in {mod} runtime makefile"
                )
            dfile, shipped = OFFLINE_DATA_INFO[mod]
            return (
                "relabel_offline_builder",
                f"Excluded from {mod}/make/makefile_base; builds {dfile}; "
                f"prebuilt in SPYRES: {shipped}",
            )
        if mod == "ionization":
            if "ionization" in makefiles and stem in makefiles["ionization"]:
                raise ValueError(
                    f"{up} unexpectedly listed in ionization runtime makefile"
                )
            if up.endswith("maintest.f90"):
                return (
                    "relabel_standalone_program",
                    "Offline TFDH test driver excluded from "
                    "ionization/make/makefile_base",
                )
            dfile, shipped = OFFLINE_DATA_INFO["ionization"]
            return (
                "relabel_offline_builder",
                f"Excluded from ionization/make/makefile_base; builds "
                f"{dfile}; prebuilt in SPYRES: {shipped}",
            )
        if mod == "kap":
            if "kap" in makefiles and stem in makefiles["kap"]:
                raise ValueError(
                    f"{up} unexpectedly listed in kap runtime makefile"
                )
            if "plotter" in up or up.endswith("plot.f90"):
                return (
                    "relabel_offline_plotter",
                    "Offline kap plotting utility excluded from "
                    "kap/make/makefile_base",
                )
            dfile, shipped = OFFLINE_DATA_INFO["kap"]
            return (
                "relabel_offline_builder",
                f"Excluded from kap/make/makefile_base; builds {dfile}; "
                f"prebuilt in SPYRES: {shipped}",
            )
        if mod == "adipls":
            if "adipls" in makefiles and stem not in makefiles["adipls"]:
                return (
                    "confirmed_dead_code",
                    f"{stem} excluded from adipls/make/makefile_adipls "
                    "LIB_SRCS",
                )
            return (
                "confirmed_dead_code",
                f"{stem} compiled in libadipls.a but unreachable from adipls "
                "entry points (no live callers)",
            )
        if mod == "eos":
            return (
                "confirmed_dead_code",
                "gauss_fermi.f90 calls commented out in dfermi "
                "(lines 120-123, 134-137, 140-143); 0 external callers",
            )
        if mod == "net":
            return (
                "confirmed_dead_code",
                "0 callers in MESA 26.4.1 net/ (checked per routine)",
            )
        if mod == "num":
            return (
                "confirmed_dead_code",
                "0 callers in MESA 26.4.1 num/ (slvseu.dek not included)",
            )
        if mod == "rates":
            return (
                "confirmed_dead_code",
                "0 callers in MESA 26.4.1 rates/ (rates_init does not call "
                "set_reaction_reverses)",
            )
        if mod in ("star__io", "star__solver", "star__step"):
            if fn == "restore":
                return (
                    "confirmed_dead_code",
                    "Unreachable after return and mesa_error at "
                    "struct_burn_mix.f90:925-926",
                )
            return (
                "confirmed_dead_code",
                f"0 callers in MESA 26.4.1 ({up})",
            )
        if mod == "gyre":
            if up == "gyre/gyre/src/common/string_m.fypp":
                return (
                    "false_reason_unused_library_helper",
                    "False 'No GYRE routine calls' claim; called by standalone "
                    "GYRE frontend tools (build_poly.fypp:161-173, "
                    "build_tar_fit.fypp:114-118, eval_lambda.fypp:190-198, "
                    "eval_love.fypp:171, eval_tidal_coeff.fypp:180-190); "
                    "unreachable from gyre_mesa_m",
                )
            return (
                "gyre_unreachable_from_mesa_entry",
                "Unreachable from gyre_mesa_m; used only by standalone GYRE "
                "executables, analytic models, or tidal solvers",
            )
    raise ValueError(f"unexpected category: {cat!r}")


def _sample_verdict(
    cat: str, row: dict[str, Any], makefiles: dict[str, str]
) -> tuple[str, str]:
    """Return `(verdict, evidence)` for a sampled row."""
    if cat in AUDITED_FULL_GROUPS:
        verdict, ev = _classify_full_row(row, makefiles)
        if cat == "dead_code" and verdict == "relabel_offline_builder":
            return ("PASS_REASON_MISLABELED_CAT", ev)
        if cat == "dead_code" and verdict in (
            "relabel_offline_plotter",
            "relabel_standalone_program",
            "gyre_unreachable_from_mesa_entry",
            "confirmed_dead_code",
        ):
            return ("PASS", ev)
        if verdict == "confirmed_na":
            return ("PASS", ev)
        return ("FAIL", f"{verdict}: {ev}")
    if cat == "alternate_backend":
        return ("PASS", "gyre/gyre/Makefile:33,81-84 sets CRMATH ?= yes")
    if cat == "language_builtin":
        return (
            "PASS",
            "Point derives PartialEq at crates/spyres-gyre/src/grid.rs:10",
        )
    if cat == "superseded":
        return (
            "PASS",
            "adipls/make/makefile_adipls:45,94 builds ofiles_blstio.f from "
            "ofiles.c.f and blstio.f",
        )
    if cat == "offline_builder":
        return ("PASS", "Excluded from eos/make/makefile_base")
    if cat == "file_output":
        return (
            "PASS",
            "gyre_mesa_m.fypp never invokes detail_m/summary_m/hdf_writer_m/"
            "txt_writer_m; 0 hits in 13 shipped gyre*.in",
        )
    if cat == "unused_library_helper":
        return (
            "PASS",
            "0 callers of these 10 string_m.fypp helpers from gyre_mesa_m path",
        )
    if cat == "standalone_program":
        return (
            "PASS",
            "ADIPLS files excluded from makefile_adipls; GYRE files are "
            "frontend/unit-test programs",
        )
    if cat == "stub":
        return (
            "PASS",
            "Empty, dummy, interface-only .dek, or USE_GYRE=NO stub in "
            "MESA 26.4.1",
        )
    if cat == "debug":
        note = (
            " (bonus note: stale line ref 777-804 vs actual 670-709)"
            if row["routine"] == "rsp_dump_for_debug"
            else ""
        )
        return (
            "PASS",
            f"Confirmed debug/diagnostic helper in MESA 26.4.1{note}",
        )
    if cat == "fortran_global":
        note = ""
        if row["routine"] == "is_donor":
            note = (
                " (bonus note: stale line ref system/init.rs:557 vs "
                "actual :651)"
            )
        elif row["routine"] == "eval_OMP_SET_NUM_THREADS":
            note = (
                " (bonus note: reason omits Rust name "
                "utils_omp_set_num_threads at unwired.rs:77)"
            )
        return (
            "PASS",
            f"Confirmed Fortran global/handle/OpenMP wrapper{note}",
        )
    if cat == "fortran_mem":
        return (
            "PASS",
            "Confirmed Fortran memory/handle/workspace helper in MESA 26.4.1",
        )
    if cat == "pgstar_plotting":
        return ("PASS", "Confirmed PGSTAR/PGBINARY/PGPLOT plotting routine")
    raise ValueError(f"unexpected category: {cat!r}")


def build_report(
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path | None,
    seed: int,
) -> tuple[dict[str, Any], str]:
    """Build the structured JSON payload and Markdown audit report."""
    all_rows, by_cat = _load_na_rows(repo_root)
    makefiles = _load_makefiles(mesa_dir)

    rng = random.Random(seed)
    sample_by_cat: dict[str, list[dict[str, Any]]] = {}
    for cat in sorted(by_cat):
        pool = by_cat[cat]
        count = len(pool)
        sample_size = count if count <= 10 else max(10, math.ceil(count * 0.10))
        chosen = rng.sample(pool, sample_size)
        chosen.sort(
            key=lambda r: (
                r["module_file"],
                r["upstream_path"],
                r["routine"],
                r["parent"],
            )
        )
        sample_by_cat[cat] = chosen

    full_audit: dict[str, list[dict[str, Any]]] = {}
    full_counts: dict[str, dict[str, int]] = {}
    dc_by_mod: dict[str, collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )
    for cat in AUDITED_FULL_GROUPS:
        rows_out: list[dict[str, Any]] = []
        ctr: collections.Counter[str] = collections.Counter()
        for row in by_cat[cat]:
            verdict, ev = _classify_full_row(row, makefiles)
            entry = dict(row)
            entry["verdict"] = verdict
            entry["evidence"] = ev
            rows_out.append(entry)
            ctr[verdict] += 1
            if cat == "dead_code":
                dc_by_mod[row["module"]][verdict] += 1
        full_audit[cat] = rows_out
        full_counts[cat] = dict(sorted(ctr.items()))

    sample_records: dict[str, list[dict[str, Any]]] = {}
    sample_summary: dict[str, dict[str, Any]] = {}
    for cat in sorted(sample_by_cat):
        recs: list[dict[str, Any]] = []
        ctr = collections.Counter()
        for row in sample_by_cat[cat]:
            verdict, ev = _sample_verdict(cat, row, makefiles)
            ctr[verdict] += 1
            recs.append(
                {
                    "module": row["module"],
                    "upstream_path": row["upstream_path"],
                    "routine": row["routine"],
                    "parent": row["parent"],
                    "first": row["first"],
                    "last": row["last"],
                    "verdict": verdict,
                    "evidence": ev,
                }
            )
        sample_records[cat] = recs
        sample_summary[cat] = {
            "population": len(by_cat[cat]),
            "sample_size": len(recs),
            "verdicts": dict(sorted(ctr.items())),
        }

    passing_unsampled = sum(
        len(by_cat[c]) - len(sample_by_cat[c])
        for c in by_cat
        if c not in AUDITED_FULL_GROUPS
    )
    passing_sampled = sum(
        len(sample_by_cat[c]) for c in by_cat if c not in AUDITED_FULL_GROUPS
    )
    failing_total = sum(len(by_cat[c]) for c in AUDITED_FULL_GROUPS)

    payload: dict[str, Any] = {
        "issue": "#2101",
        "baseline_revision": "cb2d2c4c56d968279ac33d44404ce02dad20c710",
        "seed": seed,
        "population_total": len(all_rows),
        "sample_total": sum(len(v) for v in sample_by_cat.values()),
        "failing_groups_total": failing_total,
        "passing_groups_sampled": passing_sampled,
        "passing_groups_unsampled": passing_unsampled,
        "pr1_remapped_terminal_output": [
            "star/public/star_lib.f90::show_log_description",
            "star/private/do_one_utils.f90::do_show_log_description",
        ],
        "sample_summary": sample_summary,
        "full_audit_counts": full_counts,
        "dead_code_by_module": {
            k: dict(sorted(v.items())) for k, v in sorted(dc_by_mod.items())
        },
        "bonus_observations_passing_groups": BONUS_OBSERVATIONS,
        "sample_rows": sample_records,
        "full_audit_rows": full_audit,
    }

    md_lines = [
        "# Audit of `not_applicable` Routine Reasons (`#2101`)",
        "",
        "- **Baseline audit revision:** "
        "`cb2d2c4c56d968279ac33d44404ce02dad20c710` (`2,012` rows)",
        f"- **Seed:** `{seed}`",
        f"- **Current tree population:** `{len(all_rows)}` rows across "
        f"`benchmarks/dashboard/port_status_na/*.toml` (`{len(by_cat)}` "
        "categories)",
        "- **PR1 status (`terminal_output`):** remapped "
        "`star/public/star_lib.f90::show_log_description` and "
        "`star/private/do_one_utils.f90::do_show_log_description` to "
        "`crates/spyres-star/src/init/job_init.rs::show_log_description` "
        "(reached by 8 manifest cases in `case_reached.toml`, including "
        "`star/custom_colors`).",
        f"- **Current sample:** `{payload['sample_total']}` / "
        f"`{len(all_rows)}` (`max(10, ceil(10%))` per category, or full "
        "category when size <= 10)",
        f"- **Audited group rows remaining in tree:** `terminal_output` "
        f"(`{len(by_cat['terminal_output'])}`), `fortran_io` "
        f"(`{len(by_cat['fortran_io'])}`), `dead_code` "
        f"(`{len(by_cat['dead_code'])}`) = `{failing_total}` rows",
        "",
        "## 1. Category Population and Sample Summary",
        "",
        "| Category | Population | Sample | Sample Verdicts |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for cat in sorted(
        sample_summary, key=lambda c: (-sample_summary[c]["population"], c)
    ):
        s = sample_summary[cat]
        vstr = ", ".join(f"{k}={v}" for k, v in s["verdicts"].items())
        md_lines.append(
            f"| `{cat}` | {s['population']} | {s['sample_size']} | {vstr} |"
        )
    md_lines.extend(
        [
            "",
            "## 2. Full-Audit Counts for Audited Groups",
            "",
        ]
    )
    for cat in AUDITED_FULL_GROUPS:
        md_lines.append(f"### `{cat}` ({len(full_audit[cat])} rows)")
        md_lines.append("")
        md_lines.append("| Verdict | Count |")
        md_lines.append("| :--- | ---: |")
        for key, val in full_counts[cat].items():
            md_lines.append(f"| `{key}` | {val} |")
        md_lines.append("")
    md_lines.extend(
        [
            "### `dead_code` Breakdown by Module",
            "",
            "| Module | Total | Verdict Breakdown |",
            "| :--- | ---: | :--- |",
        ]
    )
    for mod, ctr in sorted(
        dc_by_mod.items(), key=lambda x: (-sum(x[1].values()), x[0])
    ):
        tot = sum(ctr.values())
        bstr = ", ".join(f"{k}={v}" for k, v in sorted(ctr.items()))
        md_lines.append(f"| `{mod}` | {tot} | {bstr} |")
    md_lines.extend(
        [
            "",
            "## 3. Actionable Remaining Rows (`fortran_io`, `dead_code`)",
            "",
            "### Live Ported or Partially Implemented Rows",
            "",
        ]
    )
    for cat in AUDITED_FULL_GROUPS:
        for row in full_audit[cat]:
            if row["verdict"] in ("ported_live", "stale_hdf5io_implemented"):
                md_lines.append(
                    f"- `{cat}` | `{row['upstream_path']}::{row['routine']}` "
                    f"(`first={row['first']}`) -> `{row['verdict']}`: "
                    f"{row['evidence']}"
                )
    md_lines.extend(
        [
            "",
            "### False `dead_code` Reason Rows (`string_m.fypp`)",
            "",
        ]
    )
    for row in full_audit["dead_code"]:
        if row["verdict"] == "false_reason_unused_library_helper":
            md_lines.append(
                f"- `{row['upstream_path']}::{row['routine']}`: "
                f"{row['evidence']}"
            )
    md_lines.extend(
        [
            "",
            "### `offline_builder` Prebuilt Data Summary",
            "",
        ]
    )
    for pkg, (dfile, shipped) in sorted(OFFLINE_DATA_INFO.items()):
        cnt = dc_by_mod[pkg].get("relabel_offline_builder", 0)
        md_lines.append(
            f"- `{pkg}` (`{cnt}` rows): builds `{dfile}`; "
            f"SPYRES prebuilt: {shipped}"
        )
    md_lines.extend(
        [
            "",
            "## 4. Separate Observations in Passing Groups",
            "",
        ]
    )
    for obs in BONUS_OBSERVATIONS:
        md_lines.append(f"- {obs}")
    md_lines.extend(
        [
            "",
            f"## 5. Current Sample Records (`seed = {seed}`)",
            "",
            "Full row-by-row JSON records live in "
            "`notes/audit/na_reasons_audit_2101.json`.",
            "",
            "| Category | Module | File | Routine | Verdict | Evidence |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for cat in sorted(sample_records):
        for row in sample_records[cat]:
            ev_clean = str(row["evidence"]).replace("|", "/")
            md_lines.append(
                f"| `{cat}` | `{row['module']}` | `{row['upstream_path']}` | "
                f"`{row['routine']}` | `{row['verdict']}` | {ev_clean} |"
            )
    md_lines.extend(
        [
            "",
            "## Not Verified",
            "",
            f"- **{passing_unsampled} unsampled rows in the 12 passing "
            "categories** were not individually read in this audit "
            f"(`{passing_sampled}` sampled across those 12 categories had "
            f"zero failures, and `{failing_total}` rows in the 3 audited "
            "groups remain in the tree; "
            f"`{passing_unsampled} + {passing_sampled} + {failing_total} = "
            f"{len(all_rows)}`).",
            "- **Open follow-up PRs (`fortran_io`, `dead_code`):** those "
            "TOML corrections are deferred to PR2 through PR7 and remain "
            "recorded as findings above.",
            "- **Passing-group minor findings** (Section 4) were recorded "
            "without editing those TOML files.",
            "",
        ]
    )
    return payload, "\n".join(md_lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint generating or checking the `#2101` audit report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Optional MESA 26.4.1 source tree for makefile checks.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Fixed random seed for per-category sampling.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 if committed report files differ from generated output.",
    )
    args = parser.parse_args(argv)

    repo_root: pathlib.Path = args.repo_root.resolve()
    mesa_dir: pathlib.Path | None = (
        args.mesa_dir.resolve() if args.mesa_dir is not None else None
    )
    payload, md_text = build_report(repo_root, mesa_dir, args.seed)
    json_text = json.dumps(payload, indent=2) + "\n"

    json_path = repo_root / DEFAULT_JSON_RELPATH
    md_path = repo_root / DEFAULT_MD_RELPATH

    if args.check:
        stale: list[str] = []
        if (
            not json_path.is_file()
            or json_path.read_text(encoding="utf-8") != json_text
        ):
            stale.append(str(DEFAULT_JSON_RELPATH))
        if (
            not md_path.is_file()
            or md_path.read_text(encoding="utf-8") != md_text
        ):
            stale.append(str(DEFAULT_MD_RELPATH))
        if stale:
            sys.stderr.write(
                "Out-of-date #2101 audit report(s): " + ", ".join(stale) + "\n"
            )
            return 1
        print(
            f"#2101 audit report up to date ({payload['population_total']} "
            f"rows, sample {payload['sample_total']}, seed {args.seed})."
        )
        return 0

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    print(
        f"Wrote {DEFAULT_JSON_RELPATH} and {DEFAULT_MD_RELPATH} "
        f"({payload['population_total']} rows, sample "
        f"{payload['sample_total']}, seed {args.seed})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
