# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic audit report for `port_status_na` routine reasons (#2101).

Reads the baseline `benchmarks/dashboard/port_status_na/*.toml` fragments from
`--baseline-rev` (default `cb2d2c4c56d968279ac33d44404ce02dad20c710`), draws a
fixed-seed (`seed = 2101`) stratified sample of `max(10, ceil(10%))` rows per
category (or the entire category when size <= 10), audits the three baseline
groups flagged by that sample (`terminal_output`, `fortran_io`, `dead_code`) in
full against the MESA 26.4.1 tree and SPYRES sources, diffs the baseline
against the current working tree to emit a "Corrections Applied" table, and
writes `notes/audit/na_reasons_audit_2101.{json,md}`.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import subprocess
import sys
import tomllib
from typing import Any

DEFAULT_BASELINE_REV = "cb2d2c4c56d968279ac33d44404ce02dad20c710"
DEFAULT_SEED = 2101
DEFAULT_JSON_RELPATH = pathlib.Path("notes/audit/na_reasons_audit_2101.json")
DEFAULT_MD_RELPATH = pathlib.Path("notes/audit/na_reasons_audit_2101.md")
NA_FRAG_DIR_RELPATH = pathlib.Path("benchmarks/dashboard/port_status_na")
MANIFEST_DIR_RELPATH = pathlib.Path("benchmarks/dashboard/port_manifest")
CASE_REACHED_RELPATH = pathlib.Path(
    "benchmarks/dashboard/reach/case_reached.toml"
)
ROUTINES_MAP_RELPATH = pathlib.Path("benchmarks/migration_map/routines.toml")
AUDITED_FULL_GROUPS: tuple[str, ...] = (
    "terminal_output",
    "fortran_io",
    "dead_code",
)

RowKey = tuple[str, str, str, str, int | None]

CORRECTION_PR_TAGS: dict[RowKey, str] = {
    (
        "star.toml",
        "star/public/star_lib.f90",
        "show_log_description",
        "",
        None,
    ): "PR1",
    (
        "star__step.toml",
        "star/private/do_one_utils.f90",
        "do_show_log_description",
        "",
        None,
    ): "PR1",
    (
        "star__init.toml",
        "star/job/run_star_support.f90",
        "check_if_want_to_stop_warnings",
        "",
        None,
    ): "PR2",
    (
        "star__init.toml",
        "star/job/run_star_support.f90",
        "do_report_mass_not_fe56",
        "",
        None,
    ): "PR2",
    (
        "star__init.toml",
        "star/private/init.f90",
        "check_initials",
        "model_builder",
        None,
    ): "PR2",
    (
        "adipls.toml",
        "adipls/adipack.c/adipls/dump_obs.c.d.f",
        "dump_obs",
        "",
        None,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "hdf5io_t_file_",
        "",
        130,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "hdf5io_t_group_",
        "",
        186,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "final_",
        "",
        228,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "inquire",
        "",
        262,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "group_exists",
        "",
        286,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "attr_exists",
        "",
        318,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "dset_exists",
        "",
        338,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "${obj_type}$_names",
        "",
        374,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "op_len_",
        "${obj_type}$_names",
        418,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "op_name_",
        "${obj_type}$_names",
        454,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "attr_names",
        "",
        494,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "${obj_type}$_shape",
        "",
        540,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "read_${obj_type}$_${suffix}$_${rank}$_",
        "",
        583,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "read_${obj_type}$_${suffix}$_${rank}$_",
        "",
        630,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "read_${obj_type}$_${suffix}$_${rank}$_",
        "",
        680,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "alloc_read_${obj_type}$_${suffix}$_${rank}$_",
        "",
        714,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "write_${obj_type}$_${suffix}$_${rank}$_",
        "",
        761,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "write_${obj_type}$_${suffix}$_${rank}$_",
        "",
        832,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "write_${obj_type}$_${suffix}$_${rank}$_",
        "",
        885,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "is_hdf5",
        "",
        911,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "open_library_",
        "",
        950,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "create_complex_type_",
        "open_library_",
        997,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "close_library_",
        "",
        1023,
    ): "PR2",
    (
        "gyre.toml",
        "gyre/gyre/src/forum/src/lib/hdf5io_m.fypp",
        "obj_name_",
        "",
        1052,
    ): "PR2",
    (
        "kap.toml",
        "kap/plotter/src/kap_plotter.f90",
        "kap_plotter",
        "",
        1,
    ): "PR3",
    (
        "kap.toml",
        "kap/plotter/src/kap_plotter.f90",
        "Setup_eos",
        "kap_plotter",
        375,
    ): "PR3",
    (
        "kap.toml",
        "kap/plotter/src/kap_plotter.f90",
        "Shutdown_eos",
        "kap_plotter",
        404,
    ): "PR3",
    (
        "kap.toml",
        "kap/plotter/src/kap_plotter.f90",
        "Setup_kap",
        "kap_plotter",
        413,
    ): "PR3",
    (
        "kap.toml",
        "kap/plotter/src/kap_plotter.f90",
        "Shutdown_kap",
        "kap_plotter",
        439,
    ): "PR3",
    (
        "kap.toml",
        "kap/plotter/src/kap_plotter.f90",
        "Set_Composition",
        "kap_plotter",
        448,
    ): "PR3",
    (
        "kap.toml",
        "kap/plotter/src/kap_plotter.f90",
        "dfridr_func",
        "kap_plotter",
        500,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/co_enhanced.f90",
        "Do_CO_Test",
        "",
        31,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/co_enhanced.f90",
        "Write_CO_Files",
        "",
        66,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/co_enhanced.f90",
        "Create_Filename",
        "",
        94,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/co_enhanced.f90",
        "Do_CO_Tables",
        "",
        113,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/co_enhanced.f90",
        "Do_CO_Table",
        "",
        224,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/create_tables.f90",
        "create_tables",
        "",
        20,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/ferg_logP.f90",
        "Init_ferg_logP",
        "",
        60,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/ferg_logP.f90",
        "Get_logK_filename",
        "",
        70,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/ferg_logP.f90",
        "Read_logKs",
        "",
        100,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/ferg_logP.f90",
        "Find_logP",
        "",
        162,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/ferg_logP.f90",
        "Eval_lowTemp_logK",
        "",
        174,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/ferg_logP.f90",
        "Read_logPs",
        "",
        186,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/ferg_logP.f90",
        "eval_ferg_logP",
        "",
        298,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/ferguson.f90",
        "init_ferg",
        "",
        41,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/ferguson.f90",
        "set_ferg_logTs",
        "",
        74,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/ferguson.f90",
        "set_ferg_logRs",
        "",
        108,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/ferguson.f90",
        "read_ferg",
        "",
        121,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/ferguson.f90",
        "get_ferg_filename",
        "",
        229,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/ferguson.f90",
        "eval_ferg",
        "",
        356,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/fixed_metal.f90",
        "Do_Test",
        "",
        31,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/fixed_metal.f90",
        "Write_Files",
        "",
        74,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/fixed_metal.f90",
        "Do_Table",
        "",
        146,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/fixed_metal.f90",
        "create_fname",
        "",
        223,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/freedman.f90",
        "get_Freedman_fname",
        "",
        39,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/freedman.f90",
        "init_freedman",
        "",
        66,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/freedman.f90",
        "eval_freedman",
        "",
        170,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/kap_support.f90",
        "init_preprocessor",
        "",
        67,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/kap_support.f90",
        "read_namelist",
        "",
        93,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/kap_support.f90",
        "setup",
        "",
        161,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/kap_support.f90",
        "read_output_logTs",
        "",
        199,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/kap_support.f90",
        "Get_Results",
        "",
        240,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/kap_support.f90",
        "get_lowT_blend",
        "Get_Results",
        373,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/kap_support.f90",
        "get_output_string",
        "",
        402,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "init_opal_type1",
        "",
        20,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "eval_opal_type1",
        "",
        29,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "instruct",
        "",
        79,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "opacgn93",
        "",
        178,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "opac",
        "",
        300,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "t6rinterp",
        "",
        725,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "readco",
        "",
        842,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "quad",
        "",
        999,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "",
        "",
        1028,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "opaltab",
        "",
        1042,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "SPLINE",
        "",
        1209,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "SPLINT",
        "",
        1237,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "FITY",
        "",
        1258,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "FITX",
        "",
        1291,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "GETD",
        "",
        1318,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "INTERP",
        "",
        1346,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type1.f",
        "SMOOTH",
        "",
        1480,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "init_opal_type2",
        "",
        28,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "eval_opal_type2",
        "",
        38,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "open_unit2",
        "",
        56,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "instruct2",
        "",
        88,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "opac2",
        "",
        203,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "cointerp",
        "",
        603,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "t6rinterp2",
        "",
        866,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "readco2",
        "",
        977,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "quad2",
        "",
        1248,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "type2",
        "",
        1296,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "SPLINE2",
        "",
        1321,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "SPLINT2",
        "",
        1345,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "FITY2",
        "",
        1370,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "FITX2",
        "",
        1403,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "GETD2",
        "",
        1429,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "INTERP2",
        "",
        1456,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "SMOOTH2",
        "",
        1585,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/opal_type2.f",
        "opaltab2",
        "",
        1698,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/plot.f90",
        "plot_kap_builder",
        "",
        1,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/plot.f90",
        "Build_Plots",
        "plot_kap_builder",
        11,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/src/plot.f90",
        "Open_Plot_Outfiles",
        "plot_kap_builder",
        133,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "instruct",
        "",
        1,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "opac",
        "",
        115,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "cointerp",
        "",
        487,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "t6rinterp",
        "",
        749,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "readco",
        "",
        859,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "quad",
        "",
        1060,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "",
        "",
        1089,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "SPLINE",
        "",
        1111,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "SPLINT",
        "",
        1135,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "FITY",
        "",
        1157,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "FITX",
        "",
        1189,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "GETD",
        "",
        1215,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "INTERP",
        "",
        1242,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "SMOOTH",
        "",
        1375,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xcotrin21.f",
        "opaltab",
        "",
        1486,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "instruct",
        "",
        1,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "opacgn93",
        "",
        100,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "opac",
        "",
        217,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "t6rinterp",
        "",
        506,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "readco",
        "",
        617,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "quad",
        "",
        726,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "",
        "",
        755,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "opaltab",
        "",
        768,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "SPLINE",
        "",
        933,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "SPLINT",
        "",
        961,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "FITY",
        "",
        983,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "FITX",
        "",
        1015,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "GETD",
        "",
        1041,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "INTERP",
        "",
        1069,
    ): "PR3",
    (
        "kap.toml",
        "kap/preprocessor/xztrin21.f",
        "SMOOTH",
        "",
        1194,
    ): "PR3",
    (
        "atm.toml",
        "atm/preprocessor/src/ckread.f90",
        "ckread",
        "",
        20,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/ckread.f90",
        "interp",
        "ckread",
        129,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/ckread.f90",
        "locate",
        "ckread",
        147,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_BT_Settl.f90",
        "build_BT_Settl_tables",
        "",
        37,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_BT_Settl.f90",
        "write_plots",
        "build_BT_Settl_tables",
        110,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_BT_Settl.f90",
        "write_output",
        "build_BT_Settl_tables",
        147,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_BT_Settl.f90",
        "read_BT_Settl",
        "build_BT_Settl_tables",
        188,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_BT_Settl.f90",
        "read_file",
        "build_BT_Settl_tables",
        233,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_BT_Settl.f90",
        "read_vals",
        "build_BT_Settl_tables",
        363,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_BT_Settl.f90",
        "create_BT_Settl",
        "",
        382,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_table_atm.f90",
        "create_table_atm",
        "",
        27,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_table_atm.f90",
        "mesa_init",
        "create_table_atm",
        141,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_table_atm.f90",
        "mesa_shutdown",
        "create_table_atm",
        168,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_table_atm.f90",
        "set_table_composition",
        "create_table_atm",
        178,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_table_atm.f90",
        "eos_proc",
        "create_table_atm",
        228,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_table_atm.f90",
        "kap_proc",
        "create_table_atm",
        269,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "build_tau_tables",
        "",
        54,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "fill_and_smooth_CK_corner",
        "build_tau_tables",
        171,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "smooth",
        "build_tau_tables",
        236,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "write_plots",
        "build_tau_tables",
        271,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "write_output",
        "build_tau_tables",
        309,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "read_COND",
        "build_tau_tables",
        340,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "read_phx",
        "build_tau_tables",
        349,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "read_file",
        "build_tau_tables",
        387,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "read_vals",
        "build_tau_tables",
        415,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "read_CK",
        "build_tau_tables",
        427,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "locate",
        "build_tau_tables",
        472,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "eval1_Ttau",
        "build_tau_tables",
        489,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "set_table_composition",
        "build_tau_tables",
        526,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "eos_proc",
        "build_tau_tables",
        565,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "kap_proc",
        "build_tau_tables",
        606,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "mesa_init",
        "",
        639,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "mesa_shutdown",
        "",
        659,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_tau100.f90",
        "create_tau100",
        "",
        669,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_wd_tau25.f90",
        "build_wd_tau_25_tables",
        "",
        35,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/create_wd_tau25.f90",
        "create_wd_tau_25",
        "",
        166,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/nextgen.f90",
        "make_nextgen",
        "",
        30,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/nextgen.f90",
        "write_logg_header",
        "make_nextgen",
        138,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/nextgen.f90",
        "read_nextgen",
        "make_nextgen",
        145,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/nextgen.f90",
        "read_vals",
        "make_nextgen",
        173,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/nextgen.f90",
        "nextgen",
        "",
        187,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/table_merge.f90",
        "table_merge",
        "",
        20,
    ): "PR4",
    (
        "atm.toml",
        "atm/preprocessor/src/table_merge.f90",
        "transparency",
        "table_merge",
        213,
    ): "PR4",
    (
        "chem.toml",
        "chem/preprocessor/src/chem_support.f90",
        "read_input_parameters",
        "",
        46,
    ): "PR4",
    (
        "chem.toml",
        "chem/preprocessor/src/chem_support.f90",
        "init_preprocessor",
        "",
        79,
    ): "PR4",
    (
        "chem.toml",
        "chem/preprocessor/src/chem_support.f90",
        "read_mass_table",
        "",
        89,
    ): "PR4",
    (
        "chem.toml",
        "chem/preprocessor/src/chem_support.f90",
        "skip_header",
        "read_mass_table",
        135,
    ): "PR4",
    (
        "chem.toml",
        "chem/preprocessor/src/chem_support.f90",
        "process_winvn_table",
        "",
        144,
    ): "PR4",
    (
        "chem.toml",
        "chem/preprocessor/src/chem_support.f90",
        "write_entry",
        "process_winvn_table",
        248,
    ): "PR4",
    (
        "chem.toml",
        "chem/preprocessor/src/chem_support.f90",
        "cleanup",
        "",
        256,
    ): "PR4",
    (
        "chem.toml",
        "chem/preprocessor/src/chem_support.f90",
        "parse_line_mass_unit",
        "",
        260,
    ): "PR4",
    (
        "chem.toml",
        "chem/preprocessor/src/chem_support.f90",
        "parse_line_nuclides_header",
        "",
        282,
    ): "PR4",
    (
        "chem.toml",
        "chem/preprocessor/src/chem_support.f90",
        "parse_line_pfcn",
        "",
        307,
    ): "PR4",
    (
        "chem.toml",
        "chem/preprocessor/src/chem_support.f90",
        "parse_line",
        "",
        324,
    ): "PR4",
    (
        "chem.toml",
        "chem/preprocessor/src/create_table.f90",
        "create_table",
        "",
        1,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/lib_rkqsstep.f90",
        "rkqs",
        "",
        64,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/lib_rkqsstep.f90",
        "rkck",
        "rkqs",
        121,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/main.f90",
        "main",
        "",
        8,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/main.f90",
        "write_header",
        "main",
        472,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/maintest.f90",
        "maintest",
        "",
        12,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/maintest.f90",
        "write_header",
        "maintest",
        99,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_bi.f90",
        "bound_integral",
        "",
        19,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_bi.f90",
        "d_fermidirac",
        "",
        71,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_density.f90",
        "qi_total",
        "",
        32,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_density.f90",
        "qi_vector",
        "",
        41,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_density.f90",
        "ne_total",
        "",
        52,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_density.f90",
        "ne_plasma",
        "",
        72,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_density.f90",
        "ne_bound",
        "",
        82,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_fast_tfdh.f90",
        "fasttfdh",
        "",
        22,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_fast_tfdh.f90",
        "d_fasttfdh",
        "",
        90,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_gfdi.f90",
        "gfdi",
        "",
        20,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_gfdi.f90",
        "f_gfdi",
        "gfdi",
        74,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_run_tfdh.f90",
        "run_tfdh",
        "",
        25,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_tfdh.f90",
        "tfdh",
        "",
        22,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/mod_tfdh.f90",
        "d_tfdh",
        "",
        165,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/root_chi.f90",
        "rootfind_chi",
        "",
        22,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/root_chi.f90",
        "delta_ne",
        "rootfind_chi",
        119,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/root_chi.f90",
        "bracket_chi",
        "rootfind_chi",
        124,
    ): "PR4",
    (
        "ionization.toml",
        "ionization/preprocessor/src/root_vex.f90",
        "rootfind_vex",
        "",
        16,
    ): "PR4",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "anapoly_0_model_t_",
        "",
        89,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "theta_",
        "",
        149,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "dtheta_",
        "",
        175,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "coeff",
        "",
        193,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "coeff_V_2_",
        "",
        234,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "coeff_As_",
        "",
        273,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "coeff_U_D",
        "",
        305,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "dcoeff",
        "",
        323,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "dcoeff_V_2_",
        "",
        364,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "dcoeff_As_",
        "",
        403,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "is_defined",
        "",
        442,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "is_vacuum",
        "",
        467,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "Delta_p",
        "",
        491,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "Delta_g",
        "",
        504,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_0_model_m.fypp",
        "grid",
        "",
        518,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "anapoly_1_model_t_",
        "",
        94,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "eval_func_",
        "anapoly_1_model_t_",
        156,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "theta_",
        "",
        174,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "dtheta_",
        "",
        204,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "coeff",
        "",
        226,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "coeff_V_2_",
        "",
        267,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "coeff_As_",
        "",
        306,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "coeff_U_",
        "",
        338,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "coeff_c_1_",
        "",
        373,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "coeff_U_D",
        "",
        406,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "dcoeff",
        "",
        428,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "dcoeff_V_2_",
        "",
        469,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "dcoeff_As_",
        "",
        508,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "dcoeff_U_",
        "",
        547,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "dcoeff_c_1_",
        "",
        586,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "is_defined",
        "",
        604,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "is_vacuum",
        "",
        629,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "Delta_p",
        "",
        653,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "Delta_g",
        "",
        666,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_1_model_m.fypp",
        "grid",
        "",
        680,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "anapoly_5_1_model_t_",
        "",
        103,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "solve_struct_",
        "",
        175,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "theta_",
        "",
        294,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "dtheta_",
        "",
        337,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "coeff",
        "",
        380,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "coeff_V_2_",
        "",
        421,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "coeff_As_",
        "",
        473,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "coeff_U_",
        "",
        519,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "coeff_c_1_",
        "",
        561,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "coeff_U_D",
        "",
        589,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "dcoeff",
        "",
        633,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "dcoeff_V_2_",
        "",
        674,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "dcoeff_As_",
        "",
        726,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "dcoeff_U_",
        "",
        778,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "dcoeff_c_1_",
        "",
        830,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "mu_",
        "",
        848,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "is_defined",
        "",
        882,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "is_vacuum",
        "",
        907,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "Delta_p",
        "",
        927,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "Delta_g",
        "",
        940,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_1_model_m.fypp",
        "grid",
        "",
        954,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "anapoly_5_model_t_",
        "",
        93,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "theta_",
        "",
        153,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "dtheta_",
        "",
        179,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "coeff",
        "",
        197,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "coeff_V_2_",
        "",
        238,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "coeff_As_",
        "",
        277,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "coeff_U_",
        "",
        309,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "coeff_c_1_",
        "",
        344,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "coeff_U_D",
        "",
        377,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "dcoeff",
        "",
        401,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "dcoeff_V_2_",
        "",
        442,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "dcoeff_As_",
        "",
        481,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "dcoeff_U_",
        "",
        520,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "dcoeff_c_1_",
        "",
        559,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "is_defined",
        "",
        577,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "is_vacuum",
        "",
        602,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "Delta_p",
        "",
        626,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "Delta_g",
        "",
        639,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/anapoly_5_model_m.fypp",
        "grid",
        "",
        653,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/common/string_m.fypp",
        "parse_value_${suffix}$_",
        "",
        139,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/common/string_m.fypp",
        "parse_values_${suffix}$_",
        "",
        174,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/common/string_m.fypp",
        "parse_values_a_",
        "",
        219,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/common/freq_m.fypp",
        "freq_scale_parfaitd_model_",
        "",
        135,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "resp_t_",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "eul_Phi",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "eul_Psi",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "Phi_T",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "deul_Phi",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "deul_Psi",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "dPhi_T",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "Omega_orb",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "R_a",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "cbar",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "Gbar_1",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "Gbar_2",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "Gbar_3",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "Gbar_4",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/mode/resp_m.fypp",
        "Gbar_E",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/grid/grid_weights_m.fypp",
        "grid_t_weights_",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/grid/grid_weights_m.fypp",
        "uni_weights",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/grid/grid_weights_m.fypp",
        "geo_weights",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/grid/grid_weights_m.fypp",
        "geom_func_",
        "geo_weights",
        182,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/grid/grid_weights_m.fypp",
        "log_weights",
        "",
        None,
    ): "PR5",
    (
        "gyre.toml",
        "gyre/gyre/src/model/hom_model_m.fypp",
        "hom_model_t_",
        "",
        82,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/hom_model_m.fypp",
        "coeff",
        "",
        133,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/hom_model_m.fypp",
        "coeff_V_2_",
        "",
        174,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/hom_model_m.fypp",
        "coeff_As_",
        "",
        196,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/hom_model_m.fypp",
        "coeff_U_D",
        "",
        214,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/hom_model_m.fypp",
        "dcoeff",
        "",
        232,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/hom_model_m.fypp",
        "dcoeff_V_2_",
        "",
        273,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/hom_model_m.fypp",
        "dcoeff_As_",
        "",
        295,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/hom_model_m.fypp",
        "is_defined",
        "",
        313,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/hom_model_m.fypp",
        "is_vacuum",
        "",
        338,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/hom_model_m.fypp",
        "Delta_p",
        "",
        358,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/hom_model_m.fypp",
        "Delta_g",
        "",
        377,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/hom_model_m.fypp",
        "grid",
        "",
        397,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/model_factory_m.fypp",
        "model_t_",
        "",
        69,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "parfait_model_t_",
        "",
        94,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "coeff",
        "",
        197,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "coeff_V_2_",
        "",
        234,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "coeff_As_",
        "",
        298,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "coeff_U_",
        "",
        316,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "coeff_c_1_",
        "",
        338,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "coeff_Gamma_1_",
        "",
        391,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "dcoeff",
        "",
        412,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "dcoeff_V_2_",
        "",
        449,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "dcoeff_As_",
        "",
        467,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "dcoeff_U_",
        "",
        485,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "dcoeff_c_1_",
        "",
        504,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "is_defined",
        "",
        523,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "is_vacuum",
        "",
        548,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "Delta_p",
        "",
        570,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "Delta_g",
        "",
        589,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfait_model_m.fypp",
        "grid",
        "",
        609,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfaitd_model_m.fypp",
        "parfaitd_model_t_",
        "",
        67,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfaitd_model_m.fypp",
        "M_r",
        "",
        89,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfaitd_model_m.fypp",
        "P",
        "",
        107,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/parfaitd_model_m.fypp",
        "rho",
        "",
        126,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "poly_model_t_",
        "",
        102,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "theta_",
        "",
        255,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "theta_pri_",
        "",
        273,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "dtheta_dx_",
        "",
        291,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "dtheta_pri_dx_",
        "",
        309,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "mu_",
        "",
        327,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "dmu_",
        "",
        352,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "coeff",
        "",
        401,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "coeff_V_2_",
        "",
        442,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "coeff_As_",
        "",
        481,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "coeff_U_",
        "",
        513,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "coeff_c_1_",
        "",
        550,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "coeff_U_D",
        "",
        576,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "dcoeff",
        "",
        625,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "dcoeff_V_2_",
        "",
        666,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "dcoeff_As_",
        "",
        733,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "dcoeff_U_",
        "",
        752,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "dcoeff_c_1_",
        "",
        807,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "is_defined",
        "",
        833,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "is_vacuum",
        "",
        858,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "Delta_p",
        "",
        882,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "Delta_g",
        "",
        943,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/model/poly_model_m.fypp",
        "grid",
        "",
        1003,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/poly/lane_emden_m.fypp",
        "solve_lane_emden",
        "",
        46,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/poly/lane_emden_m.fypp",
        "lane_emden_rhs_",
        "solve_lane_emden",
        251,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/poly/lane_emden_m.fypp",
        "lane_emden_jac_",
        "solve_lane_emden",
        275,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/poly/lane_emden_m.fypp",
        "lane_emden_constr_",
        "solve_lane_emden",
        301,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_bound_m.fypp",
        "sad_bound_t_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_bound_m.fypp",
        "stencil_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_bound_m.fypp",
        "build_i",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_bound_m.fypp",
        "build_regular_i_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_bound_m.fypp",
        "build_o",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_bound_m.fypp",
        "build_vacuum_o_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_bvp_m.fypp",
        "sad_bvp_t_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_bvp_m.fypp",
        "wave_t_inhom_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_bvp_m.fypp",
        "wave_t_y_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_diff_m.fypp",
        "sad_diff_t_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_diff_m.fypp",
        "build",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_eqns_m.fypp",
        "sad_eqns_t_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_eqns_m.fypp",
        "stencil",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_eqns_m.fypp",
        "A",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_eqns_m.fypp",
        "xA",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_match_m.fypp",
        "sad_match_t_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_match_m.fypp",
        "stencil_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_match_m.fypp",
        "build",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_trans_m.fypp",
        "sad_trans_t_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_trans_m.fypp",
        "stencil",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_trans_m.fypp",
        "trans_eqns",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_trans_m.fypp",
        "trans_cond",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_trans_m.fypp",
        "trans_vars",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_trans_m.fypp",
        "G_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_trans_m.fypp",
        "H_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/sad/sad_trans_m.fypp",
        "dH_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tnad/tnad_bvp_m.fypp",
        "tnad_bvp_t_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tnad/tnad_bvp_m.fypp",
        "wave_t_hom_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tnad/tnad_bvp_m.fypp",
        "wave_t_inhom_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tnad/tnad_bvp_m.fypp",
        "wave_t_y_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tnad/tnad_diff_m.fypp",
        "tnad_diff_t_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tnad/tnad_diff_m.fypp",
        "build",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tnad/tnad_eqns_m.fypp",
        "tnad_eqns_t_",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tnad/tnad_eqns_m.fypp",
        "stencil",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tnad/tnad_eqns_m.fypp",
        "A",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tnad/tnad_eqns_m.fypp",
        "xA",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tnad/tnad_eqns_m.fypp",
        "y_trb",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tnad/tnad_eqns_m.fypp",
        "F_trb",
        "",
        None,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tide/tidal_resp_m.fypp",
        "eval_resp",
        "",
        82,
    ): "PR6",
    (
        "gyre.toml",
        "gyre/gyre/src/tide/tidal_resp_m.fypp",
        "setup_tides_",
        "",
        247,
    ): "PR6",
    (
        "adipls.toml",
        "adipls/adipack.c/adiajobs/sr/srdist.c.d.f",
        "phidsc",
        "",
        1623,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/adipls/cmparr.d.f",
        "cmparr",
        "",
        2,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/adipls/decicd.d.f",
        "decicd",
        "",
        1,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/adipls/rdfrqr.d.f",
        "rdobsf",
        "",
        227,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/adipls/readsm.d.f",
        "readsm",
        "",
        1,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/adipls/setsum.d.f",
        "setsum",
        "",
        1,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/craysub.d.f",
        "sdot",
        "",
        1,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/craysub.d.f",
        "ssum",
        "",
        24,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/craysub.d.f",
        "sscal",
        "",
        35,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/craysub.d.f",
        "ismin",
        "",
        44,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/craysub.d.f",
        "scopy",
        "",
        58,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/craysub.d.f",
        "ismax",
        "",
        70,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/craysub.d.f",
        "isamax",
        "",
        85,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/craysub.d.f",
        "saxpy",
        "",
        101,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/craysub.d.f",
        "cvmgp",
        "",
        112,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/craysub.d.f",
        "cvmgz",
        "",
        120,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/craysub.d.f",
        "cvmgn",
        "",
        128,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/craysub.d.f",
        "cvmgt",
        "",
        136,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/craysub.d.f",
        "cvmgm",
        "",
        146,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/getcas.f",
        "getcas",
        "",
        1,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/izero.f",
        "izero",
        "",
        1,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/lsqpol.d.f",
        "lsqpol",
        "",
        1,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/lstsqr.f",
        "lstsqr",
        "",
        1,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/sort.d.f",
        "sort",
        "",
        1,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/spline.d.f",
        "spline",
        "",
        1,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/spline.d.f",
        "splint",
        "",
        32,
    ): "PR7",
    (
        "adipls.toml",
        "adipls/adipack.c/gensr/squint.d.f",
        "squint",
        "",
        1,
    ): "PR7",
    (
        "eos.toml",
        "eos/private/gauss_fermi.f90",
        "dqleg010",
        "",
        236,
    ): "PR7",
    (
        "eos.toml",
        "eos/private/gauss_fermi.f90",
        "dqleg040",
        "",
        401,
    ): "PR7",
    (
        "eos.toml",
        "eos/private/gauss_fermi.f90",
        "dqleg080",
        "",
        509,
    ): "PR7",
    (
        "eos.toml",
        "eos/private/gauss_fermi.f90",
        "dqlag010",
        "",
        658,
    ): "PR7",
    (
        "eos.toml",
        "eos/private/gauss_fermi.f90",
        "dqlag040",
        "",
        838,
    ): "PR7",
    (
        "eos.toml",
        "eos/private/gauss_fermi.f90",
        "dqlag080",
        "",
        979,
    ): "PR7",
    (
        "net.toml",
        "net/private/net_burn_const_p.f90",
        "burn_sjac",
        "burn_1_zone_const_P",
        535,
    ): "PR7",
    (
        "net.toml",
        "net/private/net_derivs.f90",
        "Check",
        "get_derivs",
        1055,
    ): "PR7",
    (
        "net.toml",
        "net/private/net_eval.f90",
        "get_T_limit_factor",
        "",
        733,
    ): "PR7",
    (
        "num.toml",
        "num/private/mod_newton.f90",
        "bad_isize",
        "do_newton_wrapper",
        214,
    ): "PR7",
    (
        "num.toml",
        "num/private/mod_newton.f90",
        "bad_size",
        "do_newton_wrapper",
        224,
    ): "PR7",
    (
        "num.toml",
        "num/private/mod_newton.f90",
        "bad_size_dble",
        "do_newton_wrapper",
        234,
    ): "PR7",
    (
        "num.toml",
        "num/private/mod_newton.f90",
        "bad_sizes",
        "do_newton_wrapper",
        244,
    ): "PR7",
    (
        "num.toml",
        "num/private/slvseu.dek",
        "slvseu",
        "",
        1,
    ): "PR7",
    (
        "rates.toml",
        "rates/private/rates_reverses.f90",
        "set_reaction_reverses",
        "",
        27,
    ): "PR7",
    (
        "star__io.toml",
        "star/private/profile_getval.f90",
        "pt",
        "getval_for_profile",
        None,
    ): "PR7",
    (
        "star__solver.toml",
        "star/private/hydro_vars.f90",
        "check_rs",
        "",
        None,
    ): "PR7",
    (
        "star__solver.toml",
        "star/private/star_solver.f90",
        "set_xtras",
        "do_solver",
        None,
    ): "PR7",
    (
        "star__solver.toml",
        "star/private/tdc_hydro.f90",
        "compute_d_v_div_r_opt_time_center",
        "",
        None,
    ): "PR7",
    (
        "star__step.toml",
        "star/private/do_one_utils.f90",
        "model_is_okay",
        "",
        None,
    ): "PR7",
    (
        "star__step.toml",
        "star/private/do_one_utils.f90",
        "save_profile",
        "",
        None,
    ): "PR7",
    (
        "star__step.toml",
        "star/private/struct_burn_mix.f90",
        "restore",
        "do_burn",
        None,
    ): "PR7",
}

HDF5_IMPL_ROUTES: dict[tuple[str, int | None], str] = {
    ("hdf5io_t_file_", 130): (
        "crates/spyres-gyre/src/hdf5io.rs:81-106 "
        "(Hdf5Io::open_ro, create; partial)"
    ),
    ("hdf5io_t_group_", 186): (
        "crates/spyres-gyre/src/hdf5io.rs:134-155,202,249,352 "
        "(root_read, root_write, group, subgroup; partial)"
    ),
    ("final_", 228): "crates/spyres-gyre/src/hdf5io.rs:108 (Hdf5Io::final_)",
    ("read_${obj_type}$_${suffix}$_${rank}$_", 583): (
        "crates/spyres-gyre/src/hdf5io.rs:166-192 "
        "(read_attr_real, read_attr_int; partial numeric scalar subset)"
    ),
    ("alloc_read_${obj_type}$_${suffix}$_${rank}$_", 714): (
        "crates/spyres-gyre/src/hdf5io.rs:122,194 "
        "(alloc_read_dset_r1, alloc_read_dset; partial rank-1 subset)"
    ),
    ("write_${obj_type}$_${suffix}$_${rank}$_", 761): (
        "crates/spyres-gyre/src/hdf5io.rs:213-248,303-350 "
        "(write_attr_*, write_dset*; partial numeric subset)"
    ),
}
HDF5_UNIMPL_TYPES: dict[tuple[str, int | None], str] = {
    ("read_${obj_type}$_${suffix}$_${rank}$_", 630): (
        "Character-typed read template (hdf5io_m.fypp:630-674) not implemented "
        "in crates/spyres-gyre/src/hdf5io.rs (Data has I32, F64, C128 only)"
    ),
    ("read_${obj_type}$_${suffix}$_${rank}$_", 680): (
        "Logical-typed read template (hdf5io_m.fypp:680-701) not implemented "
        "in crates/spyres-gyre/src/hdf5io.rs (Data has I32, F64, C128 only)"
    ),
    ("write_${obj_type}$_${suffix}$_${rank}$_", 832): (
        "Character-typed write template (hdf5io_m.fypp:832-879) not "
        "implemented in crates/spyres-gyre/src/hdf5io.rs (Data has I32, F64, "
        "C128 only)"
    ),
    ("write_${obj_type}$_${suffix}$_${rank}$_", 885): (
        "Logical-typed write template (hdf5io_m.fypp:885-902) not implemented "
        "in crates/spyres-gyre/src/hdf5io.rs (Data has I32, F64, C128 only)"
    ),
}
HDF5_LIB_LIFECYCLE: frozenset[str] = frozenset(
    {"open_library_", "create_complex_type_", "close_library_"}
)
ADIPLS_EXCLUDED_FILES: frozenset[str] = frozenset(
    {
        "craysub.d.f",
        "getcas.f",
        "izero.f",
        "lsqpol.d.f",
        "lstsqr.f",
        "sort.d.f",
        "squint.d.f",
    }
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
        "data/kap_data/*.data radiative opacity tables "
        "(packed into kap_tables_full.bin)",
        "Yes (release bundle kap_full/kap_tables_full.bin, "
        "kap_tables_full_v3.bin.zst on data-v1; "
        "crates/spyres-kap/data/condtabl.data holds conductive opacity "
        "in-repo)",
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


def _row_key(row: dict[str, Any]) -> RowKey:
    """Return the unique key identifying one `port_status_na` row."""
    return (
        str(row["module_file"]),
        str(row["upstream_path"]),
        str(row["routine"]),
        str(row["parent"]),
        row["first"],
    )


def _parse_na_fragments(
    fragments: list[tuple[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Parse `(filename, toml_text)` pairs into sorted `[[na]]` records."""
    all_rows: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for filename, text in sorted(fragments):
        data = tomllib.loads(text)
        stem = pathlib.Path(filename).stem
        for idx, item in enumerate(data.get("na", [])):
            row: dict[str, Any] = {
                "module_file": filename,
                "module": stem,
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


def _load_na_rows(
    repo_root: pathlib.Path,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Load and deterministically sort all `[[na]]` entries on disk."""
    pna_dir = repo_root / NA_FRAG_DIR_RELPATH
    fragments = [
        (p.name, p.read_text(encoding="utf-8"))
        for p in sorted(pna_dir.glob("*.toml"))
    ]
    return _parse_na_fragments(fragments)


def _load_na_rows_from_git(
    repo_root: pathlib.Path,
    rev: str,
) -> tuple[str, list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Load all `[[na]]` entries from a git commit revision."""
    full_sha = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", rev],
        text=True,
    ).strip()
    rel_dir = NA_FRAG_DIR_RELPATH.as_posix()
    paths = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_root),
            "ls-tree",
            "--name-only",
            full_sha,
            f"{rel_dir}/",
        ],
        text=True,
    ).splitlines()
    fragments: list[tuple[str, str]] = []
    for rel_path in sorted(paths):
        if not rel_path.endswith(".toml"):
            continue
        text = subprocess.check_output(
            ["git", "-C", str(repo_root), "show", f"{full_sha}:{rel_path}"],
            text=True,
        )
        fragments.append((pathlib.Path(rel_path).name, text))
    all_rows, by_cat = _parse_na_fragments(fragments)
    return full_sha, all_rows, by_cat


def _load_case_reached_summary(
    repo_root: pathlib.Path,
) -> dict[str, tuple[int, str]]:
    """Return `{census_key: (case_count, first_case)}` from case_reached."""
    path = repo_root / CASE_REACHED_RELPATH
    if not path.is_file():
        return {}
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    cases: list[str] = [str(c) for c in data.get("census", {}).get("cases", [])]
    out: dict[str, tuple[int, str]] = {}
    for key, mask_hex in data.get("routines", {}).items():
        mask = int(str(mask_hex), 16)
        hit_cases = [c for idx, c in enumerate(cases) if (mask >> idx) & 1]
        if hit_cases:
            out[str(key)] = (len(hit_cases), hit_cases[0])
    return out


def _load_manifest_targets(
    repo_root: pathlib.Path,
) -> dict[tuple[str, str], tuple[str, str]]:
    """Return `{(upstream_path, map_key): (status, rust_target)}`."""
    manifest_dir = repo_root / MANIFEST_DIR_RELPATH
    if not manifest_dir.is_dir():
        return {}
    out: dict[tuple[str, str], tuple[str, str]] = {}
    for frag_path in sorted(manifest_dir.glob("*.toml")):
        data = tomllib.loads(frag_path.read_text(encoding="utf-8"))
        for entry in data.get("files", []):
            up = str(entry.get("upstream_path", ""))
            partial_set = {str(k) for k in entry.get("routine_map_partial", [])}
            for raw_key, target in entry.get("routine_map", {}).items():
                key = str(raw_key)
                status = "partial" if key in partial_set else "ported"
                out[(up, key)] = (status, str(target))
    return out


def _load_routine_overrides(
    repo_root: pathlib.Path,
) -> dict[tuple[str, str, int | None], dict[str, str]]:
    """Load explicit override entries from `migration_map/routines.toml`."""
    path = repo_root / ROUTINES_MAP_RELPATH
    if not path.is_file():
        return {}
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    out: dict[tuple[str, str, int | None], dict[str, str]] = {}
    for item in data.get("rows", []):
        mesa_name = str(item.get("mesa_name", ""))
        up, _, name = mesa_name.partition("::")
        mesa_source = str(item.get("mesa_source", ""))
        _, _, src_lines = mesa_source.partition(":")
        first: int | None = None
        if src_lines:
            head = src_lines.split("-", 1)[0]
            if head.isdigit():
                first = int(head)
        base_name, at, at_line = name.partition("@")
        if at and at_line.isdigit():
            first = int(at_line)
        rec = {
            "status": str(item.get("status", "")),
            "rust_target": str(item.get("rust_target", "")),
            "evidence": str(item.get("evidence", "")),
        }
        out[(up, name, first)] = rec
        out[(up, base_name, first)] = rec
        if not at:
            out.setdefault((up, name, None), rec)
    return out


def _build_corrections_applied(
    baseline_rows: list[dict[str, Any]],
    current_rows: list[dict[str, Any]],
    repo_root: pathlib.Path,
) -> list[dict[str, str]]:
    """Diff baseline `port_status_na` rows against the current tree."""
    base_map = {_row_key(r): r for r in baseline_rows}
    curr_map = {_row_key(r): r for r in current_rows}
    if len(base_map) != len(baseline_rows):
        raise ValueError("duplicate keys in baseline port_status_na rows")
    if len(curr_map) != len(current_rows):
        raise ValueError("duplicate keys in current port_status_na rows")

    manifest = _load_manifest_targets(repo_root)
    overrides = _load_routine_overrides(repo_root)
    reached = _load_case_reached_summary(repo_root)

    corrections: list[dict[str, str]] = []
    for key in sorted(
        base_map,
        key=lambda k: (k[0], k[1], k[2], k[3], -1 if k[4] is None else k[4]),
    ):
        old = base_map[key]
        row_label = f"{old['upstream_path']}::{old['routine']}"
        if old["parent"]:
            row_label = (
                f"{old['upstream_path']}::{old['parent']}::{old['routine']}"
            )
        if old["first"] is not None:
            row_label = f"{row_label} (L{old['first']})"
        old_desc = f"not_applicable ({old['category']}): {old['reason']}"
        pr_tag = CORRECTION_PR_TAGS.get(key, "untagged")

        if key not in curr_map:
            map_key = (
                f"{old['parent']}::{old['routine']}"
                if old["parent"]
                else str(old["routine"])
            )
            ov = overrides.get((old["upstream_path"], map_key, old["first"]))
            if ov is None:
                ov = overrides.get((old["upstream_path"], map_key, None))
            mf = manifest.get((old["upstream_path"], map_key))
            if ov is not None and ov["rust_target"]:
                status = ov["status"] or (mf[0] if mf else "ported")
                target = ov["rust_target"]
            elif mf is not None:
                status, target = mf
            else:
                status, target = "removed", ""
            new_desc = f"{status} -> {target}" if target else status

            census_key = f"{old['upstream_path']}:{map_key}"
            ev = ""
            if ov is not None and ov["evidence"]:
                ev = ov["evidence"]
            elif census_key in reached:
                count, first_case = reached[census_key]
                ev = f"case:{first_case} ({count} cases in case_reached.toml)"
            corrections.append(
                {
                    "row": row_label,
                    "module": str(old["module"]),
                    "old": old_desc,
                    "new": new_desc,
                    "evidence": ev,
                    "pr": pr_tag,
                }
            )
            continue

        cur = curr_map[key]
        if cur["category"] != old["category"] or cur["reason"] != old["reason"]:
            new_desc = f"not_applicable ({cur['category']}): {cur['reason']}"
            corrections.append(
                {
                    "row": row_label,
                    "module": str(old["module"]),
                    "old": old_desc,
                    "new": new_desc,
                    "evidence": "reason/category updated in port_status_na",
                    "pr": pr_tag,
                }
            )

    for key in sorted(
        set(curr_map) - set(base_map),
        key=lambda k: (k[0], k[1], k[2], k[3], -1 if k[4] is None else k[4]),
    ):
        cur = curr_map[key]
        row_label = f"{cur['upstream_path']}::{cur['routine']}"
        if cur["parent"]:
            row_label = (
                f"{cur['upstream_path']}::{cur['parent']}::{cur['routine']}"
            )
        if cur["first"] is not None:
            row_label = f"{row_label} (L{cur['first']})"
        corrections.append(
            {
                "row": row_label,
                "module": str(cur["module"]),
                "old": "(absent in baseline)",
                "new": f"not_applicable ({cur['category']}): {cur['reason']}",
                "evidence": "added to port_status_na",
                "pr": CORRECTION_PR_TAGS.get(key, "untagged"),
            }
        )
    return corrections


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
                "(show_log_description)",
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
            if impl_key in HDF5_UNIMPL_TYPES:
                return ("stale_hdf5io_unimpl_type", HDF5_UNIMPL_TYPES[impl_key])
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
            excluded = stem in ADIPLS_EXCLUDED_FILES
            if "adipls" in makefiles:
                mk_excluded = stem not in makefiles["adipls"]
                if mk_excluded != excluded:
                    raise ValueError(
                        f"{stem} exclusion mismatch vs adipls/make/"
                        f"makefile_adipls (static={excluded}, "
                        f"makefile={mk_excluded})"
                    )
            if excluded:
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
    baseline_rev: str = DEFAULT_BASELINE_REV,
) -> tuple[dict[str, Any], str]:
    """Build the structured JSON payload and Markdown audit report."""
    baseline_sha, base_rows, base_by_cat = _load_na_rows_from_git(
        repo_root, baseline_rev
    )
    curr_rows, curr_by_cat = _load_na_rows(repo_root)
    corrections = _build_corrections_applied(base_rows, curr_rows, repo_root)
    makefiles = _load_makefiles(mesa_dir)

    rng = random.Random(seed)
    sample_by_cat: dict[str, list[dict[str, Any]]] = {}
    for cat in sorted(base_by_cat):
        pool = base_by_cat[cat]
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
        for row in base_by_cat[cat]:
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
            "population": len(base_by_cat[cat]),
            "sample_size": len(recs),
            "verdicts": dict(sorted(ctr.items())),
        }

    passing_unsampled = sum(
        len(base_by_cat[c]) - len(sample_by_cat[c])
        for c in base_by_cat
        if c not in AUDITED_FULL_GROUPS
    )
    passing_sampled = sum(
        len(sample_by_cat[c])
        for c in base_by_cat
        if c not in AUDITED_FULL_GROUPS
    )
    failing_total = sum(len(base_by_cat[c]) for c in AUDITED_FULL_GROUPS)
    curr_failing_total = sum(
        len(curr_by_cat.get(c, [])) for c in AUDITED_FULL_GROUPS
    )
    short_sha = baseline_sha[:9]

    payload: dict[str, Any] = {
        "issue": "#2101",
        "baseline_revision": baseline_sha,
        "seed": seed,
        "population_total": len(base_rows),
        "current_population_total": len(curr_rows),
        "sample_total": sum(len(v) for v in sample_by_cat.values()),
        "failing_groups_total": failing_total,
        "current_failing_groups_total": curr_failing_total,
        "passing_groups_sampled": passing_sampled,
        "passing_groups_unsampled": passing_unsampled,
        "corrections_applied": corrections,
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
        f"- **Baseline audit revision:** `{baseline_sha}` "
        f"(`{len(base_rows)}` rows across `{len(base_by_cat)}` categories)",
        f"- **Current tree population:** `{len(curr_rows)}` rows across "
        f"`benchmarks/dashboard/port_status_na/*.toml` "
        f"(`{len(curr_by_cat)}` categories)",
        f"- **Corrections applied since `{short_sha}`:** "
        f"`{len(corrections)}` rows",
        f"- **Seed:** `{seed}`",
        f"- **Baseline sample:** `{payload['sample_total']}` / "
        f"`{len(base_rows)}` (`max(10, ceil(10%))` per category, or full "
        "category when size <= 10; pinned to "
        f"`{short_sha}`)",
        f"- **Audited group rows at baseline `{short_sha}`:** "
        f"`terminal_output` (`{len(base_by_cat['terminal_output'])}`), "
        f"`fortran_io` (`{len(base_by_cat['fortran_io'])}`), "
        f"`dead_code` (`{len(base_by_cat['dead_code'])}`) = "
        f"`{failing_total}` rows (`{curr_failing_total}` remaining in tree)",
        "",
        f"## 1. Baseline Category Population and Sample Summary "
        f"(`{short_sha}`)",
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
            f"## 2. Corrections Applied (diff vs `{short_sha}`)",
            "",
            "| Row | Old status/reason | New status/reason | Evidence | PR |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    if corrections:
        for corr in corrections:
            old_c = corr["old"].replace("|", "/")
            new_c = corr["new"].replace("|", "/")
            ev_c = corr["evidence"].replace("|", "/") or "(none)"
            md_lines.append(
                f"| `{corr['row']}` | {old_c} | {new_c} | {ev_c} | "
                f"{corr['pr']} |"
            )
    else:
        md_lines.append("| (none) | - | - | - | - |")
    md_lines.extend(
        [
            "",
            f"## 3. Baseline Full-Audit Counts for Audited Groups "
            f"(`{short_sha}`)",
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
            "## 4. Baseline Actionable Rows "
            "(`terminal_output`, `fortran_io`, `dead_code`)",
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
            "## 5. Separate Observations in Passing Groups",
            "",
        ]
    )
    for obs in BONUS_OBSERVATIONS:
        md_lines.append(f"- {obs}")
    md_lines.extend(
        [
            "",
            f"## 6. Baseline Sample Records (`{short_sha}`, `seed = {seed}`)",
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
            f"zero failures, and `{failing_total}` rows were in the 3 audited "
            f"groups at baseline `{short_sha}`; "
            f"`{passing_unsampled} + {passing_sampled} + {failing_total} = "
            f"{len(base_rows)}`).",
            "- **PR3 (`kap`) makefile refinement:** checking "
            "`kap/preprocessor/make/makefile_base` refined the baseline `98` "
            "`relabel_offline_builder` rows in `port_status_na/kap.toml` into "
            "`61` active `CKAP_SRCS` `offline_builder` rows and `37` "
            "unreferenced `dead_code` rows (`ferg_logP.f90`, `xcotrin21.f`, "
            "`xztrin21.f`), leaving the baseline summary, sample, and "
            "full-audit sections pinned to `cb2d2c4c5`.",
            "- **PR4 (`atm`, `chem`, `ionization`) makefile refinement:** "
            "checking `atm/preprocessor/make/makefile_base` refined the "
            "baseline `43` `atm` `relabel_offline_builder` rows into `38` "
            "`offline_builder` rows (noting `create_BT_Settl.f90` is an "
            "explicit target not in default `all:`) and `5` unreferenced "
            "`nextgen.f90` `dead_code` rows; `chem` (`12` `offline_builder`) "
            "and `ionization` (`22` `offline_builder`, `2` "
            "`standalone_program` `maintest.f90`) match baseline. Sections 1, "
            "3, and 6 remain pinned to `cb2d2c4c5`.",
            "- **PR5 (`gyre` part 1, `99` of `201` rows):** generated "
            "call-graph reachability in "
            "`notes/audit/gyre_call_graph_2101.json` (`149` files, `928` "
            "procs, `123` reachable, `201/201` baseline `dead_code` rows "
            "unreachable from `gyre_mesa_m`), recategorizing `3` "
            "`string_m.fypp` rows to `unused_library_helper` with standalone "
            "frontend callers and updating `96` unreachable rows.",
            "- **PR6 (`gyre` part 2, remaining `102` of `201` rows):** "
            "updated all remaining unreachable `gyre` `dead_code` rows using "
            "`notes/audit/gyre_call_graph_2101.json` (naming `gyre_mesa_m` "
            "entry points and standalone callers).",
            "- **PR7 (remaining `49` `dead_code` rows across `adipls`, "
            "`eos`, `net`, `num`, `rates`, `star__io`, `star__solver`, "
            "`star__step`):** tightened MESA `26.4.1` unreachability and "
            "makefile-exclusion proofs (noting `cmparr` callers `dmpgsm`/"
            "`dmpmde` have 0 callers and `spline`/`splint` serve standalone "
            "`redistrb.d.x`). All 7 PRs (`PR1`-`PR7`) cover all `586` "
            "baseline rows across `terminal_output`, `fortran_io`, and "
            "`dead_code` (0 deferred `#2101` PRs remaining).",
            "- **Passing-group minor findings** (Section 5) were recorded "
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
        "--baseline-rev",
        type=str,
        default=DEFAULT_BASELINE_REV,
        help="Git revision holding the fixed baseline port_status_na tables.",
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
    payload, md_text = build_report(
        repo_root, mesa_dir, args.seed, baseline_rev=args.baseline_rev
    )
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
            f"#2101 audit report up to date (baseline "
            f"{payload['population_total']} rows, sample "
            f"{payload['sample_total']}, current "
            f"{payload['current_population_total']} rows, "
            f"{len(payload['corrections_applied'])} corrections, "
            f"seed {args.seed})."
        )
        return 0

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    print(
        f"Wrote {DEFAULT_JSON_RELPATH} and {DEFAULT_MD_RELPATH} (baseline "
        f"{payload['population_total']} rows, sample "
        f"{payload['sample_total']}, current "
        f"{payload['current_population_total']} rows, "
        f"{len(payload['corrections_applied'])} corrections, "
        f"seed {args.seed})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
