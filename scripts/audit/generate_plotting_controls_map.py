#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Map pgstar/pgbinary/astero_pgstar plotting controls (#2102).

Inspects the Python AST of the namelist readers under ``src/spyres/plotting/``
and populates ``plot_support``, ``plot_option``, ``evidence``, ``issues``, and
``notes`` on ``headless_plotting`` rows in ``controls_pgstar.toml``,
``controls_pgbinary.toml``, and ``controls_astero.toml`` while keeping
``status = "headless_plotting"`` and ``python_name = ""``.
"""

from __future__ import annotations

import argparse
import ast
import collections
import dataclasses
import json
import pathlib
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
MAP_DIR_REL: pathlib.Path = pathlib.Path("benchmarks") / "migration_map"
TARGET_FRAGMENTS: tuple[str, ...] = (
    "controls_pgstar.toml",
    "controls_pgbinary.toml",
    "controls_astero.toml",
)
GENERATED_TEST_REL: pathlib.Path = (
    pathlib.Path("tests") / "plotting" / "test_plotting_controls_map.py"
)
GENERATED_TEST_FUNC: str = (
    "test_every_mapped_plotting_control_affects_parsed_spec"
)
PLOT_NAMELISTS: frozenset[str] = frozenset(
    {"pgstar", "pgbinary", "astero_pgstar_controls"}
)
IGNORED_ISSUE: str = "#804"
IGNORED_EVIDENCE: str = (
    "test:tests/migrate/test_migration_map_nonruntime.py::"
    "test_headless_plotting_rows_accepted_with_no_runtime_effect"
)
_BLOCK_HEADER_RE: re.Pattern[str] = re.compile(r"^\s*\[\[rows\]\]\s*$")
_KEY_ASSIGN_RE: re.Pattern[str] = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)"
)
_IGNORED_NOTE: str = (
    "Headless plotting control: ignored by spyres.plotting (deferred to #804)."
)
_UNAPPLIED_NUM_PLOTS_NOTE: str = (
    "Headless plotting control: ignored by spyres.plotting (num_plots only "
    "sets a lower bound max(num_plots, max(names)) while empty names are "
    "skipped, so it does not alter the parsed grid; deferred to #804)."
)
_ENABLED_FLAG_APPROX_NOTE: str = (
    "Headless plotting control: approximated by spyres.plotting "
    "(renders static matplotlib figures instead of interactive PGPLOT windows "
    "or file cadence; any file enabling a flag wins across inlists)."
)


@dataclasses.dataclass(frozen=True, slots=True)
class ReaderRule:
    """One namelist-matching rule derived from the Python plotter AST."""

    reader_ref: str
    reader_kind: str
    namelists: frozenset[str]
    pattern: re.Pattern[str]
    approx_tails: Mapping[str, str] = dataclasses.field(default_factory=dict)
    ignored_tails: Mapping[str, str] = dataclasses.field(default_factory=dict)
    whole_rule_approx_note: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class PlotClassification:
    """Generated plotting-support metadata for one migration-map row."""

    plot_support: str
    plot_option: str
    evidence: str
    issues: list[str]
    notes: str
    reader_kind: str = ""


def _parse_module_ast(path: pathlib.Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise ValueError(f"function {name!r} not found in module AST")


def _extract_tail_literals(fn: ast.FunctionDef) -> tuple[str, ...]:
    tails: list[str] = []
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and node.left.id == "tail"
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.Eq)
            and len(node.comparators) == 1
            and isinstance(node.comparators[0], ast.Constant)
            and isinstance(node.comparators[0].value, str)
        ):
            val = node.comparators[0].value
            if val not in tails:
                tails.append(val)
    if not tails:
        raise ValueError(f"no 'tail == ...' comparisons found in {fn.name}")
    return tuple(tails)


def _extract_string_collection(node: ast.AST) -> frozenset[str]:
    if isinstance(node, ast.Call) and node.args:
        return _extract_string_collection(node.args[0])
    if isinstance(node, (ast.Set, ast.Tuple, ast.List)):
        out: set[str] = set()
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                out.add(elt.value)
        return frozenset(out)
    raise ValueError(f"unsupported literal collection node: {type(node)}")


def _extract_module_assign(tree: ast.Module, name: str) -> ast.expr:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    return node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == name
            and node.value is not None
        ):
            return node.value
    raise ValueError(f"module assignment {name!r} not found")


def _extract_fstring_prefix_stem(fn: ast.FunctionDef) -> str:
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if (
                    isinstance(tgt, ast.Name)
                    and tgt.id == "prefix"
                    and isinstance(node.value, ast.JoinedStr)
                    and node.value.values
                    and isinstance(node.value.values[0], ast.Constant)
                    and isinstance(node.value.values[0].value, str)
                ):
                    return node.value.values[0].value
    raise ValueError(f"prefix f-string not found in {fn.name}")


def _extract_grid_sub_keys(fn: ast.FunctionDef) -> tuple[str, ...]:
    keys: list[str] = []
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and node.left.id == "k_low"
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.In)
            and len(node.comparators) == 1
        ):
            vals = _extract_string_collection(node.comparators[0])
            keys.extend(sorted(vals))
    if not keys:
        raise ValueError(f"no 'k_low in (...)' literal set found in {fn.name}")
    return tuple(keys)


def _extract_stacked_panel_callers(
    dispatch_tree: ast.Module,
) -> list[tuple[str, frozenset[str]]]:
    callers: list[tuple[str, frozenset[str]]] = []
    for node in ast.walk(dispatch_tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_parse_stacked_panel_spec"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.JoinedStr)
            and node.args[1].values
            and isinstance(node.args[1].values[0], ast.Constant)
            and isinstance(node.args[1].values[0].value, str)
        ):
            continue
        stem = node.args[1].values[0].value
        is_binary_val: ast.expr | None = None
        for kw in node.keywords:
            if kw.arg == "is_binary":
                is_binary_val = kw.value
                break
        if isinstance(is_binary_val, ast.Constant) and (
            is_binary_val.value is False
        ):
            nls = frozenset({"pgstar"})
        else:
            nls = frozenset({"pgstar", "pgbinary"})
        callers.append((stem, nls))
    if not callers:
        raise ValueError("no _parse_stacked_panel_spec callers found")
    return callers


def _extract_allowed_blocks(fn: ast.FunctionDef) -> frozenset[str]:
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and node.left.id == "bname"
            and len(node.ops) == 1
            and isinstance(node.ops[0], (ast.In, ast.NotIn))
            and len(node.comparators) == 1
            and isinstance(node.comparators[0], ast.Tuple)
        ):
            return _extract_string_collection(node.comparators[0])
    raise ValueError(f"no 'bname in/not in (...)' tuple found in {fn.name}")


def _extract_cmd_namelist(fn: ast.FunctionDef) -> frozenset[str]:
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Compare)
            and isinstance(node.ops[0], ast.NotEq)
            and len(node.comparators) == 1
            and isinstance(node.comparators[0], ast.Constant)
            and isinstance(node.comparators[0].value, str)
            and node.comparators[0].value in ("pgstar", "pgbinary")
        ):
            return frozenset({node.comparators[0].value})
    raise ValueError(f"no target namelist filter found in {fn.name}")


def extract_reader_rules(repo_root: pathlib.Path) -> tuple[ReaderRule, ...]:
    """Derive plotter namelist reader rules directly from Python source AST."""
    plot_dir = repo_root / "src" / "spyres" / "plotting" / "pgstar"
    case_tree = _parse_module_ast(plot_dir / "case.py")
    grid_nl_tree = _parse_module_ast(plot_dir / "_grid_namelist.py")
    dispatch_tree = _parse_module_ast(plot_dir / "_grid_dispatch.py")
    text_tree = _parse_module_ast(plot_dir / "text.py")
    cmd_tree = _parse_module_ast(plot_dir / "cmd.py")

    rules: list[ReaderRule] = []

    flag_call = _extract_module_assign(case_tree, "_FLAG_RE")
    if not (
        isinstance(flag_call, ast.Call)
        and flag_call.args
        and isinstance(flag_call.args[0], ast.Constant)
        and isinstance(flag_call.args[0].value, str)
    ):
        raise ValueError("unexpected _FLAG_RE definition in case.py")
    flag_pat = re.compile(flag_call.args[0].value)
    flag_blocks = _extract_string_collection(
        _extract_module_assign(case_tree, "_PLOT_BLOCKS")
    )
    rules.append(
        ReaderRule(
            reader_ref="spyres.plotting.pgstar.case:enabled_panels",
            reader_kind="enabled_panels",
            namelists=flag_blocks,
            pattern=flag_pat,
            whole_rule_approx_note=_ENABLED_FLAG_APPROX_NOTE,
        )
    )

    grid_fn = _find_function(grid_nl_tree, "parse_grid_namelist")
    grid_stem = _extract_fstring_prefix_stem(grid_fn)
    grid_tails = _extract_tail_literals(grid_fn)
    grid_blocks = _extract_allowed_blocks(grid_fn)
    grid_sub_keys = _extract_grid_sub_keys(grid_fn)
    rules.append(
        ReaderRule(
            reader_ref=(
                "spyres.plotting.pgstar._grid_namelist:parse_grid_namelist"
            ),
            reader_kind="grid_star_sub",
            namelists=grid_blocks,
            pattern=re.compile(
                f"^(?:{'|'.join(re.escape(k) for k in grid_sub_keys)})$"
            ),
        )
    )
    rules.append(
        ReaderRule(
            reader_ref=(
                "spyres.plotting.pgstar._grid_namelist:parse_grid_namelist"
            ),
            reader_kind="grid",
            namelists=grid_blocks,
            pattern=re.compile(
                f"^{re.escape(grid_stem)}[1-9]_"
                f"(?P<tail>{'|'.join(re.escape(t) for t in grid_tails)})$"
            ),
            ignored_tails={"num_plots": _UNAPPLIED_NUM_PLOTS_NOTE},
        )
    )

    stacked_fn = _find_function(grid_nl_tree, "_parse_stacked_panel_spec")
    stacked_tails = _extract_tail_literals(stacked_fn)
    stacked_alt = "|".join(re.escape(t) for t in stacked_tails)
    for stem, nls in _extract_stacked_panel_callers(dispatch_tree):
        rules.append(
            ReaderRule(
                reader_ref=(
                    "spyres.plotting.pgstar._grid_namelist:"
                    "_parse_stacked_panel_spec"
                ),
                reader_kind=stem,
                namelists=nls,
                pattern=re.compile(
                    f"^{re.escape(stem)}[1-9]_(?P<tail>{stacked_alt})$"
                ),
            )
        )

    track_fn = _find_function(grid_nl_tree, "_parse_history_track_spec")
    track_stem = _extract_fstring_prefix_stem(track_fn)
    track_tails = _extract_tail_literals(track_fn)
    rules.append(
        ReaderRule(
            reader_ref=(
                "spyres.plotting.pgstar._grid_namelist:"
                "_parse_history_track_spec"
            ),
            reader_kind="history_track",
            namelists=frozenset({"pgstar", "pgbinary"}),
            pattern=re.compile(
                f"^{re.escape(track_stem)}[1-9]_"
                f"(?P<tail>{'|'.join(re.escape(t) for t in track_tails)})$"
            ),
        )
    )

    text_fn = _find_function(text_tree, "parse_inlist_text_summary_spec")
    text_stem = _extract_fstring_prefix_stem(text_fn)
    text_tails = _extract_tail_literals(text_fn)
    text_blocks = _extract_allowed_blocks(text_fn)
    rules.append(
        ReaderRule(
            reader_ref=(
                "spyres.plotting.pgstar.text:parse_inlist_text_summary_spec"
            ),
            reader_kind="text_summary",
            namelists=text_blocks,
            pattern=re.compile(
                f"^{re.escape(text_stem)}[1-9]_"
                f"(?P<tail>{'|'.join(re.escape(t) for t in text_tails)})$"
            ),
        )
    )

    cmd_fn = _find_function(cmd_tree, "parse_inlist_cmd_spec")
    cmd_stem = _extract_fstring_prefix_stem(cmd_fn)
    cmd_tails = _extract_tail_literals(cmd_fn)
    cmd_blocks = _extract_cmd_namelist(cmd_fn)
    rules.append(
        ReaderRule(
            reader_ref="spyres.plotting.pgstar.cmd:parse_inlist_cmd_spec",
            reader_kind="color_magnitude",
            namelists=cmd_blocks,
            pattern=re.compile(
                f"^{re.escape(cmd_stem)}[1-9]_"
                f"(?P<tail>{'|'.join(re.escape(t) for t in cmd_tails)})$"
            ),
        )
    )

    return tuple(rules)


def _verify_evidence_nodes_exist(
    repo_root: pathlib.Path,
) -> None:
    for tok in (
        IGNORED_EVIDENCE,
        f"test:{GENERATED_TEST_REL.as_posix()}::{GENERATED_TEST_FUNC}",
    ):
        rel_str, fn_name = tok[5:].split("::", 1)
        tree = _parse_module_ast(repo_root / rel_str)
        names = {
            node.name for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        if fn_name not in names:
            raise ValueError(f"missing test node referenced by map: {tok!r}")


def _evidence_for_row(namelist: str, mesa_name: str) -> str:
    return (
        f"test:{GENERATED_TEST_REL.as_posix()}::"
        f"{GENERATED_TEST_FUNC}[{namelist}:{mesa_name}]"
    )


def _render_generated_test(
    mapped_rows: Sequence[tuple[str, str, str]],
) -> str:
    header = '''# SPDX-License-Identifier: GPL-3.0-or-later
"""Generated single-control parsed-spec checks for plotting controls (#2102).

Do not edit by hand; regenerate with
``python scripts/audit/generate_plotting_controls_map.py``.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from spyres.plotting.pgstar import _grid_namelist, cmd, text
from spyres.plotting.pgstar import case as pgstar_case

MAPPED_PLOTTING_CONTROLS: tuple[tuple[str, str, str], ...] = (
'''
    body_lines = [
        f'    ("{nl}", "{mesa_name}", "{rkind}"),'
        for nl, mesa_name, rkind in mapped_rows
    ]
    footer = '''
)


def _write_inlist(path: pathlib.Path, namelist: str, body: str) -> pathlib.Path:
    path.write_text(f"&{namelist}\\n{body}/\\n", encoding="utf-8")
    return path


def _probe_differs(
    namelist: str,
    mesa_name: str,
    reader_kind: str,
    tmp_path: pathlib.Path,
) -> bool:
    low = mesa_name.lower()
    base_path = tmp_path / "base.inlist"
    mod_path = tmp_path / "mod.inlist"

    if reader_kind == "enabled_panels":
        base = pgstar_case.enabled_panels(
            [_write_inlist(base_path, namelist, "")]
        )
        mod = pgstar_case.enabled_panels(
            [_write_inlist(mod_path, namelist, f"  {mesa_name} = .true.\\n")]
        )
        return base != mod

    if reader_kind == "grid_star_sub":
        slot = "Star1" if low.startswith("star1") else "Star2"
        b_txt = (
            "  Grid1_num_rows = 1\\n"
            "  Grid1_num_cols = 1\\n"
            f"  Grid1_plot_name(1) = '{slot}'\\n"
            "  Grid1_plot_row(1) = 1\\n"
            "  Grid1_plot_col(1) = 1\\n"
        )
        base_g = _grid_namelist.parse_grid_namelist(
            _write_inlist(base_path, namelist, b_txt),
            grid_index=1,
            namelist_name=namelist,
        )
        mod_g = _grid_namelist.parse_grid_namelist(
            _write_inlist(
                mod_path, namelist, f"{b_txt}  {mesa_name} = 'TRho'\\n"
            ),
            grid_index=1,
            namelist_name=namelist,
        )
        return base_g != mod_g

    if reader_kind == "grid":
        match = re.match(r"^grid([1-9])_([a-z_]+)$", low)
        assert match is not None
        idx, tail = int(match.group(1)), match.group(2)
        b_txt = (
            f"  Grid{idx}_num_rows = 2\\n"
            f"  Grid{idx}_num_cols = 2\\n"
            f"  Grid{idx}_plot_name(1) = 'HR'\\n"
            f"  Grid{idx}_plot_row(1) = 1\\n"
            f"  Grid{idx}_plot_col(1) = 1\\n"
        )
        grid_vals = {
            "num_rows": f"  Grid{idx}_num_rows = 4\\n",
            "num_cols": f"  Grid{idx}_num_cols = 4\\n",
            "title": f"  Grid{idx}_title = 'Probe Title'\\n",
            "plot_name": f"  Grid{idx}_plot_name(1) = 'TRho'\\n",
            "plot_row": f"  Grid{idx}_plot_row(1) = 2\\n",
            "plot_col": f"  Grid{idx}_plot_col(1) = 2\\n",
            "plot_rowspan": f"  Grid{idx}_plot_rowspan(1) = 2\\n",
            "plot_colspan": f"  Grid{idx}_plot_colspan(1) = 2\\n",
        }
        base_g = _grid_namelist.parse_grid_namelist(
            _write_inlist(base_path, namelist, b_txt),
            grid_index=idx,
            namelist_name=namelist,
        )
        mod_g = _grid_namelist.parse_grid_namelist(
            _write_inlist(mod_path, namelist, b_txt + grid_vals[tail]),
            grid_index=idx,
            namelist_name=namelist,
        )
        return base_g != mod_g

    if reader_kind in ("profile_panels", "history_panels"):
        match = re.match(
            r"^(profile_panels|history_panels)([1-9])_([a-z_]+)$", low
        )
        assert match is not None
        fam, idx, tail = match.group(1), int(match.group(2)), match.group(3)
        is_bin = namelist == "pgbinary"
        b_txt = (
            f"  {fam}{idx}_num_panels = 2\\n"
            f"  {fam}{idx}_yaxis_name(1) = 'logT'\\n"
            f"  {fam}{idx}_yaxis_name(2) = 'logRho'\\n"
        )
        stacked_vals = {
            "xaxis_name": f"  {fam}{idx}_xaxis_name = 'probe_x'\\n",
            "num_panels": f"  {fam}{idx}_num_panels = 1\\n",
            "yaxis_name": f"  {fam}{idx}_yaxis_name(1) = 'probe_y'\\n",
            "other_yaxis_name": (
                f"  {fam}{idx}_other_yaxis_name(1) = 'probe_oy'\\n"
            ),
        }
        base_s = _grid_namelist._parse_stacked_panel_spec(
            _write_inlist(base_path, namelist, b_txt),
            f"{fam}{idx}_",
            is_binary=is_bin,
        )
        mod_s = _grid_namelist._parse_stacked_panel_spec(
            _write_inlist(mod_path, namelist, b_txt + stacked_vals[tail]),
            f"{fam}{idx}_",
            is_binary=is_bin,
        )
        return base_s != mod_s

    if reader_kind == "history_track":
        match = re.match(r"^history_track([1-9])_([a-z_]+)$", low)
        assert match is not None
        idx, tail = int(match.group(1)), match.group(2)
        is_bin = namelist == "pgbinary"
        track_vals = {
            "xname": f"  History_Track{idx}_xname = 'probe_x'\\n",
            "yname": f"  History_Track{idx}_yname = 'probe_y'\\n",
            "reverse_xaxis": f"  History_Track{idx}_reverse_xaxis = .false.\\n",
            "reverse_yaxis": f"  History_Track{idx}_reverse_yaxis = .true.\\n",
        }
        base_t = _grid_namelist._parse_history_track_spec(
            _write_inlist(base_path, namelist, ""), idx, is_binary=is_bin
        )
        mod_t = _grid_namelist._parse_history_track_spec(
            _write_inlist(mod_path, namelist, track_vals[tail]),
            idx,
            is_binary=is_bin,
        )
        return base_t != mod_t

    if reader_kind == "text_summary":
        match = re.match(r"^text_summary([1-9])_([a-z_]+)$", low)
        assert match is not None
        idx, tail = int(match.group(1)), match.group(2)
        b_txt = (
            f"  Text_Summary{idx}_num_rows = 2\\n"
            f"  Text_Summary{idx}_num_cols = 2\\n"
            f"  Text_Summary{idx}_name(1,1) = 'model_number'\\n"
        )
        ts_vals = {
            "num_rows": f"  Text_Summary{idx}_num_rows = 4\\n",
            "num_cols": f"  Text_Summary{idx}_num_cols = 4\\n",
            "title": f"  Text_Summary{idx}_title = 'Probe Title'\\n",
            "name": f"  Text_Summary{idx}_name(1,1) = 'probe_col'\\n",
        }
        base_ts = text.parse_inlist_text_summary_spec(
            _write_inlist(base_path, namelist, b_txt),
            summary_index=idx,
            namelist_name=namelist,
        )
        mod_ts = text.parse_inlist_text_summary_spec(
            _write_inlist(mod_path, namelist, b_txt + ts_vals[tail]),
            summary_index=idx,
            namelist_name=namelist,
        )
        return base_ts != mod_ts

    if reader_kind == "color_magnitude":
        match = re.match(r"^color_magnitude([1-9])_([a-z0-9_]+)$", low)
        assert match is not None
        idx, tail = int(match.group(1)), match.group(2)
        b_txt = (
            f"  Color_magnitude{idx}_xaxis1_name = 'abs_mag_B'\\n"
            f"  Color_magnitude{idx}_num_panels = 2\\n"
            f"  Color_magnitude{idx}_yaxis1_name(1) = 'abs_mag_V'\\n"
            f"  Color_magnitude{idx}_yaxis1_name(2) = 'abs_mag_I'\\n"
        )
        cmd_vals = {
            "xaxis1_name": (
                f"  Color_magnitude{idx}_xaxis1_name = 'abs_mag_U'\\n"
            ),
            "xaxis2_name": (
                f"  Color_magnitude{idx}_xaxis2_name = 'abs_mag_V'\\n"
            ),
            "xaxis_reversed": (
                f"  Color_magnitude{idx}_xaxis_reversed = .true.\\n"
            ),
            "title": f"  Color_magnitude{idx}_title = 'Probe CMD'\\n",
            "num_panels": f"  Color_magnitude{idx}_num_panels = 1\\n",
            "yaxis1_name": (
                f"  Color_magnitude{idx}_yaxis1_name(1) = 'abs_mag_R'\\n"
            ),
            "yaxis2_name": (
                f"  Color_magnitude{idx}_yaxis2_name(1) = 'abs_mag_K'\\n"
            ),
            "other_yaxis1_name": (
                f"  Color_magnitude{idx}_other_yaxis1_name(1) = 'abs_mag_J'\\n"
            ),
            "other_yaxis2_name": (
                f"  Color_magnitude{idx}_other_yaxis2_name(1) = 'abs_mag_H'\\n"
            ),
            "yaxis_reversed": (
                f"  Color_magnitude{idx}_yaxis_reversed(1) = .true.\\n"
            ),
            "other_yaxis_reversed": (
                f"  Color_magnitude{idx}_other_yaxis_reversed(1) = .true.\\n"
            ),
        }
        base_c = cmd.parse_inlist_cmd_spec(
            _write_inlist(base_path, namelist, b_txt), panel_index=idx
        )
        mod_c = cmd.parse_inlist_cmd_spec(
            _write_inlist(mod_path, namelist, b_txt + cmd_vals[tail]),
            panel_index=idx,
        )
        return base_c != mod_c

    raise ValueError(f"unknown reader_kind: {reader_kind!r}")


@pytest.mark.parametrize(
    ("namelist", "mesa_name", "reader_kind"),
    MAPPED_PLOTTING_CONTROLS,
    ids=[f"{nl}:{name}" for nl, name, _rk in MAPPED_PLOTTING_CONTROLS],
)
def test_every_mapped_plotting_control_affects_parsed_spec(
    namelist: str,
    mesa_name: str,
    reader_kind: str,
    tmp_path: pathlib.Path,
) -> None:
    """Each honoured/approximated plotting control changes the parsed spec."""
    assert _probe_differs(namelist, mesa_name, reader_kind, tmp_path)
'''
    return header + "\n".join(body_lines) + footer


def classify_plotting_control(
    namelist: str,
    mesa_name: str,
    rules: Sequence[ReaderRule],
) -> PlotClassification:
    """Classify a control row in pgstar, pgbinary, or astero_pgstar."""
    nl = namelist.strip().lower()
    low = mesa_name.strip().lower()
    for rule in rules:
        if nl not in rule.namelists:
            continue
        match = rule.pattern.match(low)
        if match is None:
            continue
        tail = match.groupdict().get("tail", "")
        if tail and tail in rule.ignored_tails:
            return PlotClassification(
                plot_support="ignored",
                plot_option="",
                evidence=IGNORED_EVIDENCE,
                issues=[IGNORED_ISSUE],
                notes=rule.ignored_tails[tail],
            )
        option = f"{rule.reader_ref}:{low}"
        ev = _evidence_for_row(nl, mesa_name)
        if rule.whole_rule_approx_note:
            return PlotClassification(
                plot_support="approximated",
                plot_option=option,
                evidence=ev,
                issues=[],
                notes=rule.whole_rule_approx_note,
                reader_kind=rule.reader_kind,
            )
        if tail and tail in rule.approx_tails:
            return PlotClassification(
                plot_support="approximated",
                plot_option=option,
                evidence=ev,
                issues=[],
                notes=rule.approx_tails[tail],
                reader_kind=rule.reader_kind,
            )
        return PlotClassification(
            plot_support="honoured",
            plot_option=option,
            evidence=ev,
            issues=[],
            notes=(
                f"Headless plotting control: honoured by spyres.plotting "
                f"({rule.reader_ref})."
            ),
            reader_kind=rule.reader_kind,
        )
    return PlotClassification(
        plot_support="ignored",
        plot_option="",
        evidence=IGNORED_EVIDENCE,
        issues=[IGNORED_ISSUE],
        notes=_IGNORED_NOTE,
    )


def _format_toml_value(value: str | list[str]) -> str:
    return json.dumps(value, ensure_ascii=False)


def _patch_fragment(
    original_text: str,
    updates_by_index: Mapping[int, Mapping[str, str | list[str]]],
    inserts_by_index: Mapping[int, Mapping[str, str]],
    deletes_by_index: Mapping[int, frozenset[str]] | None = None,
) -> str:
    if not updates_by_index and not inserts_by_index and not deletes_by_index:
        return original_text
    lines = original_text.splitlines(keepends=True)
    current_idx = -1
    pending_inserts: dict[str, str] = {}
    out: list[str] = []

    def _emit_after_status(newline: str) -> None:
        for k in ("plot_support", "plot_option"):
            if k in pending_inserts:
                val = pending_inserts.pop(k)
                out.append(f"{k} = {_format_toml_value(val)}{newline}")

    for line in lines:
        stripped_nl = line.rstrip("\r\n")
        newline = line[len(stripped_nl) :] or "\n"
        if _BLOCK_HEADER_RE.match(stripped_nl):
            if pending_inserts:
                _emit_after_status(newline)
                pending_inserts.clear()
            current_idx += 1
            pending_inserts = dict(inserts_by_index.get(current_idx, {}))
            out.append(line)
            continue

        block_updates = updates_by_index.get(current_idx)
        block_deletes = (
            deletes_by_index.get(current_idx, frozenset())
            if deletes_by_index
            else frozenset()
        )
        key_match = _KEY_ASSIGN_RE.match(stripped_nl)
        if key_match is not None:
            key = key_match.group(1)
            if key in block_deletes:
                continue
            if block_updates is not None and key in block_updates:
                new_val = block_updates[key]
                out.append(f"{key} = {_format_toml_value(new_val)}{newline}")
                if key == "status" and pending_inserts:
                    _emit_after_status(newline)
                continue
            out.append(line)
            if key == "status" and pending_inserts:
                _emit_after_status(newline)
            continue
        out.append(line)

    if pending_inserts:
        _emit_after_status("\n")
    updated = "".join(out)
    tomllib.loads(updated)
    return updated


def run_generator(
    repo_root: pathlib.Path,
    *,
    check_only: bool,
) -> tuple[int, dict[str, int], list[str]]:
    """Apply or check generated plotting-control metadata and test file."""
    rules = extract_reader_rules(repo_root)

    map_dir = repo_root / MAP_DIR_REL
    counts: collections.Counter[str] = collections.Counter()
    diffs: list[str] = []
    mapped_rows: list[tuple[str, str, str]] = []

    for filename in TARGET_FRAGMENTS:
        frag_path = map_dir / filename
        raw_text = frag_path.read_text(encoding="utf-8")
        data = tomllib.loads(raw_text)
        rows = data.get("rows", [])
        updates_by_index: dict[int, dict[str, str | list[str]]] = {}
        inserts_by_index: dict[int, dict[str, str]] = {}
        deletes_by_index: dict[int, frozenset[str]] = {}

        for idx, row in enumerate(rows):
            nl = str(row.get("namelist", "")).strip().lower()
            status = str(row.get("status", ""))
            if nl not in PLOT_NAMELISTS or status != "headless_plotting":
                continue
            mesa_name = str(row.get("mesa_name", ""))
            cls = classify_plotting_control(nl, mesa_name, rules)
            counts[cls.plot_support] += 1
            counts[f"{nl}:{cls.plot_support}"] += 1
            if cls.plot_support in ("honoured", "approximated"):
                mapped_rows.append((nl, mesa_name, cls.reader_kind))

            row_updates: dict[str, str | list[str]] = {}
            row_inserts: dict[str, str] = {}
            row_deletes: set[str] = set()
            for field_name, target_val in (
                ("plot_support", cls.plot_support),
                ("plot_option", cls.plot_option),
                ("evidence", cls.evidence),
                ("issues", cls.issues),
                ("notes", cls.notes),
            ):
                if field_name == "plot_option" and target_val == "":
                    if field_name in row:
                        row_deletes.add(field_name)
                    continue
                if field_name in row:
                    cur = row[field_name]
                    if cur != target_val:
                        row_updates[field_name] = target_val
                elif target_val != "":
                    row_inserts[field_name] = str(target_val)
            if row_updates:
                updates_by_index[idx] = row_updates
            if row_inserts:
                inserts_by_index[idx] = row_inserts
            if row_deletes:
                deletes_by_index[idx] = frozenset(row_deletes)

        if updates_by_index or inserts_by_index or deletes_by_index:
            changed_rows = len(
                set(updates_by_index)
                | set(inserts_by_index)
                | set(deletes_by_index)
            )
            diffs.append(f"{filename}: {changed_rows} row(s) differ")
            if not check_only:
                patched = _patch_fragment(
                    raw_text,
                    updates_by_index,
                    inserts_by_index,
                    deletes_by_index,
                )
                frag_path.write_text(patched, encoding="utf-8", newline="\n")

    mapped_rows.sort(key=lambda item: (item[0], item[1].lower(), item[1]))
    test_path = repo_root / GENERATED_TEST_REL
    expected_test = _render_generated_test(mapped_rows)
    current_test = (
        test_path.read_text(encoding="utf-8") if test_path.is_file() else None
    )
    if current_test != expected_test:
        diffs.append(f"{GENERATED_TEST_REL.as_posix()}: out of date")
        if not check_only:
            test_path.parent.mkdir(parents=True, exist_ok=True)
            test_path.write_text(expected_test, encoding="utf-8", newline="\n")

    if not check_only or not diffs:
        _verify_evidence_nodes_exist(repo_root)

    rc = 1 if (check_only and diffs) else 0
    return rc, dict(sorted(counts.items())), diffs


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``generate_plotting_controls_map.py``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail with exit 1 if any fragment would change.",
    )
    ns = parser.parse_args(argv)
    rc, counts, diffs = run_generator(
        ns.repo_root.resolve(), check_only=bool(ns.check)
    )
    summary = (
        f"honoured={counts.get('honoured', 0)} "
        f"approximated={counts.get('approximated', 0)} "
        f"ignored={counts.get('ignored', 0)}"
    )
    if ns.check and diffs:
        print(
            "plotting controls map out of date: " + "; ".join(diffs),
            file=sys.stderr,
        )
        print(summary, file=sys.stderr)
        return 1
    print(f"plotting controls map OK: {summary}")
    for key, val in counts.items():
        if ":" in key:
            print(f"  {key}: {val}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
