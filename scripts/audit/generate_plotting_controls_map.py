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
PLOT_NAMELISTS: frozenset[str] = frozenset(
    {"pgstar", "pgbinary", "astero_pgstar_controls"}
)
IGNORED_ISSUE: str = "#804"
IGNORED_EVIDENCE: str = (
    "test:tests/migrate/test_migration_map_nonruntime.py::"
    "test_headless_plotting_rows_accepted_with_no_runtime_effect"
)
READER_TEST_ALL: str = (
    "test:tests/plotting/test_plotting_pgstar_case.py::"
    "test_grid_namelist_and_panel_specs_parse_all_reader_keys"
)
ENABLED_PANELS_TESTS: str = (
    "test:tests/plotting/test_plotting_pgstar_case.py::"
    "test_enabled_panels_lists_only_true_flags_with_output_kinds "
    "test:tests/plotting/test_plotting_pgstar_case.py::"
    "test_enabled_panels_any_file_enabling_wins_over_other_files"
)
GRID_TESTS: str = (
    "test:tests/plotting/test_plotting_inc2.py::"
    "test_pgstar_history_tracks_panels_and_inlist_grid_composer "
    f"{READER_TEST_ALL}"
)
TEXT_SUMMARY_TESTS: str = (
    "test:tests/plotting/test_plotting_inc3.py::"
    "test_text_summary_renders_defaults_and_inlist_2d_layouts "
    f"{READER_TEST_ALL}"
)
CMD_TESTS: str = (
    "test:tests/plotting/test_plotting_inc3.py::"
    "test_color_magnitude_explicit_inlist_autodetect_and_grid "
    "test:tests/plotting/test_plotting_inc3.py::"
    "test_parse_inlist_cmd_spec_omitted_reversals_default_false "
    "test:tests/plotting/test_plotting_inc3.py::"
    "test_parse_inlist_cmd_spec_indexed_reversals_apply_per_panel "
    f"{READER_TEST_ALL}"
)
_BLOCK_HEADER_RE: re.Pattern[str] = re.compile(r"^\s*\[\[rows\]\]\s*$")
_KEY_ASSIGN_RE: re.Pattern[str] = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)"
)
_IGNORED_NOTE: str = (
    "Headless plotting control: ignored by spyres.plotting (deferred to #804)."
)
_ENABLED_FLAG_APPROX_NOTE: str = (
    "Headless plotting control: approximated by spyres.plotting "
    "(renders static matplotlib figures instead of interactive PGPLOT windows "
    "or file cadence; any file enabling a flag wins across inlists)."
)
_GRID_NUM_PLOTS_APPROX_NOTE: str = (
    "Headless plotting control: approximated by spyres.plotting "
    "(used as a lower-bound slot count max(num_plots, max(names)) instead of "
    "truncating higher-numbered slots)."
)


@dataclasses.dataclass(frozen=True, slots=True)
class ReaderRule:
    """One namelist-matching rule derived from the Python plotter AST."""

    reader_ref: str
    namelists: frozenset[str]
    pattern: re.Pattern[str]
    evidence: str
    approx_tails: Mapping[str, str] = dataclasses.field(default_factory=dict)
    whole_rule_approx_note: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class PlotClassification:
    """Generated plotting-support metadata for one migration-map row."""

    plot_support: str
    plot_option: str
    evidence: str
    issues: list[str]
    notes: str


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
            namelists=flag_blocks,
            pattern=flag_pat,
            evidence=ENABLED_PANELS_TESTS,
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
            namelists=grid_blocks,
            pattern=re.compile(
                f"^(?:{'|'.join(re.escape(k) for k in grid_sub_keys)})$"
            ),
            evidence=GRID_TESTS,
        )
    )
    rules.append(
        ReaderRule(
            reader_ref=(
                "spyres.plotting.pgstar._grid_namelist:parse_grid_namelist"
            ),
            namelists=grid_blocks,
            pattern=re.compile(
                f"^{re.escape(grid_stem)}[1-9]_"
                f"(?P<tail>{'|'.join(re.escape(t) for t in grid_tails)})$"
            ),
            evidence=GRID_TESTS,
            approx_tails={"num_plots": _GRID_NUM_PLOTS_APPROX_NOTE},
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
                namelists=nls,
                pattern=re.compile(
                    f"^{re.escape(stem)}[1-9]_(?P<tail>{stacked_alt})$"
                ),
                evidence=READER_TEST_ALL,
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
            namelists=frozenset({"pgstar", "pgbinary"}),
            pattern=re.compile(
                f"^{re.escape(track_stem)}[1-9]_"
                f"(?P<tail>{'|'.join(re.escape(t) for t in track_tails)})$"
            ),
            evidence=READER_TEST_ALL,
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
            namelists=text_blocks,
            pattern=re.compile(
                f"^{re.escape(text_stem)}[1-9]_"
                f"(?P<tail>{'|'.join(re.escape(t) for t in text_tails)})$"
            ),
            evidence=TEXT_SUMMARY_TESTS,
        )
    )

    cmd_fn = _find_function(cmd_tree, "parse_inlist_cmd_spec")
    cmd_stem = _extract_fstring_prefix_stem(cmd_fn)
    cmd_tails = _extract_tail_literals(cmd_fn)
    cmd_blocks = _extract_cmd_namelist(cmd_fn)
    rules.append(
        ReaderRule(
            reader_ref="spyres.plotting.pgstar.cmd:parse_inlist_cmd_spec",
            namelists=cmd_blocks,
            pattern=re.compile(
                f"^{re.escape(cmd_stem)}[1-9]_"
                f"(?P<tail>{'|'.join(re.escape(t) for t in cmd_tails)})$"
            ),
            evidence=CMD_TESTS,
        )
    )

    return tuple(rules)


def _verify_evidence_nodes_exist(
    repo_root: pathlib.Path, rules: Sequence[ReaderRule]
) -> None:
    cache: dict[pathlib.Path, set[str]] = {}
    tokens: set[str] = {IGNORED_EVIDENCE}
    for rule in rules:
        tokens.update(rule.evidence.split())
    for tok in sorted(tokens):
        if not tok.startswith("test:") or "::" not in tok:
            raise ValueError(f"evidence token must be test:<node>: {tok!r}")
        rel_str, fn_name = tok[5:].split("::", 1)
        path = repo_root / rel_str
        if path not in cache:
            tree = _parse_module_ast(path)
            cache[path] = {
                node.name
                for node in tree.body
                if isinstance(node, ast.FunctionDef)
            }
        if fn_name not in cache[path]:
            raise ValueError(f"missing test node referenced by map: {tok!r}")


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
        option = f"{rule.reader_ref}:{low}"
        tail = match.groupdict().get("tail", "")
        if rule.whole_rule_approx_note:
            return PlotClassification(
                plot_support="approximated",
                plot_option=option,
                evidence=rule.evidence,
                issues=[],
                notes=rule.whole_rule_approx_note,
            )
        if tail and tail in rule.approx_tails:
            return PlotClassification(
                plot_support="approximated",
                plot_option=option,
                evidence=rule.evidence,
                issues=[],
                notes=rule.approx_tails[tail],
            )
        return PlotClassification(
            plot_support="honoured",
            plot_option=option,
            evidence=rule.evidence,
            issues=[],
            notes=(
                f"Headless plotting control: honoured by spyres.plotting "
                f"({rule.reader_ref})."
            ),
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
) -> str:
    if not updates_by_index and not inserts_by_index:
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
        key_match = _KEY_ASSIGN_RE.match(stripped_nl)
        if key_match is not None:
            key = key_match.group(1)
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
    """Apply or verify generated plotting-control metadata."""
    rules = extract_reader_rules(repo_root)
    _verify_evidence_nodes_exist(repo_root, rules)

    map_dir = repo_root / MAP_DIR_REL
    counts: collections.Counter[str] = collections.Counter()
    diffs: list[str] = []

    for filename in TARGET_FRAGMENTS:
        frag_path = map_dir / filename
        raw_text = frag_path.read_text(encoding="utf-8")
        data = tomllib.loads(raw_text)
        rows = data.get("rows", [])
        updates_by_index: dict[int, dict[str, str | list[str]]] = {}
        inserts_by_index: dict[int, dict[str, str]] = {}

        for idx, row in enumerate(rows):
            nl = str(row.get("namelist", "")).strip().lower()
            status = str(row.get("status", ""))
            if nl not in PLOT_NAMELISTS or status != "headless_plotting":
                continue
            mesa_name = str(row.get("mesa_name", ""))
            cls = classify_plotting_control(nl, mesa_name, rules)
            counts[cls.plot_support] += 1
            counts[f"{nl}:{cls.plot_support}"] += 1

            row_updates: dict[str, str | list[str]] = {}
            row_inserts: dict[str, str] = {}
            for field_name, target_val in (
                ("plot_support", cls.plot_support),
                ("plot_option", cls.plot_option),
                ("evidence", cls.evidence),
                ("issues", cls.issues),
                ("notes", cls.notes),
            ):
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

        if updates_by_index or inserts_by_index:
            changed_rows = len(set(updates_by_index) | set(inserts_by_index))
            diffs.append(f"{filename}: {changed_rows} row(s) differ")
            if not check_only:
                patched = _patch_fragment(
                    raw_text, updates_by_index, inserts_by_index
                )
                frag_path.write_text(patched, encoding="utf-8", newline="\n")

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
