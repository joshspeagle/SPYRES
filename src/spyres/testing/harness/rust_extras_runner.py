# SPDX-License-Identifier: GPL-3.0-or-later
"""Subprocess runner for standalone Rust extras binaries (``#1835``).

Executes ``star``, ``binary``, and ``astero`` cases through a compiled
static-dispatch extras binary (for example ``spyres-examples-extras``) while
preserving fail-closed dispatch, wall-time/RSS/step-cap guards, multi-stage
shared-``LOGS`` snapshots, declared artifact harvesting, and
``spyres-run-record/1`` validation.

Note: This module avoids top-level ``spyres._rust`` imports so pure-Python
unit tests can exercise handler resolution, command construction, multi-stage
``./rn`` planning, and subprocess supervision without a compiled extension.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

from spyres.data import fetch
from spyres.testing.harness import (
    _trace_types,
    case_manifest,
    run_record_gate,
)

__all__ = [
    "RustExtrasDispatchError",
    "build_rust_extras_command",
    "default_rust_extras_binary",
    "extras_source_digest",
    "load_stock_extras_digests",
    "query_linked_handlers",
    "resolve_case_rust_dispatch",
    "resolve_rust_extras_binary",
    "run_rust_extras_case",
]

_BINARY_NAME = "spyres-examples-extras"
_MONITOR_INTERVAL_SEC = 10.0
_STEP_OVERRUN_STATUS = "step_overrun"
_INCLUDE_RE = re.compile(r'include\s+[\'"]([^\'"]+)[\'"]', re.IGNORECASE)
_STAGE_LABEL_RE = re.compile(r"[^A-Za-z0-9._-]")
_LOG_DIR_RE = re.compile(
    r"^\s*log_directory\s*=\s*['\"]([^'\"]+)['\"]",
    re.IGNORECASE | re.MULTILINE,
)
_WRITE_PROFILES_RE = re.compile(
    r"^\s*write_profiles_flag\s*=\s*(\.(?:true|false)\.)",
    re.IGNORECASE | re.MULTILINE,
)
_EXTRA_CTRL_RE = re.compile(
    r"^\s*extra_controls_inlist\w*(?:\(\s*\d+\s*\))?\s*=\s*"
    r"['\"]([^'\"]+)['\"]",
    re.IGNORECASE | re.MULTILINE,
)
_SKIP_SNAPSHOT_TOP = frozenset({"docs", ".mesa_temp_cache"})
_SKIP_HARVEST_NAMES = frozenset({"rn", ".rn_stage_capture", "inlist"})
_STREAMED_HISTORY_NAMES = frozenset(
    {"history.data", "map_history.data", "binary_history.data"}
)

_HANDLER_CACHE: dict[tuple[str, int, int], dict[str, tuple[str, ...]]] = {}


class RustExtrasDispatchError(ValueError):
    """Raised when Rust extras binary resolution or dispatch fails closed."""


def default_rust_extras_binary(
    repo_root: pathlib.Path | None = None,
) -> pathlib.Path | None:
    """Return the first existing default ``spyres-examples-extras`` binary."""
    root = case_manifest.repo_root() if repo_root is None else repo_root
    target_root = root / "examples" / "extras" / "target"
    for profile in ("release", "ci"):
        cand = target_root / profile / _BINARY_NAME
        if cand.is_file():
            return cand
    return None


def resolve_rust_extras_binary(
    bin_path: str | pathlib.Path | None = None,
    *,
    repo_root: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve and validate the compiled Rust extras runner binary.

    Checks ``bin_path``, then ``SPYRES_RUST_EXTRAS_BIN``, then
    ``examples/extras/target/{release,ci}/spyres-examples-extras``.

    Raises:
        RustExtrasDispatchError: If no executable binary is found.
    """
    raw = str(bin_path).strip() if bin_path is not None else ""
    if not raw:
        raw = os.environ.get("SPYRES_RUST_EXTRAS_BIN", "").strip()
    if raw:
        cand = pathlib.Path(raw).expanduser()
    else:
        found = default_rust_extras_binary(repo_root)
        if found is None:
            raise RustExtrasDispatchError(
                "no Rust extras runner binary found; pass --rust-extras-bin "
                "or set SPYRES_RUST_EXTRAS_BIN after running "
                "'cargo build --manifest-path examples/extras/Cargo.toml "
                "--release'"
            )
        cand = found
    if not cand.is_file():
        raise RustExtrasDispatchError(
            f"Rust extras runner binary does not exist: {cand}"
        )
    if not os.access(cand, os.X_OK):
        raise RustExtrasDispatchError(
            f"Rust extras runner binary is not executable: {cand}"
        )
    return cand


def query_linked_handlers(
    bin_path: pathlib.Path,
    *,
    use_cache: bool = True,
) -> dict[str, tuple[str, ...]]:
    """Query linked handlers per suite via ``--list-handlers-json``.

    Raises:
        RustExtrasDispatchError: If the binary fails or emits invalid JSON.
    """
    resolved = bin_path.resolve()
    try:
        st = resolved.stat()
    except OSError as exc:
        raise RustExtrasDispatchError(
            f"cannot stat Rust extras binary {bin_path}: {exc}"
        ) from exc
    cache_key = (str(resolved), st.st_mtime_ns, st.st_size)
    if use_cache and cache_key in _HANDLER_CACHE:
        return _HANDLER_CACHE[cache_key]

    try:
        proc = subprocess.run(
            [str(resolved), "--list-handlers-json"],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RustExtrasDispatchError(
            f"failed to run {resolved} --list-handlers-json: {exc}"
        ) from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RustExtrasDispatchError(
            f"{resolved} --list-handlers-json exited {proc.returncode}: "
            f"{detail}"
        )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RustExtrasDispatchError(
            f"{resolved} --list-handlers-json emitted invalid JSON: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise RustExtrasDispatchError(
            f"{resolved} --list-handlers-json must return a JSON object"
        )
    out: dict[str, tuple[str, ...]] = {}
    for suite in _trace_types.VALID_SUITES:
        raw_list = payload.get(suite)
        if not isinstance(raw_list, list) or not all(
            isinstance(item, str) for item in raw_list
        ):
            raise RustExtrasDispatchError(
                f"{resolved} --list-handlers-json field {suite!r} must be "
                "a list of strings"
            )
        out[suite] = tuple(raw_list)
    if use_cache:
        _HANDLER_CACHE[cache_key] = out
    return out


def _load_fortran_source(case_dir: pathlib.Path, rel_name: str) -> str:
    src_dir = case_dir / "src"
    target = src_dir / rel_name
    if not target.is_file():
        return ""
    raw = target.read_text(encoding="utf-8", errors="replace")
    parts = [raw]
    for inc_name in _INCLUDE_RE.findall(raw):
        inc_path = src_dir / inc_name
        if inc_path.is_file():
            parts.append(inc_path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)


def _normalize_fortran(text: str) -> str:
    lines = [
        line.split("!", 1)[0].strip().lower() for line in text.splitlines()
    ]
    non_empty = [line for line in lines if line]
    return re.sub(r"\s+", " ", " ".join(non_empty))


def extras_source_digest(case_dir: pathlib.Path | str) -> str:
    """Compute the normalized extras SHA-256 matching ``tests.case_extras``."""
    root = pathlib.Path(case_dir)
    texts: list[str] = []
    for rel_name in ("run_star_extras.f90", "run_binary_extras.f90"):
        raw = _load_fortran_source(root, rel_name)
        texts.append(_normalize_fortran(raw) if raw else "")
    return hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest()


def load_stock_extras_digests(
    repo_root: pathlib.Path | None = None,
) -> frozenset[str]:
    """Read ``STOCK_EXTRAS_DIGESTS`` from ``tests/case_extras/__init__.py``.

    Uses ``ast.parse`` so ``tests.case_extras`` (which imports
    ``spyres._rust`` via ``rsp_extras``) does not need to be loaded.

    Raises:
        RustExtrasDispatchError: If ``STOCK_EXTRAS_DIGESTS`` cannot be parsed.
    """
    root = case_manifest.repo_root() if repo_root is None else repo_root
    init_path = root / "tests" / "case_extras" / "__init__.py"
    if not init_path.is_file():
        raise RustExtrasDispatchError(
            f"cannot locate stock extras digests at {init_path}"
        )
    tree = ast.parse(
        init_path.read_text(encoding="utf-8"), filename=str(init_path)
    )
    for node in tree.body:
        target_name: str | None = None
        value_node: ast.expr | None = None
        if isinstance(node, ast.AnnAssign) and isinstance(
            node.target, ast.Name
        ):
            target_name = node.target.id
            value_node = node.value
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            target_name = node.targets[0].id
            value_node = node.value
        if target_name != "STOCK_EXTRAS_DIGESTS" or value_node is None:
            continue
        if (
            isinstance(value_node, ast.Call)
            and isinstance(value_node.func, ast.Name)
            and value_node.func.id == "frozenset"
            and len(value_node.args) == 1
        ):
            literal = ast.literal_eval(value_node.args[0])
            if isinstance(literal, (set, frozenset, list, tuple)) and all(
                isinstance(x, str) for x in literal
            ):
                return frozenset(literal)
    raise RustExtrasDispatchError(
        f"failed to parse STOCK_EXTRAS_DIGESTS from {init_path}"
    )


def _match_python_handler_present(
    suite: str,
    case_dir: pathlib.Path,
) -> bool:
    """Return True if ``tests.case_extras`` matches a custom Python handler."""
    try:
        from tests.case_extras import match_case_extras
    except ImportError:
        return False
    return match_case_extras(suite, case_dir) is not None


def _candidate_handler_keys(suite: str, case_name: str) -> tuple[str, ...]:
    keys = [f"examples_extras::{suite}::{case_name}"]
    if suite == "star" and case_name == "T_tau_gradr":
        keys.append("examples_extras::TTauGradrExtras")
    return tuple(keys)


def resolve_case_rust_dispatch(
    suite: str,
    case_dir: pathlib.Path,
    linked_handlers: Mapping[str, Sequence[str]],
    *,
    stock_digests: frozenset[str] | None = None,
    repo_root: pathlib.Path | None = None,
    has_python_handler: bool | None = None,
) -> tuple[str, str | None]:
    """Resolve ``(language, handler)`` for one case under ``--rust-extras``.

    Returns ``("rust", handler_key)`` when a linked Rust handler matches
    ``<suite>/<case>``, or ``("none", None)`` strictly when the case uses a
    reviewed stock template and has no custom Python handler. Fails closed
    otherwise and never falls back to Python or ``--language none``.

    Raises:
        RustExtrasDispatchError: On invalid suite or unported custom case.
    """
    if suite not in _trace_types.VALID_SUITES:
        raise RustExtrasDispatchError(f"unsupported suite {suite!r}")
    case_name = case_dir.name
    linked = tuple(linked_handlers.get(suite, ()))
    linked_set = set(linked)
    for key in _candidate_handler_keys(suite, case_name):
        if key in linked_set:
            return ("rust", key)

    py_custom = (
        _match_python_handler_present(suite, case_dir)
        if has_python_handler is None
        else has_python_handler
    )
    digests = (
        load_stock_extras_digests(repo_root)
        if stock_digests is None
        else stock_digests
    )
    digest = extras_source_digest(case_dir)
    if (not py_custom) and digest in digests:
        return ("none", None)

    reason = (
        "has a custom Python extras handler in tests/case_extras/"
        if py_custom
        else f"has non-stock Fortran extras (digest={digest[:12]})"
    )
    linked_text = ", ".join(linked) if linked else "<none>"
    raise RustExtrasDispatchError(
        f"{suite}/{case_name}: {reason} and no linked Rust handler in the "
        f"runner binary (linked {suite} handlers: [{linked_text}])"
    )


def build_rust_extras_command(
    bin_path: pathlib.Path,
    *,
    suite: str,
    language: str,
    handler: str | None,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    is_logs_dir: bool,
    report_json: pathlib.Path,
    run_record_path: pathlib.Path | None = None,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = False,
    write_profiles: bool = False,
    save_search_tracks: bool = False,
    numerics_mode: str = "strict",
    allow_unsupported_controls: bool = False,
) -> list[str]:
    """Build the subprocess command line for ``spyres-examples-extras``."""
    cmd = [
        str(bin_path),
        "--suite",
        suite,
        "--language",
        language,
    ]
    if handler is not None:
        cmd.extend(["--handler", handler])
    cmd.extend(["--case-dir", str(case_dir)])
    if is_logs_dir:
        cmd.extend(["--output-dir", str(out_target)])
    else:
        cmd.extend(["--out-target", str(out_target), "--single-history-file"])
    cmd.extend(["--numerics-mode", numerics_mode])
    cmd.extend(["--report-json", str(report_json)])
    if run_record_path is not None:
        cmd.extend(["--run-record-path", str(run_record_path)])
    if max_steps is not None:
        cmd.extend(["--max-steps", str(max_steps)])
    if skip_optional:
        cmd.append("--skip-optional")
    if respect_intervals:
        cmd.append("--respect-intervals")
    if write_profiles:
        cmd.append("--write-profiles")
    if save_search_tracks:
        cmd.append("--save-search-tracks")
    if allow_unsupported_controls:
        cmd.append("--allow-unsupported-controls")
    return cmd


def _sanitize_stage_label(inlist_name: str) -> str:
    raw = inlist_name.strip() or "inlist"
    return _STAGE_LABEL_RE.sub("_", raw)


def _join_continued_lines(text: str) -> list[str]:
    out: list[str] = []
    cur = ""
    for raw in text.splitlines():
        line = raw[:-1] if raw.endswith("\r") else raw
        if line.endswith("\\"):
            cur += line[:-1]
        else:
            cur += line
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def _split_shell_statements(line: str) -> list[list[str]]:
    stmts: list[list[str]] = []
    toks: list[str] = []
    cur = ""
    has_tok = False
    quote: str | None = None
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            cur += ch
            has_tok = True
            escaped = False
            continue
        if quote == "'":
            if ch == "'":
                quote = None
            else:
                cur += ch
            has_tok = True
        elif quote == '"':
            if ch == "\\":
                nxt = line[idx + 1 : idx + 2]
                if nxt in ('"', "\\", "$"):
                    escaped = True
                else:
                    cur += ch
            elif ch == '"':
                quote = None
            else:
                cur += ch
            has_tok = True
        elif ch == "#" and not has_tok:
            break
        elif ch == ";":
            if has_tok:
                toks.append(cur)
                cur = ""
                has_tok = False
            if toks:
                stmts.append(toks)
                toks = []
        elif ch == "\\":
            escaped = True
            has_tok = True
        elif ch in ("'", '"'):
            quote = ch
            has_tok = True
        elif ch.isspace():
            if has_tok:
                toks.append(cur)
                cur = ""
                has_tok = False
        else:
            cur += ch
            has_tok = True
    if has_tok:
        toks.append(cur)
    if toks:
        stmts.append(toks)
    return stmts


def _eval_optional_condition(
    toks: list[str],
    skip_optional: bool,
) -> bool | None:
    has_skip = any("MESA_SKIP_OPTIONAL" in tok for tok in toks)
    has_run = any("MESA_RUN_OPTIONAL" in tok for tok in toks)
    if not has_skip and not has_run:
        return None
    has_z = any(tok == "-z" for tok in toks)
    negated = sum(1 for tok in toks if tok == "!") % 2 == 1
    var_nonempty = (not skip_optional) if has_run else skip_optional
    base = (not var_nonempty) if has_z else var_nonempty
    return (not base) if negated else base


def _parse_rn_stages_pure(
    case_dir: pathlib.Path,
    skip_optional: bool,
) -> list[tuple[str, str, str, str | None]]:
    rn_path = case_dir / "rn"
    if not rn_path.is_file():
        default_inlist = (
            "inlist_project"
            if (
                (case_dir / "inlist_project").is_file()
                and not (case_dir / "inlist").is_file()
            )
            else "inlist"
        )
        return [("do_one", default_inlist, "", None)]

    parsed: list[tuple[str, str, str, str | None]] = []
    if_stack: list[list[bool | None]] = []
    stop_lines = False
    for line in _join_continued_lines(
        rn_path.read_text(encoding="utf-8", errors="replace")
    ):
        if stop_lines:
            break
        for toks in _split_shell_statements(line):
            if not toks:
                continue
            parent_active = (
                bool(if_stack[-1][0] and (if_stack[-1][2] is not False))
                if if_stack
                else True
            )
            head = toks[0]
            if head == "if":
                branch = _eval_optional_condition(toks, skip_optional)
                if_stack.append([parent_active, branch is True, branch])
                continue
            if head == "elif" and if_stack:
                top = if_stack[-1]
                if top[1]:
                    top[2] = False
                elif top[2] is not None:
                    branch = _eval_optional_condition(toks, skip_optional)
                    if branch is True:
                        top[1] = True
                        top[2] = True
                    elif branch is False:
                        top[2] = False
                    else:
                        top[1] = True
                        top[2] = None
                continue
            if head == "else" and if_stack:
                top = if_stack[-1]
                if top[1]:
                    top[2] = False
                elif top[2] is not None:
                    nxt = not bool(top[2])
                    top[1] = bool(top[1] or nxt)
                    top[2] = nxt
                continue
            if head == "fi":
                if if_stack:
                    if_stack.pop()
                continue
            if head == "then" or not parent_active:
                continue
            if head in ("return", "exit"):
                stop_lines = True
                break
            if head in ("do_one", "do_one_binary"):
                inlist = toks[1] if len(toks) > 1 and toks[1] else "inlist"
                out_mod = toks[2] if len(toks) > 2 else ""
                logs_dir = toks[3] if len(toks) > 3 and toks[3] else None
                parsed.append(("do_one", inlist, out_mod, logs_dir))
            elif head == "cp":
                operands: list[str] = []
                after_sep = False
                for arg in toks[1:]:
                    if not after_sep and arg == "--":
                        after_sep = True
                        continue
                    if not after_sep and arg.startswith("-") and len(arg) > 1:
                        continue
                    operands.append(arg)
                if len(operands) >= 2:
                    parsed.append(("cp", operands[0], operands[1], None))
            elif head in ("./rn1", "./star", "./binary"):
                default_inlist = (
                    "inlist_project"
                    if (
                        (case_dir / "inlist_project").is_file()
                        and not (case_dir / "inlist").is_file()
                    )
                    else "inlist"
                )
                parsed.append(("do_one", default_inlist, "", None))
    return parsed


def _iter_inlist_stripped(
    case_dir: pathlib.Path,
    inlist_name: str,
    depth: int = 0,
    seen: set[str] | None = None,
) -> Iterator[str]:
    if depth > 3:
        return
    visited = set() if seen is None else seen
    if inlist_name in visited:
        return
    visited.add(inlist_name)
    inlist_path = case_dir / inlist_name
    if not inlist_path.is_file():
        return
    raw = inlist_path.read_text(encoding="utf-8", errors="replace")
    stripped = "\n".join(ln.split("!", 1)[0] for ln in raw.splitlines())
    yield stripped
    for extra in _EXTRA_CTRL_RE.findall(stripped):
        yield from _iter_inlist_stripped(
            case_dir, extra.strip(), depth + 1, visited
        )


def _resolve_inlist_log_directory(
    case_dir: pathlib.Path,
    inlist_name: str,
) -> str:
    for stripped in _iter_inlist_stripped(case_dir, inlist_name):
        matches = _LOG_DIR_RE.findall(stripped)
        if matches:
            val = str(matches[-1]).strip().strip("/")
            if val:
                return val
    return "LOGS"


def _inlist_disables_profiles(
    case_dir: pathlib.Path,
    inlist_name: str,
) -> bool:
    last_val: str | None = None
    for stripped in _iter_inlist_stripped(case_dir, inlist_name):
        for match in _WRITE_PROFILES_RE.findall(stripped):
            last_val = match.lower()
    return last_val == ".false."


def _link_siblings(
    orig_dir: pathlib.Path,
    staged_dir: pathlib.Path,
    skip_name: str,
) -> None:
    try:
        entries = list(orig_dir.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.name == skip_name:
            continue
        dst = staged_dir / entry.name
        if dst.exists() or dst.is_symlink():
            continue
        try:
            target = entry.resolve()
        except OSError:
            target = entry
        try:
            dst.symlink_to(target)
        except OSError:
            pass


def _stage_case_tree(
    orig_case_dir: pathlib.Path,
    tmp_root: pathlib.Path,
) -> pathlib.Path:
    case_name = orig_case_dir.name or "case"
    parent = orig_case_dir.parent
    gparent = parent.parent
    parent_name = (
        parent.name if parent != orig_case_dir and parent.name else "suite"
    )
    gparent_name = gparent.name if gparent != parent and gparent.name else "g"
    staged_gparent = tmp_root / gparent_name
    staged_parent = staged_gparent / parent_name
    staged_dir = staged_parent / case_name
    staged_parent.mkdir(parents=True, exist_ok=True)
    if parent != orig_case_dir and gparent != parent:
        if gparent.parent != gparent:
            _link_siblings(gparent, staged_gparent, parent_name)
            root = gparent.parent
            if root.parent != root:
                _link_siblings(root, tmp_root, gparent_name)
        _link_siblings(parent, staged_parent, case_name)
    shutil.copytree(
        orig_case_dir,
        staged_dir,
        ignore=shutil.ignore_patterns("docs", "LOGS", "photos"),
        symlinks=False,
        ignore_dangling_symlinks=True,
    )
    return staged_dir


def _snapshot_dir_hashes(root: pathlib.Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not root.is_dir():
        return out
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        top = path.relative_to(root).parts[0]
        if top in _SKIP_SNAPSHOT_TOP:
            continue
        rel = path.relative_to(root).as_posix()
        out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _copy_generated_artifacts(
    staged_dir: pathlib.Path,
    pre_snapshot: Mapping[str, str],
    out_target: pathlib.Path,
) -> None:
    if not staged_dir.is_dir():
        return
    for path in sorted(staged_dir.rglob("*")):
        if not path.is_file():
            continue
        rel_path = path.relative_to(staged_dir)
        rel = rel_path.as_posix()
        if (
            rel_path.parts[0] in _SKIP_SNAPSHOT_TOP
            or rel in _SKIP_HARVEST_NAMES
        ):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if pre_snapshot.get(rel) == digest:
            continue
        dst = out_target / rel_path
        if rel_path.name in _STREAMED_HISTORY_NAMES and dst.is_file():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)


def _snapshot_nets_hashes(case_root: pathlib.Path) -> dict[str, str]:
    nets_dir = case_root / "nets"
    if not nets_dir.is_dir():
        return {}
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(nets_dir.iterdir())
        if p.is_file()
    }


def _copy_generated_nets(
    staged_dir: pathlib.Path,
    pre_nets: Mapping[str, str],
    out_target: pathlib.Path,
) -> None:
    nets_dir = staged_dir / "nets"
    if not nets_dir.is_dir():
        return
    for path in sorted(nets_dir.iterdir()):
        if not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if pre_nets.get(path.name) == digest:
            continue
        dst = out_target / "nets" / path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)


def _single_stage_rn_text(
    pending_cps: list[tuple[str, str]],
    inlist_name: str,
    out_mod: str,
    rn_logs_dir: str | None,
) -> str:
    lines = [
        f"cp {shlex.quote(src)} {shlex.quote(dst)}" for src, dst in pending_cps
    ]
    parts = ["do_one", shlex.quote(inlist_name)]
    if out_mod or rn_logs_dir:
        parts.append(shlex.quote(out_mod) if out_mod else '""')
    if rn_logs_dir:
        parts.append(shlex.quote(rn_logs_dir))
    lines.append(" ".join(parts))
    return "\n".join(lines) + "\n"


def _clear_stage_profile_files(log_root: pathlib.Path) -> None:
    if not log_root.is_dir():
        return
    (log_root / "profiles.index").unlink(missing_ok=True)
    for prof_path in log_root.glob("*prof*.data"):
        if prof_path.is_file():
            prof_path.unlink(missing_ok=True)


def _snapshot_stage_profile_files(
    log_root: pathlib.Path,
    snap_dir: pathlib.Path,
) -> None:
    idx_path = log_root / "profiles.index"
    if idx_path.is_file():
        shutil.copy2(idx_path, snap_dir / "profiles.index")
    for prof_path in sorted(log_root.glob("*prof*.data")):
        if prof_path.is_file():
            shutil.copy2(prof_path, snap_dir / prof_path.name)


def _build_env(worker_tmp: pathlib.Path, numerics_mode: str) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("JAX_PLATFORMS", "cpu")
    env["SPYRES_NUMERICS_MODE"] = numerics_mode
    for var, path in fetch.bundle_environment().items():
        if not env.get(var, "").strip():
            env[var] = path
    tmp_str = str(worker_tmp)
    env["TMPDIR"] = tmp_str
    env["TEMP"] = tmp_str
    env["TMP"] = tmp_str
    return env


def _proc_rss_kb(pid: int) -> int:
    try:
        txt = pathlib.Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return 0
    for line in txt.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
            break
    return 0


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.kill()
    proc.wait()


def _locate_history(
    suite: str,
    out_target: pathlib.Path,
    is_logs_dir: bool,
) -> pathlib.Path | None:
    if not is_logs_dir:
        return out_target if out_target.is_file() else None
    if not out_target.is_dir():
        return None
    if suite == "binary":
        for rel in ("binary_history.data", "LOGS/binary_history.data"):
            cand = out_target / rel
            if cand.is_file():
                return cand
        target_name = "binary_history.data"
    else:
        cand = out_target / "LOGS" / "history.data"
        if cand.is_file():
            return cand
        target_name = "history.data"
    matches = [
        p
        for p in out_target.rglob(target_name)
        if p.is_file()
        and "stage_logs" not in p.relative_to(out_target).parts
        and "photo_restart" not in p.relative_to(out_target).parts
    ]
    if not matches:
        return None
    return max(matches, key=lambda p: p.stat().st_mtime_ns)


def _sole_history(out_target: pathlib.Path) -> bool:
    if not out_target.is_dir():
        return True
    found = [
        p
        for p in out_target.rglob("history.data")
        if p.is_file()
        and "stage_logs" not in p.relative_to(out_target).parts
        and "photo_restart" not in p.relative_to(out_target).parts
    ]
    return len(found) <= 1


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    return int(val)


def _history_telemetry(
    hist: pathlib.Path | None,
    suite: str,
) -> tuple[int, int | None, int | None, float | None]:
    if hist is None or not hist.is_file():
        return (0, None, None, None)
    try:
        from spyres.testing.harness import runner_paths
    except ImportError:
        return (0, None, None, None)
    return runner_paths._extract_run_history_telemetry(hist, suite)


def _history_steps(hist: pathlib.Path | None) -> int | None:
    if hist is None or not hist.is_file():
        return None
    from spyres.testing.harness import runner_paths

    return runner_paths.history_steps(hist)


def _summarize_stderr(err_text: str, limit: int = 500) -> str:
    lines = [ln for ln in err_text.splitlines() if ln.strip()]
    if not lines:
        return ""
    last = lines[-1].strip()
    return last[: limit - 3] + "..." if len(last) > limit else last


def _attach_extras_to_run_record(
    run_record_path: pathlib.Path,
    language: str,
    handler: str | None,
) -> str:
    if not run_record_path.is_file():
        return ""
    try:
        payload = json.loads(run_record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"failed to parse run_record.json: {exc}"
    if not isinstance(payload, dict):
        return "run_record.json root value must be an object"
    payload["extras"] = {"language": language, "handler": handler}
    run_record_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return ""


def _validate_written_run_record(
    run_record_path: pathlib.Path,
    label: str,
) -> str:
    if not run_record_path.is_file():
        return f"{label}: missing expected run_record.json at {run_record_path}"
    try:
        payload = json.loads(run_record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"{label}: failed to parse run_record.json: {exc}"
    errs, _ = run_record_gate.validate_run_record(payload, label=label)
    if errs:
        return "; ".join(errs[:5])
    return ""


def _stage_failed(
    rep: Mapping[str, Any],
    *,
    max_steps: int | None = None,
    out_mod_ok: bool = True,
) -> bool:
    raw_status = rep.get("status")
    if raw_status is not None and str(raw_status) != "ok":
        return True
    if rep.get("error") or rep.get("error_message"):
        return True
    if rep.get("assertions_passed") is False:
        return True
    if rep.get("passed") is False:
        is_capped_smoke = (
            max_steps is not None
            and str(rep.get("termination_code", "")) == "max_steps_cap"
            and out_mod_ok
        )
        return not is_capped_smoke
    return False


def _merge_stage_reports(stage_reps: list[dict[str, Any]]) -> dict[str, Any]:
    failed = next((r for r in stage_reps if _stage_failed(r)), None)
    merged = dict(failed if failed is not None else stage_reps[-1])
    merged["stages"] = [
        st for rep in stage_reps for st in rep.get("stages", ())
    ]
    for key in (
        "total_steps",
        "total_newton_iterations",
        "total_newton_iters",
        "total_retries",
    ):
        merged[key] = sum(int(r.get(key, 0)) for r in stage_reps)
    for key in ("total_runtime_sec", "wall_time_ms"):
        merged[key] = sum(float(r.get(key, 0.0)) for r in stage_reps)
    merged["passed"] = failed is None and all(
        bool(r.get("passed", True)) for r in stage_reps
    )
    for key in (
        "photo_restart_verified",
        "photo_restart_passed",
        "assertions_passed",
    ):
        merged[key] = all(bool(r.get(key, True)) for r in stage_reps)
    return merged


def _run_subprocess_guarded(
    cmd: Sequence[str],
    *,
    worker_tmp: pathlib.Path,
    suite: str,
    out_target: pathlib.Path,
    is_logs_dir: bool,
    numerics_mode: str,
    report_json: pathlib.Path,
    timeout_sec: float | None,
    max_rss_gb: float | None,
    t0: float,
    monitor: Callable[[pathlib.Path], Any] | None,
    monitor_interval_sec: float,
    step_cap: int | None,
) -> tuple[int, str, str, float, str, str, dict[str, Any]]:
    cap_kb = int(max_rss_gb * 1.0e6) if max_rss_gb is not None else None
    peak_kb = 0
    kill_status = ""
    stop_message = ""
    next_poll = t0 + monitor_interval_sec
    stderr_path = worker_tmp / "stderr.log"
    stdout_path = worker_tmp / "stdout.log"
    worker_env = _build_env(worker_tmp, numerics_mode)

    with (
        stderr_path.open("w", encoding="utf-8") as err_fh,
        stdout_path.open("w", encoding="utf-8") as out_fh,
        subprocess.Popen(
            list(cmd),
            stdout=out_fh,
            stderr=err_fh,
            env=worker_env,
            start_new_session=(os.name == "posix"),
        ) as proc,
    ):
        try:
            while proc.poll() is None:
                peak_kb = max(peak_kb, _proc_rss_kb(proc.pid))
                elapsed = time.monotonic() - t0
                if timeout_sec is not None and elapsed > timeout_sec:
                    kill_status = "timeout"
                elif cap_kb is not None and peak_kb > cap_kb:
                    kill_status = "oom_killed"
                elif (monitor is not None or step_cap is not None) and (
                    time.monotonic() >= next_poll
                ):
                    next_poll = time.monotonic() + monitor_interval_sec
                    live = _locate_history(suite, out_target, is_logs_dir)
                    taken = (
                        _history_steps(live)
                        if step_cap is not None and live is not None
                        else None
                    )
                    request = (
                        monitor(live)
                        if monitor is not None
                        and live is not None
                        and _sole_history(out_target)
                        else None
                    )
                    if (
                        taken is not None
                        and step_cap is not None
                        and taken > step_cap
                    ):
                        kill_status = _STEP_OVERRUN_STATUS
                        stop_message = (
                            f"step overrun: {taken} steps in the running "
                            f"history passed the step cap {step_cap}"
                        )
                    elif request is not None:
                        kill_status = str(request.status)
                        stop_message = str(request.message)
                if kill_status:
                    _kill_group(proc)
                    break
                try:
                    proc.wait(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            _kill_group(proc)
        retcode = proc.returncode if proc.returncode is not None else -1

    err_text = stderr_path.read_text(encoding="utf-8", errors="replace").strip()
    stdout_text = stdout_path.read_text(encoding="utf-8", errors="replace")
    if stdout_text:
        sys.stdout.write(stdout_text)
        sys.stdout.flush()
    payload: dict[str, Any] = {}
    if retcode == 0 and report_json.is_file() and not kill_status:
        payload = json.loads(report_json.read_text(encoding="utf-8"))
    return (
        retcode,
        stdout_text,
        err_text,
        peak_kb / 1.0e6,
        kill_status,
        stop_message,
        payload,
    )


def _error_outcome(
    suite: str,
    case_name: str,
    wall: float,
    message: str,
    numerics_mode: str,
    *,
    hist: pathlib.Path | None = None,
    peak_rss_gb: float = 0.0,
    stdout_text: str = "",
    extras_language: str = "",
    extras_handler: str | None = None,
) -> _trace_types.TraceRunOutcome:
    hist_rows, hist_retries, hist_iters, hist_mean_iters = _history_telemetry(
        hist, suite
    )
    return _trace_types.TraceRunOutcome(
        suite=suite,
        case=case_name,
        status="error",
        termination_code="",
        steps=hist_rows,
        retries=hist_retries if hist_retries is not None else 0,
        wall_time_sec=wall,
        peak_rss_gb=peak_rss_gb,
        history_path=hist,
        error_message=message,
        n_controls_ignored=(
            _trace_types.count_unsupported_controls(message)
            if _trace_types.is_unsupported_controls_rejection(message)
            else 0
        ),
        iters=hist_iters,
        mean_iters=hist_mean_iters,
        stdout_text=stdout_text,
        numerics_mode=numerics_mode,
        extras_language=extras_language,
        extras_handler=extras_handler,
    )


def _outcome_from_payload(
    suite: str,
    case_name: str,
    payload: Mapping[str, Any],
    *,
    wall: float,
    peak_rss_gb: float,
    hist: pathlib.Path | None,
    stdout_text: str,
    numerics_mode: str,
    stages_total: int,
    stage_reached: int | None,
    extras_language: str = "",
    extras_handler: str | None = None,
) -> _trace_types.TraceRunOutcome:
    _, hist_retries, hist_iters, hist_mean_iters = _history_telemetry(
        hist, suite
    )
    rep_retries = int(
        payload.get("total_retries", payload.get("binary_retries", 0))
    )
    if suite == "binary" and rep_retries == 0 and hist_retries is not None:
        rep_retries = hist_retries
    stage_steps = tuple(
        int(st["model_number"])
        for st in payload.get("stages", ())
        if isinstance(st, Mapping) and "model_number" in st
    )
    return _trace_types.TraceRunOutcome(
        suite=suite,
        case=case_name,
        status=str(payload.get("status") or "ok"),
        termination_code=str(payload.get("termination_code", "")),
        steps=int(payload.get("total_steps", 0)),
        stage_steps=stage_steps,
        retries=rep_retries,
        wall_time_sec=wall,
        peak_rss_gb=peak_rss_gb,
        history_path=hist,
        error_message=str(
            payload.get("error_message") or payload.get("error") or ""
        ),
        iters=hist_iters,
        mean_iters=hist_mean_iters,
        stages_total=stages_total,
        stage_reached=stage_reached,
        stdout_text=stdout_text,
        star1_final_model_number=_opt_int(
            payload.get("star1_final_model_number")
        ),
        star1_retries=_opt_int(payload.get("star1_retries")),
        stage_counters=_trace_types.counters_from_report(payload),
        numerics_mode=numerics_mode,
        extras_language=extras_language,
        extras_handler=extras_handler,
    )


def _run_multistage_star(
    bin_path: pathlib.Path,
    *,
    language: str,
    handler: str | None,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    do_groups: list[tuple[list[tuple[str, str]], str, str, str | None, str]],
    distinct_dirs: set[str],
    max_steps: int | None,
    respect_intervals: bool,
    write_profiles: bool,
    keep_artifacts: bool,
    numerics_mode: str,
    allow_unsupported_controls: bool,
    timeout_sec: float | None,
    max_rss_gb: float | None,
    t0: float,
    monitor: Callable[[pathlib.Path], Any] | None,
    monitor_interval_sec: float,
    step_cap: int | None,
    validate_run_record: bool,
) -> _trace_types.TraceRunOutcome:
    case_name = case_dir.name
    out_target.mkdir(parents=True, exist_ok=True)
    stage_logs_root = out_target / "stage_logs"
    if stage_logs_root.is_dir():
        shutil.rmtree(stage_logs_root)
    for eff_dir in sorted(distinct_dirs):
        log_root = out_target / eff_dir
        for fname in ("history.data", "map_history.data"):
            (log_root / fname).unlink(missing_ok=True)
        if keep_artifacts:
            _clear_stage_profile_files(log_root)

    run_record_path = out_target / "run_record.json"
    run_record_path.unlink(missing_ok=True)
    stage_reps: list[dict[str, Any]] = []
    stage_run_records: list[tuple[str, dict[str, Any]]] = []
    stdout_parts: list[str] = []
    peak_rss = 0.0
    stages_total = len(do_groups)
    stage_reached = 0

    with tempfile.TemporaryDirectory(prefix="spyres_rx_stage_") as tmp_dir:
        tmp_root = pathlib.Path(tmp_dir)
        staged_dir = _stage_case_tree(case_dir, tmp_root / "tree")
        pre_snap = _snapshot_dir_hashes(staged_dir) if keep_artifacts else {}
        pre_nets = {} if keep_artifacts else _snapshot_nets_hashes(staged_dir)
        for stage_idx, (
            cps,
            inlist_name,
            out_mod,
            rn_logs,
            eff_dir,
        ) in enumerate(do_groups, start=1):
            stage_reached = stage_idx
            log_root = out_target / eff_dir
            (log_root / "map_history.data").unlink(missing_ok=True)
            (staged_dir / "rn").write_text(
                _single_stage_rn_text(cps, inlist_name, out_mod, rn_logs),
                encoding="utf-8",
            )
            eff_wp = write_profiles or (
                keep_artifacts
                and not _inlist_disables_profiles(staged_dir, inlist_name)
            )
            label = _sanitize_stage_label(inlist_name)
            snap_dir = stage_logs_root / f"part_{stage_idx:02d}_{label}"
            snap_dir.mkdir(parents=True, exist_ok=True)
            stage_tmp = tmp_root / f"w_{stage_idx:02d}"
            stage_tmp.mkdir(parents=True, exist_ok=True)
            report_json = stage_tmp / "report.json"
            stage_rr = snap_dir / "run_record.json"
            cmd = build_rust_extras_command(
                bin_path,
                suite="star",
                language=language,
                handler=handler,
                case_dir=staged_dir,
                out_target=out_target,
                is_logs_dir=True,
                report_json=report_json,
                run_record_path=stage_rr,
                max_steps=max_steps,
                skip_optional=False,
                respect_intervals=respect_intervals,
                write_profiles=eff_wp,
                numerics_mode=numerics_mode,
                allow_unsupported_controls=allow_unsupported_controls,
            )
            rem_timeout = (
                max(0.0, timeout_sec - (time.monotonic() - t0))
                if timeout_sec is not None
                else None
            )
            (
                retcode,
                out_txt,
                err_txt,
                stage_rss,
                kill_status,
                stop_msg,
                payload,
            ) = _run_subprocess_guarded(
                cmd,
                worker_tmp=stage_tmp,
                suite="star",
                out_target=out_target,
                is_logs_dir=True,
                numerics_mode=numerics_mode,
                report_json=report_json,
                timeout_sec=rem_timeout,
                max_rss_gb=max_rss_gb,
                t0=t0,
                monitor=monitor,
                monitor_interval_sec=monitor_interval_sec,
                step_cap=step_cap,
            )
            stdout_parts.append(out_txt)
            peak_rss = max(peak_rss, stage_rss)
            if kill_status:
                hist = _locate_history("star", out_target, True)
                rows, retries, iters, mean_iters = _history_telemetry(
                    hist, "star"
                )
                return _trace_types.TraceRunOutcome(
                    suite="star",
                    case=case_name,
                    status=kill_status,
                    termination_code=kill_status,
                    steps=rows,
                    retries=retries if retries is not None else 0,
                    wall_time_sec=time.monotonic() - t0,
                    peak_rss_gb=peak_rss,
                    history_path=hist,
                    error_message=stop_msg or _summarize_stderr(err_txt),
                    iters=iters,
                    mean_iters=mean_iters,
                    stages_total=stages_total,
                    stage_reached=stage_reached,
                    stdout_text="".join(stdout_parts),
                    numerics_mode=numerics_mode,
                    extras_language=language,
                    extras_handler=handler,
                )
            if retcode != 0 or not payload:
                msg = (
                    _summarize_stderr(err_txt) if err_txt else f"exit={retcode}"
                )
                return _error_outcome(
                    "star",
                    case_name,
                    time.monotonic() - t0,
                    msg,
                    numerics_mode,
                    hist=_locate_history("star", out_target, True),
                    peak_rss_gb=peak_rss,
                    stdout_text="".join(stdout_parts),
                    extras_language=language,
                    extras_handler=handler,
                )
            if stage_rr.is_file():
                attach_err = _attach_extras_to_run_record(
                    stage_rr, language, handler
                )
                if attach_err:
                    return _error_outcome(
                        "star",
                        case_name,
                        time.monotonic() - t0,
                        f"star/{case_name}:part_{stage_idx:02d}: {attach_err}",
                        numerics_mode,
                        hist=_locate_history("star", out_target, True),
                        peak_rss_gb=peak_rss,
                        stdout_text="".join(stdout_parts),
                        extras_language=language,
                        extras_handler=handler,
                    )
                if validate_run_record:
                    rr_err = _validate_written_run_record(
                        stage_rr, f"star/{case_name}:part_{stage_idx:02d}"
                    )
                    if rr_err:
                        return _error_outcome(
                            "star",
                            case_name,
                            time.monotonic() - t0,
                            rr_err,
                            numerics_mode,
                            hist=_locate_history("star", out_target, True),
                            peak_rss_gb=peak_rss,
                            stdout_text="".join(stdout_parts),
                            extras_language=language,
                            extras_handler=handler,
                        )
                stage_run_records.append(
                    (
                        f"part_{stage_idx:02d}_{label}",
                        json.loads(stage_rr.read_text(encoding="utf-8")),
                    )
                )
            stage_reps.append(payload)
            out_mod_ok = (not out_mod) or (staged_dir / out_mod).is_file()
            failed = _stage_failed(
                payload, max_steps=max_steps, out_mod_ok=out_mod_ok
            )
            written_hist = out_target / eff_dir / "history.data"
            if written_hist.is_file():
                shutil.copy2(written_hist, snap_dir / "history.data")
                map_hist = written_hist.parent / "map_history.data"
                if map_hist.is_file():
                    shutil.copy2(map_hist, snap_dir / "map_history.data")
                if keep_artifacts:
                    _snapshot_stage_profile_files(written_hist.parent, snap_dir)
            elif not failed:
                payload["status"] = "error"
                payload["error"] = (
                    f"expected stage history file missing: "
                    f"{eff_dir}/history.data"
                )
                break
            if failed:
                break
        if keep_artifacts:
            _copy_generated_artifacts(staged_dir, pre_snap, out_target)
        else:
            _copy_generated_nets(staged_dir, pre_nets, out_target)

    if stage_run_records:
        merged_rr = run_record_gate.merge_stage_run_records(stage_run_records)
        run_record_path.write_text(
            json.dumps(merged_rr, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    merged = _merge_stage_reports(stage_reps)
    hist = _locate_history("star", out_target, True)
    return _outcome_from_payload(
        "star",
        case_name,
        merged,
        wall=time.monotonic() - t0,
        peak_rss_gb=peak_rss,
        hist=hist,
        stdout_text="".join(stdout_parts),
        numerics_mode=numerics_mode,
        stages_total=stages_total,
        stage_reached=stage_reached,
        extras_language=language,
        extras_handler=handler,
    )


def run_rust_extras_case(
    suite: str,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    rust_extras_bin: str | pathlib.Path | None = None,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = False,
    write_profiles: bool = False,
    keep_artifacts: bool = False,
    is_logs_dir: bool = True,
    numerics_mode: str = "strict",
    allow_unsupported_controls: bool = False,
    timeout_sec: float | None = None,
    max_rss_gb: float | None = None,
    monitor: Callable[[pathlib.Path], Any] | None = None,
    monitor_interval_sec: float = _MONITOR_INTERVAL_SEC,
    step_cap: int | None = None,
    validate_run_record: bool = True,
    repo_root: pathlib.Path | None = None,
    has_python_handler: bool | None = None,
) -> _trace_types.TraceRunOutcome:
    """Execute one case via a compiled static-dispatch Rust extras binary.

    Resolves ``(language, handler)`` strictly from ``--list-handlers-json`` and
    fails closed when a custom-handler case has no linked Rust handler.
    """
    t0 = time.monotonic()
    case_name = case_dir.name
    try:
        bin_path = resolve_rust_extras_binary(
            rust_extras_bin, repo_root=repo_root
        )
        linked = query_linked_handlers(bin_path)
        language, handler = resolve_case_rust_dispatch(
            suite,
            case_dir,
            linked,
            repo_root=repo_root,
            has_python_handler=has_python_handler,
        )
    except RustExtrasDispatchError as exc:
        return _error_outcome(
            suite, case_name, time.monotonic() - t0, str(exc), numerics_mode
        )

    if is_logs_dir:
        out_target.mkdir(parents=True, exist_ok=True)
    else:
        out_target.parent.mkdir(parents=True, exist_ok=True)

    star_stages_total = 0
    if (
        suite == "star"
        and is_logs_dir
        and not (case_dir / "inlist_multi_stars_job").is_file()
    ):
        stages = _parse_rn_stages_pure(case_dir, skip_optional)
        do_groups: list[
            tuple[list[tuple[str, str]], str, str, str | None, str]
        ] = []
        pending_cps: list[tuple[str, str]] = []
        for op, a1, a2, rn_logs in stages:
            if op == "cp":
                pending_cps.append((a1, a2))
            elif op == "do_one":
                eff_dir = (
                    rn_logs.strip().strip("/") or "LOGS"
                    if rn_logs and rn_logs.strip()
                    else _resolve_inlist_log_directory(case_dir, a1)
                )
                do_groups.append((pending_cps, a1, a2, rn_logs, eff_dir))
                pending_cps = []
        star_stages_total = len(do_groups)
        distinct_dirs = {grp[4] for grp in do_groups}
        stage_disables = (
            [_inlist_disables_profiles(case_dir, g[1]) for g in do_groups]
            if keep_artifacts and do_groups
            else []
        )
        uniform_distinct = (
            len(do_groups) <= 1 or len(distinct_dirs) == len(do_groups)
        ) and (not stage_disables or len(set(stage_disables)) <= 1)
        if not uniform_distinct:
            return _run_multistage_star(
                bin_path,
                language=language,
                handler=handler,
                case_dir=case_dir,
                out_target=out_target,
                do_groups=do_groups,
                distinct_dirs=distinct_dirs,
                max_steps=max_steps,
                respect_intervals=respect_intervals,
                write_profiles=write_profiles,
                keep_artifacts=keep_artifacts,
                numerics_mode=numerics_mode,
                allow_unsupported_controls=allow_unsupported_controls,
                timeout_sec=timeout_sec,
                max_rss_gb=max_rss_gb,
                t0=t0,
                monitor=monitor,
                monitor_interval_sec=monitor_interval_sec,
                step_cap=step_cap,
                validate_run_record=validate_run_record,
            )

    with tempfile.TemporaryDirectory(prefix="spyres_rx_") as tmp_dir:
        tmp_root = pathlib.Path(tmp_dir)
        worker_tmp = tmp_root / "tmp"
        worker_tmp.mkdir(parents=True, exist_ok=True)
        run_case_dir = case_dir
        pre_snap: dict[str, str] = {}
        pre_nets: dict[str, str] = {}
        staged_dir: pathlib.Path | None = None
        if keep_artifacts and is_logs_dir:
            staged_dir = _stage_case_tree(case_dir, tmp_root / "tree")
            pre_snap = _snapshot_dir_hashes(staged_dir)
            run_case_dir = staged_dir
        elif is_logs_dir:
            staged_dir = _stage_case_tree(case_dir, tmp_root / "tree")
            pre_nets = _snapshot_nets_hashes(staged_dir)
            run_case_dir = staged_dir

        eff_wp = write_profiles
        if keep_artifacts and is_logs_dir and suite in ("star", "astero"):
            inlists = sorted(
                p.name for p in run_case_dir.glob("inlist*") if p.is_file()
            )
            disabled = bool(inlists) and all(
                _inlist_disables_profiles(run_case_dir, name)
                for name in inlists
            )
            eff_wp = write_profiles or (not disabled)

        report_json = tmp_root / "report.json"
        run_record_path = (
            out_target / "run_record.json" if is_logs_dir else None
        )
        cmd = build_rust_extras_command(
            bin_path,
            suite=suite,
            language=language,
            handler=handler,
            case_dir=run_case_dir,
            out_target=out_target,
            is_logs_dir=is_logs_dir,
            report_json=report_json,
            run_record_path=run_record_path,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            write_profiles=eff_wp,
            save_search_tracks=(suite == "astero" and is_logs_dir),
            numerics_mode=numerics_mode,
            allow_unsupported_controls=allow_unsupported_controls,
        )
        (
            retcode,
            stdout_text,
            err_text,
            peak_rss,
            kill_status,
            stop_msg,
            payload,
        ) = _run_subprocess_guarded(
            cmd,
            worker_tmp=worker_tmp,
            suite=suite,
            out_target=out_target,
            is_logs_dir=is_logs_dir,
            numerics_mode=numerics_mode,
            report_json=report_json,
            timeout_sec=timeout_sec,
            max_rss_gb=max_rss_gb,
            t0=t0,
            monitor=monitor,
            monitor_interval_sec=monitor_interval_sec,
            step_cap=step_cap,
        )
        if staged_dir is not None and is_logs_dir:
            if keep_artifacts:
                _copy_generated_artifacts(staged_dir, pre_snap, out_target)
            else:
                _copy_generated_nets(staged_dir, pre_nets, out_target)

    wall = time.monotonic() - t0
    hist = _locate_history(suite, out_target, is_logs_dir)
    if kill_status:
        rows, retries, iters, mean_iters = _history_telemetry(hist, suite)
        return _trace_types.TraceRunOutcome(
            suite=suite,
            case=case_name,
            status=kill_status,
            termination_code=kill_status,
            steps=rows,
            retries=retries if retries is not None else 0,
            wall_time_sec=wall,
            peak_rss_gb=peak_rss,
            history_path=hist,
            error_message=stop_msg or _summarize_stderr(err_text),
            iters=iters,
            mean_iters=mean_iters,
            stdout_text=stdout_text,
            numerics_mode=numerics_mode,
            extras_language=language,
            extras_handler=handler,
        )
    if retcode != 0 or not payload:
        msg = _summarize_stderr(err_text) if err_text else f"exit={retcode}"
        return _error_outcome(
            suite,
            case_name,
            wall,
            msg,
            numerics_mode,
            hist=hist,
            peak_rss_gb=peak_rss,
            stdout_text=stdout_text,
            extras_language=language,
            extras_handler=handler,
        )
    if run_record_path is not None and run_record_path.is_file():
        attach_err = _attach_extras_to_run_record(
            run_record_path, language, handler
        )
        if attach_err:
            return _error_outcome(
                suite,
                case_name,
                wall,
                f"{suite}/{case_name}: {attach_err}",
                numerics_mode,
                hist=hist,
                peak_rss_gb=peak_rss,
                stdout_text=stdout_text,
                extras_language=language,
                extras_handler=handler,
            )
    if validate_run_record and run_record_path is not None:
        rr_err = _validate_written_run_record(
            run_record_path, f"{suite}/{case_name}"
        )
        if rr_err:
            return _error_outcome(
                suite,
                case_name,
                wall,
                rr_err,
                numerics_mode,
                hist=hist,
                peak_rss_gb=peak_rss,
                stdout_text=stdout_text,
                extras_language=language,
                extras_handler=handler,
            )
    n_rep_stages = len(payload.get("stages", ()))
    eff_stages_total = star_stages_total if suite == "star" else 0
    eff_stage_reached = (n_rep_stages or None) if eff_stages_total > 0 else None
    return _outcome_from_payload(
        suite,
        case_name,
        payload,
        wall=wall,
        peak_rss_gb=peak_rss,
        hist=hist,
        stdout_text=stdout_text,
        numerics_mode=numerics_mode,
        stages_total=eff_stages_total,
        stage_reached=eff_stage_reached,
        extras_language=language,
        extras_handler=handler,
    )
