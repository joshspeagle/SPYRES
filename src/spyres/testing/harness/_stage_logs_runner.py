# SPDX-License-Identifier: GPL-3.0-or-later
"""Runner helper that snapshots per-stage ``stage_logs/`` for ``star`` cases.

Multi-stage MESA ``./rn`` scripts sharing ``log_directory = 'LOGS'`` overwrite
earlier stages' ``LOGS/history.data`` at the start of each ``do_one`` stage
(``star/private/history.f90:426``, ``status='replace'``). This module keeps the
Rust engine's overwrite behavior intact while executing multi-part
shared-``LOGS`` ``star`` cases stage by stage on a temporary workspace copy
and copying each completed stage's ``history.data`` (and ``map_history.data``
if present) into::

    <out_target>/stage_logs/part_NN_<sanitized_inlist>/history.data

matching the ``mesa-histories-v4`` layout exactly.

Note: This module deliberately imports only stdlib and ``spyres._rust`` so
``SPYRES_WORKER_RUST_ONLY=1`` subprocesses avoid importing JAX or Matplotlib.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shlex
import shutil
import tempfile
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from spyres import _rust
from spyres.testing.harness import config_stage, run_record_gate, stage_resets

_STAGE_LABEL_RE = re.compile(r"[^A-Za-z0-9._-]")
_LOG_DIR_RE = re.compile(
    r"^\s*log_directory\s*=\s*['\"]([^'\"]+)['\"]",
    re.IGNORECASE | re.MULTILINE,
)
_WRITE_PROFILES_RE = re.compile(
    r"^\s*write_profiles_flag\s*=\s*(\.(?:true|false)\.)",
    re.IGNORECASE | re.MULTILINE,
)
# Both spellings name an extra controls inlist: the legacy
# ``extra_controls_inlist1_name`` and the indexed
# ``extra_controls_inlist_name(1)`` (``star/defaults/controls.defaults``).
_EXTRA_CTRL_RE = re.compile(
    r"^\s*extra_controls_inlist\w*(?:\(\s*\d+\s*\))?\s*=\s*"
    r"['\"]([^'\"]+)['\"]",
    re.IGNORECASE | re.MULTILINE,
)
_SKIP_SNAPSHOT_TOP = frozenset({"docs", ".mesa_temp_cache"})
_SKIP_HARVEST_NAMES = frozenset({"rn", ".rn_stage_capture", "inlist"})


def sanitize_stage_label(inlist_name: str) -> str:
    """Sanitize a ``do_one`` inlist filename for ``stage_logs/part_NN_*``."""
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
        else:
            if ch == "#" and not has_tok:
                break
            if ch == ";":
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
            elif ch == "'":
                quote = "'"
                has_tok = True
            elif ch == '"':
                quote = '"'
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


def _parse_rn_with_logs_dirs(
    case_dir: pathlib.Path,
    skip_optional: bool,
) -> list[tuple[str, str, str, str | None]]:
    """Return ``(op, arg1, arg2, logs_dir)`` matching Rust's stage order."""
    rust_stages = [
        (str(op), str(a1), str(a2))
        for op, a1, a2 in _rust.star_parse_rn_stages(
            str(case_dir), skip_optional
        )
    ]
    rn_path = case_dir / "rn"
    if not rn_path.is_file():
        return [(op, a1, a2, None) for op, a1, a2 in rust_stages]

    parsed: list[tuple[str, str, str, str | None]] = []
    # Stack items: [parent_active, any_taken, current_active]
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
            if head == "elif":
                if if_stack:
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
            if head == "else":
                if if_stack:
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
            if head == "then":
                continue
            if not parent_active:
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

    if len(parsed) == len(rust_stages) and all(
        p[:3] == r for p, r in zip(parsed, rust_stages, strict=True)
    ):
        return parsed
    return [(op, a1, a2, None) for op, a1, a2 in rust_stages]


def _iter_inlist_stripped(
    case_dir: pathlib.Path,
    inlist_name: str,
    depth: int = 0,
    seen: set[str] | None = None,
) -> Iterator[str]:
    """Yield comment-stripped text of ``inlist_name`` and extra controls."""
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
    depth: int = 0,
) -> str:
    """Resolve ``&controls::log_directory`` for one stage (default ``LOGS``)."""
    for stripped in _iter_inlist_stripped(case_dir, inlist_name, depth):
        matches = _LOG_DIR_RE.findall(stripped)
        if matches:
            val = str(matches[-1]).strip().strip("/")
            if val:
                return val
    return "LOGS"


def inlist_disables_profiles(
    case_dir: pathlib.Path,
    inlist_name: str,
) -> bool:
    """Return whether ``inlist_name`` sets ``write_profiles_flag = .false.``.

    MESA defaults ``write_profiles_flag`` to ``.true.``; ``StarLogsOptions``
    must avoid forcing ``Some(true)`` when a test inlist explicitly disables
    radial profiles.
    """
    last_val: str | None = None
    for stripped in _iter_inlist_stripped(case_dir, inlist_name):
        for match in _WRITE_PROFILES_RE.findall(stripped):
            last_val = match.lower()
    return last_val == ".false."


def snapshot_nets_hashes(case_root: pathlib.Path) -> dict[str, str]:
    """Return filename to SHA-256 hex digest for files under ``nets/``."""
    nets_dir = case_root / "nets"
    if not nets_dir.is_dir():
        return {}
    out: dict[str, str] = {}
    for path in sorted(nets_dir.iterdir()):
        if path.is_file():
            out[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def copy_generated_nets(
    staged_dir: pathlib.Path,
    pre_nets: Mapping[str, str],
    out_target: pathlib.Path,
) -> list[str]:
    """Preserve cold-run ``nets/*`` outputs even without ``keep_artifacts``."""
    nets_dir = staged_dir / "nets"
    if not nets_dir.is_dir():
        return []
    copied: list[str] = []
    for path in sorted(nets_dir.iterdir()):
        if not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if pre_nets.get(path.name) == digest:
            continue
        dst = out_target / "nets" / path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
        copied.append(f"nets/{path.name}")
    return copied


def snapshot_dir_hashes(root: pathlib.Path) -> dict[str, str]:
    """Return relative POSIX path to SHA-256 hex digest under ``root``."""
    out: dict[str, str] = {}
    if not root.is_dir():
        return out
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        top = path.relative_to(root).parts[0]
        if top in _SKIP_SNAPSHOT_TOP:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        out[rel] = digest
    return out


def copy_generated_artifacts(
    staged_dir: pathlib.Path,
    pre_snapshot: Mapping[str, str],
    out_target: pathlib.Path,
) -> list[str]:
    """Copy created or modified files from ``staged_dir`` to ``out_target``.

    Skips driver scripts/wrappers (``rn``, ``inlist`` wrapper) and preserves
    any streaming log files already written directly under ``out_target``.
    """
    copied: list[str] = []
    if not staged_dir.is_dir():
        return copied
    for path in sorted(staged_dir.rglob("*")):
        if not path.is_file():
            continue
        rel_path = path.relative_to(staged_dir)
        rel = rel_path.as_posix()
        top = rel_path.parts[0]
        if top in _SKIP_SNAPSHOT_TOP or rel in _SKIP_HARVEST_NAMES:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if pre_snapshot.get(rel) == digest:
            continue
        dst = out_target / rel_path
        if (
            rel_path.name
            in ("history.data", "map_history.data", "binary_history.data")
            and dst.is_file()
        ):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
        copied.append(rel)
    return copied


def _effective_stage_logs_dir(
    case_dir: pathlib.Path,
    inlist_name: str,
    rn_logs_dir: str | None,
) -> str:
    if rn_logs_dir and rn_logs_dir.strip():
        return rn_logs_dir.strip().strip("/") or "LOGS"
    return _resolve_inlist_log_directory(case_dir, inlist_name)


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
    """Stage ``orig_case_dir`` with relative sibling links cleanly in tmp.

    The staged tree mirrors three ancestor levels of the case, so that a
    relative path written for the upstream layout resolves inside the stage.
    ``tmp_root`` stands for the MESA root: a case's own
    ``&star_job mesa_dir = '../../..'`` (``star/test_suite/starspots``)
    reaches ``tmp_root/data/version_number`` through the linked siblings.
    """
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


def _find_stage_written_history(
    out_target: pathlib.Path,
    eff_logs_dir: str,
) -> pathlib.Path | None:
    expected = out_target / eff_logs_dir / "history.data"
    if expected.is_file():
        return expected
    return None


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
    merged["total_steps"] = sum(
        int(r.get("total_steps", 0)) for r in stage_reps
    )
    merged["total_newton_iterations"] = sum(
        int(r.get("total_newton_iterations", 0)) for r in stage_reps
    )
    merged["total_newton_iters"] = sum(
        int(r.get("total_newton_iters", 0)) for r in stage_reps
    )
    merged["total_retries"] = sum(
        int(r.get("total_retries", 0)) for r in stage_reps
    )
    merged["total_runtime_sec"] = sum(
        float(r.get("total_runtime_sec", 0.0)) for r in stage_reps
    )
    merged["wall_time_ms"] = sum(
        float(r.get("wall_time_ms", 0.0)) for r in stage_reps
    )
    merged["passed"] = failed is None and all(
        bool(r.get("passed", True)) for r in stage_reps
    )
    merged["photo_restart_verified"] = all(
        bool(r.get("photo_restart_verified", True)) for r in stage_reps
    )
    merged["photo_restart_passed"] = all(
        bool(r.get("photo_restart_passed", True)) for r in stage_reps
    )
    merged["assertions_passed"] = all(
        bool(r.get("assertions_passed", True)) for r in stage_reps
    )
    return merged


def _clear_stage_profile_files(log_root: pathlib.Path) -> None:
    """Remove per-stage radial profile files before the next shared stage."""
    if not log_root.is_dir():
        return
    (log_root / "profiles.index").unlink(missing_ok=True)
    for prof_path in log_root.glob("*prof*.data"):
        if prof_path.is_file():
            prof_path.unlink(missing_ok=True)


def _extras_provenance_meta(extras_obj: Any) -> dict[str, str | None]:
    if extras_obj is None:
        return {"language": "none", "handler": None}
    cls = type(extras_obj)
    return {
        "language": "python",
        "handler": f"{cls.__module__}:{cls.__qualname__}",
    }


def _attach_extras_to_run_record(
    run_record_path: pathlib.Path,
    extras_meta: Mapping[str, str | None],
) -> None:
    if not run_record_path.is_file():
        return
    try:
        payload = json.loads(run_record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(payload, dict):
        return
    payload["extras"] = dict(extras_meta)
    run_record_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _snapshot_stage_profile_files(
    log_root: pathlib.Path,
    snap_dir: pathlib.Path,
) -> None:
    """Copy ``profiles.index`` and ``*prof*.data`` into ``snap_dir``."""
    idx_path = log_root / "profiles.index"
    if idx_path.is_file():
        shutil.copy2(idx_path, snap_dir / "profiles.index")
    for prof_path in sorted(log_root.glob("*prof*.data")):
        if prof_path.is_file():
            shutil.copy2(prof_path, snap_dir / prof_path.name)


def _trace_star_once(
    target_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    is_logs_dir: bool,
    numerics_mode: str | None,
    allow_unsupported_controls: bool,
    extras: Any,
    via_config: bool,
    mesa_dir: str | None,
    extras_handler: str | None,
    stage_inlist: str | None = None,
) -> dict[str, Any]:
    if not via_config:
        return dict(
            _rust.trace_star_case(
                str(target_dir),
                str(out_target),
                max_steps_per_stage=max_steps,
                skip_optional=skip_optional,
                respect_intervals=respect_intervals,
                write_profiles=write_profiles,
                is_logs_dir=is_logs_dir,
                numerics_mode=numerics_mode,
                allow_unsupported_controls=allow_unsupported_controls,
                extras=extras,
                stage_inlist=stage_inlist,
            )
        )
    if stage_inlist is not None:
        raise ValueError("stage_inlist cannot be combined with via_config=True")
    with tempfile.TemporaryDirectory(prefix="spyres_cfg_") as cfg_tmp:
        staged = config_stage.stage_case_config(
            target_dir,
            pathlib.Path(cfg_tmp),
            suite="star",
            mesa_dir=mesa_dir,
            inputs_base_dir=target_dir,
            skip_optional=skip_optional,
            allow_unsupported_controls=allow_unsupported_controls,
            extras_active=extras is not None,
            extras_handler=extras_handler,
        )
        return dict(
            _rust.trace_star_config(
                str(staged.config_path),
                str(out_target),
                inputs_base_dir=str(staged.inputs_base_dir),
                max_steps_per_stage=max_steps,
                skip_optional=skip_optional,
                respect_intervals=respect_intervals,
                write_profiles=write_profiles,
                is_logs_dir=is_logs_dir,
                numerics_mode=numerics_mode,
                allow_unsupported_controls=allow_unsupported_controls,
                extras=extras,
            )
        )


def run_star_case_with_stage_logs(
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = False,
    write_profiles: bool = False,
    is_logs_dir: bool = True,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras: Any = None,
    extras_resolver: Callable[[pathlib.Path], Any] | None = None,
    keep_artifacts: bool = False,
    via_config: bool = False,
    mesa_dir: str | None = None,
    extras_handler: str | None = None,
    stage_inlist: str | None = None,
) -> dict[str, Any]:
    """Execute one ``star`` case, snapshotting ``stage_logs/`` and artifacts."""
    if stage_inlist is not None:
        stage_inlist = stage_inlist.strip()
        if not stage_inlist:
            raise ValueError("stage_inlist must not be empty")
        if not skip_optional:
            raise ValueError(
                "stage_inlist cannot be combined with skip_optional=False"
            )
        if via_config:
            raise ValueError(
                "stage_inlist cannot be combined with via_config=True"
            )
    eff_extras_single = (
        extras
        if extras is not None
        else (extras_resolver(case_dir) if extras_resolver else None)
    )
    single_extras_meta = _extras_provenance_meta(eff_extras_single)
    if (
        stage_inlist is not None
        or not is_logs_dir
        or (case_dir / "inlist_multi_stars_job").is_file()
    ):
        if keep_artifacts and is_logs_dir:
            out_target.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="spyres_stage_") as tmp_dir:
                staged_dir = _stage_case_tree(case_dir, pathlib.Path(tmp_dir))
                pre_snap = snapshot_dir_hashes(staged_dir)
                default_inlist = stage_inlist or (
                    "inlist"
                    if (staged_dir / "inlist").is_file()
                    else "inlist_multi_stars_job"
                )
                eff_wp = write_profiles or (
                    not inlist_disables_profiles(staged_dir, default_inlist)
                )
                rep = _trace_star_once(
                    staged_dir,
                    out_target,
                    max_steps=max_steps,
                    skip_optional=skip_optional,
                    respect_intervals=respect_intervals,
                    write_profiles=eff_wp,
                    is_logs_dir=True,
                    numerics_mode=numerics_mode,
                    allow_unsupported_controls=allow_unsupported_controls,
                    extras=eff_extras_single,
                    via_config=via_config,
                    mesa_dir=mesa_dir,
                    extras_handler=extras_handler,
                    stage_inlist=stage_inlist,
                )
                _attach_extras_to_run_record(
                    out_target / "run_record.json", single_extras_meta
                )
                rep["extras"] = dict(single_extras_meta)
                copy_generated_artifacts(staged_dir, pre_snap, out_target)
                return rep
        rep = _trace_star_once(
            case_dir,
            out_target,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            write_profiles=write_profiles,
            is_logs_dir=is_logs_dir,
            numerics_mode=numerics_mode,
            allow_unsupported_controls=allow_unsupported_controls,
            extras=eff_extras_single,
            via_config=via_config,
            mesa_dir=mesa_dir,
            extras_handler=extras_handler,
            stage_inlist=stage_inlist,
        )
        if is_logs_dir:
            _attach_extras_to_run_record(
                out_target / "run_record.json", single_extras_meta
            )
        rep["extras"] = dict(single_extras_meta)
        return rep

    stages = _parse_rn_with_logs_dirs(case_dir, skip_optional)
    do_groups: list[
        tuple[list[tuple[str, str]], str, str, str | None, str]
    ] = []
    pending_cps: list[tuple[str, str]] = []
    for op, a1, a2, rn_logs in stages:
        if op == "cp":
            pending_cps.append((a1, a2))
        elif op == "do_one":
            eff_dir = _effective_stage_logs_dir(case_dir, a1, rn_logs)
            do_groups.append((pending_cps, a1, a2, rn_logs, eff_dir))
            pending_cps = []

    distinct_dirs = {grp[4] for grp in do_groups}
    stage_disables = (
        [inlist_disables_profiles(case_dir, grp[1]) for grp in do_groups]
        if keep_artifacts and do_groups
        else []
    )
    uniform_distinct = (
        len(do_groups) <= 1 or len(distinct_dirs) == len(do_groups)
    ) and (not stage_disables or len(set(stage_disables)) <= 1)
    if uniform_distinct:
        eff_wp = write_profiles
        if keep_artifacts:
            eff_wp = write_profiles or (
                not any(stage_disables) if stage_disables else True
            )
            out_target.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="spyres_stage_") as tmp_dir:
                staged_dir = _stage_case_tree(case_dir, pathlib.Path(tmp_dir))
                pre_snap = snapshot_dir_hashes(staged_dir)
                rep = _trace_star_once(
                    staged_dir,
                    out_target,
                    max_steps=max_steps,
                    skip_optional=skip_optional,
                    respect_intervals=respect_intervals,
                    write_profiles=eff_wp,
                    is_logs_dir=True,
                    numerics_mode=numerics_mode,
                    allow_unsupported_controls=allow_unsupported_controls,
                    extras=eff_extras_single,
                    via_config=via_config,
                    mesa_dir=mesa_dir,
                    extras_handler=extras_handler,
                )
                copy_generated_artifacts(staged_dir, pre_snap, out_target)
                _attach_extras_to_run_record(
                    out_target / "run_record.json", single_extras_meta
                )
                rep["extras"] = dict(single_extras_meta)
                return rep
        rep = _trace_star_once(
            case_dir,
            out_target,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            write_profiles=eff_wp,
            is_logs_dir=is_logs_dir,
            numerics_mode=numerics_mode,
            allow_unsupported_controls=allow_unsupported_controls,
            extras=eff_extras_single,
            via_config=via_config,
            mesa_dir=mesa_dir,
            extras_handler=extras_handler,
        )
        if is_logs_dir:
            _attach_extras_to_run_record(
                out_target / "run_record.json", single_extras_meta
            )
        rep["extras"] = dict(single_extras_meta)
        return rep

    out_target.mkdir(parents=True, exist_ok=True)
    stage_logs_root = out_target / "stage_logs"
    if stage_logs_root.is_dir():
        shutil.rmtree(stage_logs_root)

    # Clear stale logs once before stage 1, then preserve `history.data`
    # across stages to match upstream `do_one` / `stage_logs_helper.sh` so
    # stages that clear `doing_first_model_of_run` append (`history.f90:311`).
    for eff_dir in sorted(distinct_dirs):
        log_root = out_target / eff_dir
        for fname in ("history.data", "map_history.data"):
            (log_root / fname).unlink(missing_ok=True)
        if keep_artifacts:
            _clear_stage_profile_files(log_root)

    stage_reps: list[dict[str, Any]] = []
    stage_run_records: list[tuple[str, dict[str, Any]]] = []
    last_extras_meta = single_extras_meta
    run_record_path = out_target / "run_record.json"
    run_record_path.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="spyres_stage_") as tmp_dir:
        staged_dir = _stage_case_tree(case_dir, pathlib.Path(tmp_dir))
        pre_snap = snapshot_dir_hashes(staged_dir) if keep_artifacts else {}
        pre_nets = {} if keep_artifacts else snapshot_nets_hashes(staged_dir)
        for stage_idx, (
            cps,
            inlist_name,
            out_mod,
            rn_logs,
            eff_dir,
        ) in enumerate(do_groups, start=1):
            log_root = out_target / eff_dir
            (log_root / "map_history.data").unlink(missing_ok=True)
            # `do_one` (`star/test_suite/test_suite_helpers:5-50`) leaves
            # `LOGS/` in place between parts, so `profiles.index` and the
            # profiles of earlier parts stay for `do_save_profiles` to read.

            (staged_dir / "rn").write_text(
                _single_stage_rn_text(cps, inlist_name, out_mod, rn_logs),
                encoding="utf-8",
            )
            stage_extras = (
                extras
                if extras is not None
                else (extras_resolver(case_dir) if extras_resolver else None)
            )
            stage_extras_meta = _extras_provenance_meta(stage_extras)
            last_extras_meta = stage_extras_meta
            eff_wp = write_profiles or (
                keep_artifacts
                and not inlist_disables_profiles(staged_dir, inlist_name)
            )
            run_record_path.unlink(missing_ok=True)
            rep = _trace_star_once(
                staged_dir,
                out_target,
                max_steps=max_steps,
                skip_optional=False,
                respect_intervals=respect_intervals,
                write_profiles=eff_wp,
                is_logs_dir=True,
                numerics_mode=numerics_mode,
                allow_unsupported_controls=allow_unsupported_controls,
                extras=stage_extras,
                via_config=via_config,
                mesa_dir=mesa_dir,
                extras_handler=extras_handler,
            )
            rep["extras"] = dict(stage_extras_meta)
            stage_reps.append(rep)
            label = sanitize_stage_label(inlist_name)
            snap_dir = stage_logs_root / f"part_{stage_idx:02d}_{label}"
            if run_record_path.is_file():
                _attach_extras_to_run_record(run_record_path, stage_extras_meta)
                snap_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(run_record_path, snap_dir / "run_record.json")
                stage_run_records.append(
                    (
                        f"part_{stage_idx:02d}_{label}",
                        json.loads(run_record_path.read_text(encoding="utf-8")),
                    )
                )

            out_mod_ok = (not out_mod) or (staged_dir / out_mod).is_file()
            failed = _stage_failed(
                rep, max_steps=max_steps, out_mod_ok=out_mod_ok
            )
            written_hist = _find_stage_written_history(out_target, eff_dir)
            if written_hist is not None and written_hist.is_file():
                snap_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(written_hist, snap_dir / "history.data")
                map_hist = written_hist.parent / "map_history.data"
                if map_hist.is_file():
                    shutil.copy2(map_hist, snap_dir / "map_history.data")
                if keep_artifacts:
                    _snapshot_stage_profile_files(written_hist.parent, snap_dir)
            elif not failed:
                rep["status"] = "error"
                rep["error"] = (
                    "expected stage history file missing: "
                    f"{eff_dir}/history.data"
                )
                break
            if failed:
                break
        if keep_artifacts:
            copy_generated_artifacts(staged_dir, pre_snap, out_target)
        else:
            copy_generated_nets(staged_dir, pre_nets, out_target)

    if stage_run_records:
        merged_rr = run_record_gate.merge_stage_run_records(
            stage_run_records,
            defaults_lookup=stage_resets.mesa_defaults_lookup(mesa_dir),
        )
        run_record_path.write_text(
            json.dumps(merged_rr, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    merged_rep = _merge_stage_reports(stage_reps)
    merged_rep["extras"] = dict(last_extras_meta)
    return merged_rep


def run_binary_or_astero_via_config(
    suite: str,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = False,
    write_profiles: bool = False,
    is_logs_dir: bool = True,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras: Any = None,
    keep_artifacts: bool = False,
    mesa_dir: str | None = None,
    extras_handler: str | None = None,
) -> dict[str, Any]:
    """Execute ``binary`` or ``astero`` via a staged ``spyres-config/1``.

    Always stages ``binary`` into a writable temp copy because
    ``run_binary_config_with_run_record`` runs directly inside
    ``inputs_base_dir`` without internal ``TempCaseStaging``.
    """
    if suite not in ("binary", "astero"):
        raise ValueError(f"unsupported suite {suite!r}")
    if is_logs_dir:
        out_target.mkdir(parents=True, exist_ok=True)
    else:
        out_target.parent.mkdir(parents=True, exist_ok=True)
    need_stage = suite == "binary" or (keep_artifacts and is_logs_dir)
    with tempfile.TemporaryDirectory(prefix="spyres_cfg_") as tmp_dir:
        tmp_root = pathlib.Path(tmp_dir)
        stage_root = tmp_root / "case_stage"
        cfg_root = tmp_root / "cfg"
        run_dir = (
            _stage_case_tree(case_dir, stage_root) if need_stage else case_dir
        )
        pre_snap = (
            snapshot_dir_hashes(run_dir)
            if (keep_artifacts and is_logs_dir)
            else {}
        )
        staged = config_stage.stage_case_config(
            run_dir,
            cfg_root,
            suite=suite,
            mesa_dir=mesa_dir,
            inputs_base_dir=run_dir,
            skip_optional=skip_optional,
            allow_unsupported_controls=allow_unsupported_controls,
            extras_active=extras is not None,
            extras_handler=extras_handler,
        )
        if suite == "binary":
            rep = dict(
                _rust.trace_binary_config(
                    str(staged.config_path),
                    str(out_target),
                    inputs_base_dir=str(staged.inputs_base_dir),
                    max_steps=max_steps,
                    respect_intervals=respect_intervals,
                    is_logs_dir=is_logs_dir,
                    numerics_mode=numerics_mode,
                    allow_unsupported_controls=allow_unsupported_controls,
                    extras=extras,
                )
            )
        else:
            eff_wp = write_profiles
            if keep_artifacts and is_logs_dir:
                inlists = sorted(
                    p.name for p in run_dir.glob("inlist*") if p.is_file()
                )
                disabled = bool(inlists) and all(
                    inlist_disables_profiles(run_dir, name) for name in inlists
                )
                eff_wp = write_profiles or (not disabled)
            rep = dict(
                _rust.trace_astero_config(
                    str(staged.config_path),
                    str(out_target),
                    inputs_base_dir=str(staged.inputs_base_dir),
                    max_steps_per_stage=max_steps,
                    skip_optional=skip_optional,
                    respect_intervals=respect_intervals,
                    write_profiles=eff_wp,
                    is_logs_dir=is_logs_dir,
                    numerics_mode=numerics_mode,
                    allow_unsupported_controls=allow_unsupported_controls,
                    extras=extras,
                    save_search_tracks=is_logs_dir,
                )
            )
        extras_meta = _extras_provenance_meta(extras)
        if is_logs_dir:
            _attach_extras_to_run_record(
                out_target / "run_record.json", extras_meta
            )
        rep["extras"] = dict(extras_meta)
        if keep_artifacts and is_logs_dir:
            copy_generated_artifacts(run_dir, pre_snap, out_target)
        return rep


def run_binary_or_astero_preserving_artifacts(
    suite: str,
    case_dir: pathlib.Path,
    out_target: pathlib.Path,
    *,
    max_steps: int | None = None,
    skip_optional: bool = True,
    respect_intervals: bool = False,
    write_profiles: bool = False,
    is_logs_dir: bool = True,
    numerics_mode: str | None = None,
    allow_unsupported_controls: bool = False,
    extras: Any = None,
    via_config: bool = False,
    mesa_dir: str | None = None,
    extras_handler: str | None = None,
) -> dict[str, Any]:
    """Execute ``binary`` or ``astero`` in writable staging and keep outputs."""
    if via_config:
        return run_binary_or_astero_via_config(
            suite,
            case_dir,
            out_target,
            max_steps=max_steps,
            skip_optional=skip_optional,
            respect_intervals=respect_intervals,
            write_profiles=write_profiles,
            is_logs_dir=is_logs_dir,
            numerics_mode=numerics_mode,
            allow_unsupported_controls=allow_unsupported_controls,
            extras=extras,
            keep_artifacts=True,
            mesa_dir=mesa_dir,
            extras_handler=extras_handler,
        )
    out_target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="spyres_stage_") as tmp_dir:
        staged_dir = _stage_case_tree(case_dir, pathlib.Path(tmp_dir))
        pre_snap = snapshot_dir_hashes(staged_dir)
        if suite == "binary":
            rep = dict(
                _rust.trace_binary_case(
                    str(staged_dir),
                    str(out_target),
                    max_steps=max_steps,
                    respect_intervals=respect_intervals,
                    is_logs_dir=is_logs_dir,
                    numerics_mode=numerics_mode,
                    allow_unsupported_controls=allow_unsupported_controls,
                    extras=extras,
                )
            )
        elif suite == "astero":
            inlists = sorted(
                p.name for p in staged_dir.glob("inlist*") if p.is_file()
            )
            disabled = bool(inlists) and all(
                inlist_disables_profiles(staged_dir, name) for name in inlists
            )
            eff_wp = write_profiles or (not disabled)
            rep = dict(
                _rust.trace_astero_case(
                    str(staged_dir),
                    str(out_target),
                    max_steps_per_stage=max_steps,
                    skip_optional=skip_optional,
                    respect_intervals=respect_intervals,
                    write_profiles=eff_wp,
                    is_logs_dir=is_logs_dir,
                    numerics_mode=numerics_mode,
                    allow_unsupported_controls=allow_unsupported_controls,
                    extras=extras,
                    save_search_tracks=is_logs_dir,
                )
            )
        else:
            raise ValueError(f"unsupported suite {suite!r}")
        extras_meta = _extras_provenance_meta(extras)
        if is_logs_dir:
            _attach_extras_to_run_record(
                out_target / "run_record.json", extras_meta
            )
        rep["extras"] = dict(extras_meta)
        copy_generated_artifacts(staged_dir, pre_snap, out_target)
        return rep
