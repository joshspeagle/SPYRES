# SPDX-License-Identifier: GPL-3.0-or-later
"""Execution of a planned capture run and assembly of its snapshot.

:func:`execute` runs the frozen engine for one window, filters the dump,
collects the history and requested artifacts, scans what was captured,
writes ``manifest.toml`` and verifies every hash. :func:`assemble` does the
part after the engine run, so a dump obtained some other way (or a
synthetic one in tests) becomes a snapshot the same way.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from spyres.lab.capture import manifest as mf
from spyres.lab.capture.history import (
    SECONDS_PER_YEAR,
    read_star_ages,
    read_surf_avg_omega,
)
from spyres.lab.capture.plan import STEPDUMP, STEPDUMP_RAW, TRACE_DIR, Run
from spyres.lab.capture.recipe import Target, Window
from spyres.lab.capture.start_model import (
    EXPECTED_MOD_VERSION,
    is_expected_mod_version,
    part_first_model,
    read_mod_version_number,
    resolve_start_model_file,
)
from spyres.lab.capture.stepdump import (
    ROTATION_VARIABLES,
    DumpSummary,
    filter_dump,
    jacobian_spec_zones,
    scan,
)

ENGINE_NAME = "mesa-26.4.1"
"""Name of the frozen engine recorded in manifests."""


@dataclasses.dataclass(frozen=True)
class Outcome:
    """Result of one capture.

    Attributes:
        snapshot_dir: The snapshot directory.
        returncode: Engine exit status (``None`` when not run).
        missing_models: Window models (after ``keep``) without a call.
        incomplete_models: Models whose first call lacks per-zone records,
            or a complete Jacobian when one was requested.
        problems: Hash verification messages (empty when all match).
    """

    snapshot_dir: pathlib.Path
    returncode: int | None
    missing_models: list[int]
    incomplete_models: list[int]
    problems: list[str]

    @property
    def ok(self) -> bool:
        """Whether the engine succeeded and the snapshot is complete."""
        return (
            self.returncode in (0, None)
            and not self.missing_models
            and not self.incomplete_models
            and not self.problems
        )


def utc_now() -> str:
    """UTC time as ``YYYY-MM-DDTHH:MM:SS.ffffffZ``."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def engine_version(engine_cmd: Sequence[str]) -> tuple[str, str]:
    """Asks the engine for its version.

    Args:
        engine_cmd: Engine command words.

    Returns:
        ``(version, full line)`` from ``<engine> --version``, or
        ``("unknown", message)`` when the command fails.
    """
    try:
        res = subprocess.run(
            [*engine_cmd, "--version"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "unknown", f"--version failed: {exc}"
    line = res.stdout.strip().splitlines()[0] if res.stdout.strip() else ""
    if res.returncode != 0 or not line:
        return "unknown", f"--version exited {res.returncode}"
    return line.split()[0], line


def window_gaps(target: Target, window: Window) -> list[dict[str, str]]:
    """Quantities this window cannot capture with the existing switches."""
    gaps = [
        {
            "quantity": "residual_per_iteration",
            "reason": (
                "the step dump writes EQU only at the solver call; later "
                "Newton iterations have scalar norms (RESID) and, with "
                "XTRA Jacobians, blocks but no residual vector"
            ),
        },
        {
            "quantity": "micro_outputs_full",
            "reason": (
                "AUX holds ten derived fields; full EOS, opacity, "
                "neutrino and rate outputs with partials are not dumped"
            ),
        },
    ]
    if not window.jacobian_zones:
        gaps.append(
            {
                "quantity": "jacobian",
                "reason": "window did not set SPYRES_STEPDUMP_XTRA_JAC_ZONES",
            }
        )
    if target.op_split_burn:
        gaps.append(
            {
                "quantity": "burn_inputs",
                "reason": (
                    "op_split_burn: STATE mass fractions are after the "
                    "split burn; the burn's own inputs are not dumped"
                ),
            }
        )
    if target.rotation:
        gaps.append(
            {
                "quantity": "omega",
                "reason": (
                    "angular velocity is not a solver variable and is not "
                    "in the step dump"
                ),
            }
        )
    return gaps


def jacobian_spec_covers(spec: str, nz: int) -> bool:
    """Whether a ``SPYRES_STEPDUMP_XTRA_JAC_ZONES`` value covers zones
    ``1..nz`` (so a complete Jacobian is expected).

    Args:
        spec: Comma-separated 1-based zones and ``a:b`` ranges, or ``""``.
        nz: Zone count of the call.

    Returns:
        ``True`` when every zone ``1..nz`` is listed.
    """
    if not spec or nz <= 0:
        return False
    zones = jacobian_spec_zones(spec, nz)
    return all(z in zones for z in range(1, nz + 1))


def _rel(base: pathlib.Path, p: pathlib.Path) -> str:
    return p.relative_to(base).as_posix()


def has_rotation_state(summary: DumpSummary) -> bool:
    """Whether any star's captured ``NAMES`` record holds a rotation variable.

    Uses exact token membership against :data:`ROTATION_VARIABLES` so species
    such as ``prot`` are never misclassified as rotation.
    """
    return any(
        v in ROTATION_VARIABLES
        for names in summary.names.values()
        for v in names.variables
    )


_BIT_FOR_ROTATION = 1 << 4
_BIT_FOR_J_ROT = 1 << 12
_ROTATION_PROV_KEYS = frozenset(
    {
        "controls.rotation_flag",
        "controls.d_omega_flag",
        "star_job.change_rotation_flag",
        "star_job.change_initial_rotation_flag",
        "star_job.new_rotation_flag",
        "star_job.do_rotation_near_zams",
        "star_job.near_zams_relax_omega_div_omega_crit",
    }
)


def _prov_entry_enabled(
    entry: Mapping[str, Any], max_model: int | None
) -> bool:
    eff = entry.get("effective_value")
    if eff is True:
        return True
    if isinstance(eff, (int, float)) and not isinstance(eff, bool) and eff != 0:
        return True
    hist = entry.get("history")
    if isinstance(hist, list):
        for item in hist:
            if not isinstance(item, Mapping):
                continue
            val = item.get("value")
            mnum = item.get("model_number")
            if (
                max_model is not None
                and isinstance(mnum, int)
                and not isinstance(mnum, bool)
                and mnum > max_model
            ):
                continue
            if val is True:
                return True
            if (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and val != 0
            ):
                return True
    return False


def _mod_has_rotation(mod_path: pathlib.Path) -> tuple[bool | None, str]:
    """Inspects a saved ``.mod`` header for rotation bits or columns."""
    if not mod_path.is_file():
        return None, f"cannot inspect loaded model for rotation: {mod_path}"
    try:
        saw_file_type = False
        with mod_path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = _strip_fortran_comment(raw).strip()
                if not line:
                    continue
                if not saw_file_type:
                    toks = line.split()
                    try:
                        ftype = int(toks[0])
                    except ValueError:
                        return (
                            None,
                            "cannot inspect loaded model for rotation: "
                            f"bad file_type in {mod_path.name}",
                        )
                    saw_file_type = True
                    if ftype & (_BIT_FOR_ROTATION | _BIT_FOR_J_ROT):
                        return True, "loaded model carries rotation"
                    continue
                toks = line.split()
                if "lnd" in toks and "lnT" in toks:
                    if "omega" in toks or "j_rot" in toks:
                        return True, "loaded model carries rotation"
                    return (
                        False,
                        "run_record provenance has no rotation controls and "
                        "loaded model has no omega",
                    )
    except OSError:
        return None, f"cannot inspect loaded model for rotation: {mod_path}"
    return None, "cannot inspect loaded model for rotation: header incomplete"


def _read_explicit_rotation_flag(
    snapshot: pathlib.Path,
    captured_models: Sequence[int],
) -> tuple[bool | None, str]:
    """Reads explicit ``provenance["controls.rotation_flag"]`` if present."""
    rec_path = snapshot / TRACE_DIR / "run_record.json"
    if not rec_path.is_file():
        return None, "run_record.json missing"
    data = json.loads(rec_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        return None, "run_record.json is not an object"
    prov = data.get("provenance")
    if not isinstance(prov, Mapping) or "controls.rotation_flag" not in prov:
        return None, "controls.rotation_flag absent from provenance"
    entry = prov["controls.rotation_flag"]
    if not isinstance(entry, Mapping):
        return None, "controls.rotation_flag is not an object"
    max_model = max(captured_models) if captured_models else None
    eff = entry.get("effective_value")
    hist = entry.get("history")
    hist_true = False
    if isinstance(hist, list):
        for item in hist:
            if not isinstance(item, Mapping):
                continue
            val = item.get("value")
            mnum = item.get("model_number")
            if val is True and (
                max_model is None
                or not isinstance(mnum, int)
                or mnum <= max_model
            ):
                hist_true = True
                break
    if eff is True or hist_true:
        return True, "run_record controls.rotation_flag=true"
    if eff is False:
        return False, "run_record controls.rotation_flag=false"
    return None, "controls.rotation_flag unresolved"


def _read_default_rotation_fallback(
    snapshot: pathlib.Path,
    captured_models: Sequence[int],
    start_model_path: pathlib.Path | None = None,
) -> tuple[bool | None, str]:
    """Checks full provenance + loaded ``.mod`` when flag & history absent."""
    rec_path = snapshot / TRACE_DIR / "run_record.json"
    if not rec_path.is_file():
        return None, "run_record.json missing"
    data = json.loads(rec_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        return None, "run_record.json is not an object"
    prov = data.get("provenance")
    if (
        not isinstance(prov, Mapping)
        or data.get("schema") != "spyres-run-record/1"
        or "controls.__freeze_initial__" not in prov
    ):
        return None, "controls.rotation_flag absent from provenance"
    max_model = max(captured_models) if captured_models else None
    for key, entry in sorted(prov.items()):
        if not isinstance(entry, Mapping):
            continue
        low = key.lower()
        is_rot_key = key in _ROTATION_PROV_KEYS or (
            key.startswith(("star_job.", "controls."))
            and ("rotation" in low or "omega" in low)
        )
        if is_rot_key and _prov_entry_enabled(entry, max_model):
            return True, f"run_record {key} enables rotation"

    load_saved = prov.get("star_job.load_saved_model")
    if (
        isinstance(load_saved, Mapping)
        and load_saved.get("effective_value") is True
    ):
        if start_model_path is None:
            return None, "cannot inspect loaded model for rotation"
        return _mod_has_rotation(start_model_path)
    return False, "run_record provenance has no rotation controls"


def derive_rotation(
    snapshot: pathlib.Path,
    summary: DumpSummary,
    histories: Sequence[pathlib.Path],
    wanted_models: Sequence[int],
    *,
    start_model_path: pathlib.Path | None = None,
) -> tuple[bool | None, str]:
    """Derives whether a capture rotates from run record, history, and NAMES.

    Returns:
        ``(True | False | None, detail)`` where ``None`` means cannot tell.
        Any positive signal wins; ``False`` requires at least one definitive
        ``False`` source and no unresolved ``cannot_tell`` history check.
    """
    positives: list[str] = []
    negatives: list[str] = []
    unknowns: list[str] = []

    all_models = sorted(
        {m for sid in summary.names for m in summary.models(sid)}
    ) or list(wanted_models)
    rr_val, rr_msg = _read_explicit_rotation_flag(snapshot, all_models)
    if rr_val is True:
        positives.append(rr_msg)
    elif rr_val is False:
        negatives.append(rr_msg)

    if not histories:
        unknowns.append("no trace history.data")
    else:
        for h in histories:
            rel = _rel(snapshot, h)
            sid = _history_star_id(rel)
            star_models = summary.models(sid if sid is not None else 1)
            models = star_models if star_models else list(wanted_models)
            omega_map = read_surf_avg_omega(h)
            if omega_map is None:
                unknowns.append(f"{rel}: surf_avg_omega column missing")
                continue
            checked = [m for m in models if m in omega_map]
            if not checked:
                unknowns.append(
                    f"{rel}: no captured models present for surf_avg_omega"
                )
                continue
            nonzero = [m for m in checked if abs(omega_map[m]) > 0.0]
            if nonzero:
                positives.append(
                    f"{rel}: surf_avg_omega nonzero at model {nonzero[0]}"
                )
            else:
                negatives.append(f"{rel}: surf_avg_omega=0")

    if has_rotation_state(summary):
        positives.append("stepdump NAMES contains rotation variable")

    if positives:
        return True, "; ".join(positives)
    if rr_val is False or (negatives and not unknowns):
        return False, "; ".join(negatives)
    if rr_val is None and unknowns:
        fb_val, fb_msg = _read_default_rotation_fallback(
            snapshot, all_models, start_model_path=start_model_path
        )
        if fb_val is True:
            return True, fb_msg
        if fb_val is False:
            return False, fb_msg
    return None, "; ".join(unknowns or [rr_msg])


def _history_star_id(rel: str) -> int | None:
    """Returns the star id inferred from ``LOGS<id>/history.data``, if any."""
    for part in pathlib.PurePosixPath(rel).parts:
        if part.startswith("LOGS") and part[4:].isdigit():
            return int(part[4:])
    return None


def _argv_mesa_dir(argv: Sequence[str]) -> pathlib.Path | None:
    """Returns the ``--mesa-dir`` value from a planned engine argv, if any."""
    for i, tok in enumerate(argv[:-1]):
        if tok == "--mesa-dir":
            return pathlib.Path(argv[i + 1])
    return None


def _argv_replace_flag(
    argv: Sequence[str], flag: str, value: str
) -> tuple[str, ...]:
    """Returns ``argv`` with ``flag``'s value replaced by ``value``."""
    out = list(argv)
    idx = out.index(flag)
    out[idx + 1] = value
    return tuple(out)


_CONTROLS_KV_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\(\s*(\d+)\s*\))?\s*=\s*(.+?)\s*$"
)


def _strip_fortran_comment(line: str) -> str:
    """Strips a Fortran ``!`` comment outside single/double quotes."""
    in_quote: str | None = None
    for i, ch in enumerate(line):
        if in_quote is not None:
            if ch == in_quote:
                in_quote = None
        elif ch in ("'", '"'):
            in_quote = ch
        elif ch == "!":
            return line[:i]
    return line


def _unquote_fortran(val: str) -> str:
    s = val.strip().rstrip(",").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    return s


def _controls_chain(
    case_dir: pathlib.Path,
    inlist_name: str,
    seen: set[pathlib.Path],
) -> list[pathlib.Path]:
    """Follows ``read_extra_controls_inlist`` in active evaluation order."""
    path = (case_dir / inlist_name).resolve()
    if path in seen or not path.is_file():
        return []
    seen.add(path)
    read_extra: dict[int, bool] = {}
    extra_name: dict[int, str] = {}
    in_controls = False
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = _strip_fortran_comment(raw).strip()
        if not line:
            continue
        low = line.lower()
        if not in_controls:
            if low == "&controls" or low.startswith("&controls "):
                in_controls = True
            continue
        if low == "/" or low.startswith("/"):
            in_controls = False
            continue
        m = _CONTROLS_KV_RE.match(line)
        if not m:
            continue
        key = m.group(1).lower()
        idx_s = m.group(2)
        val = m.group(3)
        if key == "read_extra_controls_inlist" and idx_s is not None:
            read_extra[int(idx_s)] = _unquote_fortran(val).lower() in (
                ".true.",
                "t",
                "true",
            )
        elif key == "extra_controls_inlist_name" and idx_s is not None:
            extra_name[int(idx_s)] = _unquote_fortran(val)
    chain = [path]
    for idx in sorted(read_extra):
        if read_extra[idx] and idx in extra_name:
            chain.extend(_controls_chain(case_dir, extra_name[idx], seen))
    return chain


def _inject_controls_overrides(
    path: pathlib.Path,
    overrides: Sequence[tuple[str, int | str]],
) -> None:
    """Inserts overrides before the closing ``/`` of the last ``&controls``."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    in_controls = False
    close_idx: int | None = None
    for i, raw in enumerate(lines):
        stripped = _strip_fortran_comment(raw).strip().lower()
        if not in_controls:
            if stripped == "&controls" or stripped.startswith("&controls "):
                in_controls = True
            continue
        if stripped == "/" or stripped.startswith("/"):
            close_idx = i
            in_controls = False
    if close_idx is None:
        raise ValueError(f"{path}: no closed &controls block found")
    inserted = [f"  {k} = {v}" for k, v in overrides]
    new_lines = lines[:close_idx] + inserted + lines[close_idx:]
    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _activate_column_list(
    dst_path: pathlib.Path,
    default_path: pathlib.Path,
    columns: Sequence[str],
    *,
    label: str,
    allow_multi_token: bool = True,
) -> None:
    """Ensures every requested (possibly multi-token) column spec is active."""
    if not dst_path.is_file():
        if not default_path.is_file():
            raise FileNotFoundError(
                f"{dst_path} and {default_path}: {dst_path.name} not found"
            )
        shutil.copy2(default_path, dst_path)
    lines = dst_path.read_text(encoding="utf-8", errors="replace").splitlines()
    active_toks = [
        toks for ln in lines if (toks := _strip_fortran_comment(ln).split())
    ]

    def _is_active(tok_rows: Sequence[list[str]], c_toks: list[str]) -> bool:
        n = len(c_toks)
        return any(row[:n] == c_toks for row in tok_rows)

    to_append: list[str] = []
    for col in columns:
        c_toks = col.split()
        if not c_toks:
            continue
        if not allow_multi_token and len(c_toks) != 1:
            raise ValueError(
                f"{dst_path}: requested {label} not active: {[col]}"
            )
        if _is_active(active_toks, c_toks):
            continue
        joined = r"\s+".join(re.escape(t) for t in c_toks)
        pat = re.compile(rf"^(\s*)!+\s*({joined}(?:\s*!.*|\s*))$")
        uncommented = False
        for idx, ln in enumerate(lines):
            m = pat.match(ln)
            if m:
                lines[idx] = f"{m.group(1)}{m.group(2)}"
                active_toks.append(c_toks)
                uncommented = True
                break
        if not uncommented:
            to_append.append(col)
            active_toks.append(c_toks)
    dst_path.write_text("\n".join(lines + to_append) + "\n", encoding="utf-8")
    verify_toks = [
        toks
        for ln in dst_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
        if (toks := _strip_fortran_comment(ln).split())
    ]
    missing_cols = [
        c for c in columns if not _is_active(verify_toks, c.split())
    ]
    if missing_cols:
        raise ValueError(
            f"{dst_path}: requested {label} not active: {missing_cols}"
        )


def _stage_mesa_dir_copy(
    mesa_dir: pathlib.Path,
    target: Target,
    staging_dir: pathlib.Path,
) -> pathlib.Path:
    """Copies only ``target.case`` and symlinks the rest of ``mesa_dir``."""
    src_case = mesa_dir / target.suite / "test_suite" / target.case
    if not src_case.is_dir():
        raise FileNotFoundError(f"{src_case}: test-case directory not found")
    staging_dir.mkdir(parents=True, exist_ok=True)
    for entry in mesa_dir.iterdir():
        if entry.name != target.suite:
            (staging_dir / entry.name).symlink_to(entry.resolve())
            continue
        dst_suite = staging_dir / target.suite
        dst_suite.mkdir(parents=True, exist_ok=True)
        for child in entry.iterdir():
            if child.name != "test_suite":
                (dst_suite / child.name).symlink_to(child.resolve())
                continue
            dst_ts = dst_suite / "test_suite"
            dst_ts.mkdir(parents=True, exist_ok=True)
            for case_entry in child.iterdir():
                if case_entry.name == target.case:
                    shutil.copytree(
                        case_entry, dst_ts / case_entry.name, symlinks=True
                    )
                else:
                    (dst_ts / case_entry.name).symlink_to(case_entry.resolve())
    return staging_dir / target.suite / "test_suite" / target.case


def _stage_history_mesa_dir(
    mesa_dir: pathlib.Path,
    target: Target,
    window: Window,
    staging_dir: pathlib.Path,
) -> pathlib.Path:
    """Stages a case copy with ``window.history_columns`` activated."""
    dst_case = _stage_mesa_dir_copy(mesa_dir, target, staging_dir)
    if window.history_columns:
        _activate_column_list(
            dst_case / "history_columns.list",
            mesa_dir / target.suite / "defaults" / "history_columns.list",
            window.history_columns,
            label="history_columns",
        )
    return dst_case


def _stage_profile_mesa_dir(
    mesa_dir: pathlib.Path,
    target: Target,
    window: Window,
    staging_dir: pathlib.Path,
) -> pathlib.Path:
    """Stages a case copy for profile output (and optional column lists)."""
    dst_case = _stage_mesa_dir_copy(mesa_dir, target, staging_dir)
    chain = _controls_chain(dst_case, target.part_inlist, set())
    if not chain:
        raise FileNotFoundError(
            f"{dst_case / target.part_inlist}: part_inlist not found"
        )
    target_inlist: pathlib.Path | None = None
    for cand in reversed(chain):
        raw = cand.read_text(encoding="utf-8", errors="replace")
        if any(
            (s := _strip_fortran_comment(ln).strip().lower()) == "&controls"
            or s.startswith("&controls ")
            for ln in raw.splitlines()
        ):
            target_inlist = cand
            break
    if target_inlist is None:
        raise ValueError(
            f"{dst_case / target.part_inlist}: no &controls block found"
        )
    max_models = max(400000, len(window.models) + 100)
    overrides: list[tuple[str, int | str]] = [
        ("write_profiles_flag", ".true."),
        ("profile_interval", window.profile_interval),
        ("max_num_profile_models", max_models),
    ]
    if window.write_model_with_profile:
        overrides.append(("write_model_with_profile", ".true."))
    _inject_controls_overrides(target_inlist, overrides)
    if window.replace_profile_columns:
        pcol_path = dst_case / "profile_columns.list"
        cleaned = [c.strip() for c in window.profile_columns]
        bad_cols = [c for c in cleaned if len(c.split()) != 1]
        if bad_cols:
            raise ValueError(
                f"{pcol_path}: replace_profile_columns entries must be "
                f"single tokens: {bad_cols}"
            )
        pcol_path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
        verify_active = {
            toks[0]
            for ln in pcol_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if (toks := _strip_fortran_comment(ln).split())
        }
        missing_cols = [c for c in cleaned if c not in verify_active]
        if missing_cols:
            raise ValueError(
                f"{pcol_path}: requested profile_columns not active: "
                f"{missing_cols}"
            )
    elif window.profile_columns:
        _activate_column_list(
            dst_case / "profile_columns.list",
            mesa_dir / target.suite / "defaults" / "profile_columns.list",
            window.profile_columns,
            label="profile_columns",
            allow_multi_token=False,
        )
    if window.history_columns:
        _activate_column_list(
            dst_case / "history_columns.list",
            mesa_dir / target.suite / "defaults" / "history_columns.list",
            window.history_columns,
            label="history_columns",
        )
    return dst_case


def _log_tail(path: pathlib.Path, max_lines: int = 30) -> str:
    """Returns the last ``max_lines`` non-empty lines of ``path``."""
    try:
        lines = [
            ln
            for ln in path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if ln.strip()
        ]
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:])


def _history_sha256_summary(
    base_trace: pathlib.Path,
    prof_trace: pathlib.Path,
) -> tuple[str, str]:
    """Checks all ``history.data`` files are byte-identical; returns hashes."""
    base_hists = {
        _rel(base_trace, p): p for p in sorted(base_trace.rglob("history.data"))
    }
    prof_hists = {
        _rel(prof_trace, p): p for p in sorted(prof_trace.rglob("history.data"))
    }
    if not prof_hists or set(base_hists) != set(prof_hists):
        raise ValueError(
            f"profile run history files {sorted(prof_hists)} do not match "
            f"baseline {sorted(base_hists)}"
        )
    prof_shas: list[tuple[str, str]] = []
    base_shas: list[tuple[str, str]] = []
    for rel in sorted(prof_hists):
        h_sha, _ = mf.sha256_file(prof_hists[rel])
        b_sha, _ = mf.sha256_file(base_hists[rel])
        if h_sha != b_sha:
            raise ValueError(
                f"profile run changed {rel}: "
                f"history_sha256={h_sha} != baseline_history_sha256={b_sha}"
            )
        prof_shas.append((rel, h_sha))
        base_shas.append((rel, b_sha))
    if len(prof_shas) == 1:
        return prof_shas[0][1], base_shas[0][1]
    digest_p = hashlib.sha256(
        "".join(f"{r}:{s}\n" for r, s in prof_shas).encode("utf-8")
    ).hexdigest()
    digest_b = hashlib.sha256(
        "".join(f"{r}:{s}\n" for r, s in base_shas).encode("utf-8")
    ).hexdigest()
    return digest_p, digest_b


_PROFILE_FILE_RE = re.compile(r"^profile(\d+)\.data$")
_PROFILE_MOD_RE = re.compile(r"^profile(\d+)\.mod$")
_PROFILE_HDR_RE = re.compile(r"^(\s*)(\d+)(\s+)(models?\.)?(.*)$")


def _rewrite_profiles_index_header(header: str, count: int) -> str:
    """Updates the entry count (and ``model.``/``models.`` noun) in header."""
    m = _PROFILE_HDR_RE.match(header)
    if not m:
        raise ValueError(f"malformed profiles.index header: {header!r}")
    noun = m.group(4)
    if noun is not None:
        noun = "model." if count == 1 else "models."
        return f"{count:12}{m.group(3)}{noun}{m.group(5)}"
    return f"{count:12}{m.group(3)}{m.group(5)}"


def _filter_profiles_to_keep(
    snapshot: pathlib.Path,
    keep: set[int],
    *,
    expect_model_sidecars: bool = False,
) -> list[int]:
    """Filters ``profiles.index`` and unlinks unkept profile/sidecar files."""
    trace = snapshot / TRACE_DIR
    indices = sorted(
        (
            p
            for p in trace.rglob("profiles.index")
            if p.is_file() and p.parent.name.startswith("LOGS")
        ),
        key=lambda p: _rel(snapshot, p),
    )
    if not indices:
        raise ValueError(
            "profiles requested with keep, but no "
            "trace/LOGS*/profiles.index files were written"
        )
    all_kept_models: set[int] = set()
    for index_path in indices:
        raw_lines = [
            ln
            for ln in index_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if ln.strip()
        ]
        if not raw_lines:
            raise ValueError(
                f"{_rel(snapshot, index_path)}: empty profiles.index"
            )
        header = raw_lines[0]
        kept_lines: list[str] = []
        kept_models: set[int] = set()
        kept_profs: set[int] = set()
        for ln in raw_lines[1:]:
            toks = ln.split()
            if len(toks) < 3:
                raise ValueError(
                    f"{_rel(snapshot, index_path)}: malformed row {ln!r}"
                )
            try:
                model_num = int(toks[0])
                _priority = int(toks[1])
                prof_num = int(toks[2])
            except ValueError as exc:
                raise ValueError(
                    f"{_rel(snapshot, index_path)}: malformed row {ln!r}"
                ) from exc
            if model_num in keep:
                kept_lines.append(ln)
                kept_models.add(model_num)
                kept_profs.add(prof_num)
        missing = sorted(keep - kept_models)
        if missing:
            raise ValueError(
                f"{_rel(snapshot, index_path)}: missing profiles for kept "
                f"models {missing}"
            )
        if expect_model_sidecars:
            missing_mods = sorted(
                pn
                for pn in kept_profs
                if not (index_path.parent / f"profile{pn}.mod").is_file()
            )
            if missing_mods:
                raise ValueError(
                    f"{_rel(snapshot, index_path)}: missing sidecar .mod "
                    f"files for kept profile numbers {missing_mods}"
                )
        new_header = _rewrite_profiles_index_header(header, len(kept_lines))
        index_path.write_text(
            "\n".join([new_header, *kept_lines]) + "\n", encoding="utf-8"
        )
        for p in sorted(index_path.parent.iterdir()):
            if not p.is_file():
                continue
            fm = _PROFILE_FILE_RE.match(p.name) or _PROFILE_MOD_RE.match(p.name)
            if fm and int(fm.group(1)) not in kept_profs:
                p.unlink()
        all_kept_models.update(kept_models)
    return sorted(all_kept_models)


def _read_profile_index_models(
    snapshot: pathlib.Path,
    *,
    expect_model_sidecars: bool = False,
) -> list[int]:
    """Reads model numbers from ``trace/LOGS*/profiles.index``."""
    trace = snapshot / TRACE_DIR
    indices = sorted(
        (
            p
            for p in trace.rglob("profiles.index")
            if p.is_file() and p.parent.name.startswith("LOGS")
        ),
        key=lambda p: _rel(snapshot, p),
    )
    models: set[int] = set()
    for index_path in indices:
        raw_lines = [
            ln
            for ln in index_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if ln.strip()
        ]
        for ln in raw_lines[1:]:
            toks = ln.split()
            if len(toks) < 3:
                raise ValueError(
                    f"{_rel(snapshot, index_path)}: malformed row {ln!r}"
                )
            model_num = int(toks[0])
            prof_num = int(toks[2])
            if (
                expect_model_sidecars
                and not (index_path.parent / f"profile{prof_num}.mod").is_file()
            ):
                raise ValueError(
                    f"{_rel(snapshot, index_path)}: missing sidecar .mod "
                    f"file for profile number {prof_num}"
                )
            models.add(model_num)
    return sorted(models)


def _collect_profile_files(snapshot: pathlib.Path) -> list[pathlib.Path]:
    """Returns sorted ``trace/LOGS*/profiles.index`` and ``profile*.data``."""
    trace = snapshot / TRACE_DIR
    found: set[pathlib.Path] = set()
    for pat in ("profiles.index", "profile*.data"):
        for p in trace.rglob(pat):
            if p.is_file() and p.parent.name.startswith("LOGS"):
                found.add(p)
    return sorted(found, key=lambda p: _rel(snapshot, p))


def _collect_profile_model_files(snapshot: pathlib.Path) -> list[pathlib.Path]:
    """Returns sorted ``trace/LOGS*/profile*.mod`` sidecar model files."""
    trace = snapshot / TRACE_DIR
    found: set[pathlib.Path] = set()
    for p in trace.rglob("profile*.mod"):
        if p.is_file() and p.parent.name.startswith("LOGS"):
            found.add(p)
    return sorted(found, key=lambda p: _rel(snapshot, p))


def assemble(
    snapshot: pathlib.Path,
    target: Target,
    window: Window,
    *,
    engine: Mapping[str, Any],
    env: Mapping[str, str],
    created_at: str,
    mesa_dir: pathlib.Path | str | None = None,
    profiles_info: Mapping[str, str] | None = None,
) -> Outcome:
    """Turns the files in a snapshot directory into a verified snapshot.

    Expects ``stepdump.raw.txt`` (the engine's dump) and the trace output
    under ``trace/``. Writes the filtered ``stepdump.txt``, then
    ``manifest.toml``, then re-hashes every listed file.

    Args:
        snapshot: Snapshot directory.
        target: The target.
        window: The window.
        engine: ``[engine]`` table.
        env: Step-dump variables used (recorded with the snapshot path
            written as ``<snapshot>``).
        created_at: Manifest timestamp.

    Returns:
        The outcome (``returncode`` is ``None``).

    Raises:
        FileNotFoundError: If the raw dump is missing.
        ValueError: If the dump has no ``NAMES`` record.
    """
    raw = snapshot / STEPDUMP_RAW
    if not raw.is_file():
        raise FileNotFoundError(f"{raw}: the engine wrote no step dump")
    keep = set(window.keep) if window.keep else None
    filter_dump(
        raw,
        snapshot / STEPDUMP,
        keep_model=(lambda m: m in keep) if keep else None,
        max_jacobian_iteration=window.jacobian_iterations,
    )
    raw_digest, raw_size = mf.sha256_file(raw)
    summary = scan(snapshot / STEPDUMP)
    files = [mf.file_entry(snapshot, STEPDUMP, "stepdump", "stepdump")]
    histories = sorted((snapshot / TRACE_DIR).rglob("history.data"))
    ages: dict[int, float] = {}
    ages_by_star: dict[int, dict[int, float]] = {}
    for h in histories:
        rel = _rel(snapshot, h)
        files.append(mf.file_entry(snapshot, rel, "history", "history"))
        star_ages = read_star_ages(h)
        sid = _history_star_id(rel)
        if sid is not None:
            ages_by_star.setdefault(sid, {}).update(star_ages)
        else:
            ages.update(star_ages)
    for bh in sorted((snapshot / TRACE_DIR).rglob("binary_history.data")):
        files.append(
            mf.file_entry(snapshot, _rel(snapshot, bh), "history", "history")
        )
    step_end: dict[str, Any] | None = None
    model_sidecars: dict[str, Any] | None = None
    if profiles_info is not None:
        if keep is not None:
            kept_profile_models = _filter_profiles_to_keep(
                snapshot,
                keep,
                expect_model_sidecars=window.write_model_with_profile,
            )
        else:
            kept_profile_models = _read_profile_index_models(
                snapshot,
                expect_model_sidecars=window.write_model_with_profile,
            )
        profile_paths = _collect_profile_files(snapshot)
        if not profile_paths:
            raise ValueError(
                "profiles requested but no trace/LOGS*/profiles.index or "
                "profile*.data files were written"
            )
        profile_rels: list[str] = []
        for pp in profile_paths:
            rel = _rel(snapshot, pp)
            files.append(mf.file_entry(snapshot, rel, "profile", "profile"))
            profile_rels.append(rel)
        step_end = {
            "state_point": "step_end",
            "source": "profile",
            "float_format": mf.PROFILE_FLOAT_FORMAT,
            "significant_digits": mf.PROFILE_SIGNIFICANT_DIGITS,
            "history_byte_identical": True,
            "history_sha256": profiles_info["history_sha256"],
            "baseline_history_sha256": profiles_info["baseline_history_sha256"],
            "precision_note": mf.PROFILE_PRECISION_NOTE,
            "files": profile_rels,
        }
        if window.write_model_with_profile:
            mod_paths = _collect_profile_model_files(snapshot)
            if not mod_paths or not kept_profile_models:
                raise ValueError(
                    "write_model_with_profile requested but no "
                    "trace/LOGS*/profile*.mod files were written"
                )
            mod_rels: list[str] = []
            for mp in mod_paths:
                rel = _rel(snapshot, mp)
                files.append(mf.file_entry(snapshot, rel, "artifact", "model"))
                mod_rels.append(rel)
            model_sidecars = {
                "state_point": "step_end",
                "source": "write_model_with_profile",
                "note": mf.MODEL_SIDECAR_NOTE,
                "models": kept_profile_models,
                "files": mod_rels,
            }
    for name in window.artifacts:
        hits = sorted((snapshot / TRACE_DIR).rglob(name))
        for h in hits:
            facility = "model" if name.endswith(".mod") else "photo"
            files.append(
                mf.file_entry(snapshot, _rel(snapshot, h), "artifact", facility)
            )
    log = snapshot / "engine.log"
    if log.is_file():
        files.append(mf.file_entry(snapshot, "engine.log", "engine_log", "log"))
    found_artifacts = {pathlib.PurePosixPath(f.path).name for f in files}
    missing_artifacts = [
        a for a in window.artifacts if a not in found_artifacts
    ]
    wanted = list(window.keep) if window.keep else list(window.models)
    missing_set: set[int] = set()
    incomplete_set: set[int] = set()
    for star_id in range(1, target.nstars + 1):
        present = set(summary.models(star_id))
        star_nvar = (
            len(summary.names[star_id].variables)
            if star_id in summary.names
            else 0
        )
        for m in wanted:
            if m not in present:
                missing_set.add(m)
                continue
            first = next(
                (
                    c
                    for c in summary.calls
                    if c.star == star_id and c.model == m
                ),
                None,
            )
            if first is None:
                continue
            expected_zones = (
                jacobian_spec_zones(window.jacobian_zones, first.nz)
                if window.jacobian_zones
                else None
            )
            if not first.has_zones() or (
                expected_zones
                and not first.complete_jacobian_iterations(
                    star_nvar, expected_zones
                )
            ):
                incomplete_set.add(m)
    missing = sorted(missing_set)
    incomplete = sorted(incomplete_set)
    snapshot_s = str(snapshot)
    request: dict[str, Any] = {
        "window": window.label,
        "first_model": window.first,
        "last_model": window.last,
        "keep": list(window.keep),
        "occurrence": window.occurrence,
        "every_call": window.every_call,
        "jacobian_zones": window.jacobian_zones,
        "jacobian_iterations": window.jacobian_iterations,
        "artifacts": list(window.artifacts),
        "status": window.status,
        "raw_stepdump_sha256": raw_digest,
        "raw_stepdump_bytes": raw_size,
        "missing_models": missing,
        "incomplete_models": incomplete,
        "missing_artifacts": missing_artifacts,
        "env": {k: v.replace(snapshot_s, "<snapshot>") for k, v in env.items()},
    }
    if window.until_termination:
        request["until_termination"] = True
    start_file: str | None = None
    start_model_path: pathlib.Path | None = None
    case_dir: pathlib.Path | None = None
    if mesa_dir is not None:
        skip_opt = not target.full_stages
        case_dir = (
            pathlib.Path(mesa_dir) / target.suite / "test_suite" / target.case
        )
        start_file = resolve_start_model_file(
            case_dir,
            target.part_inlist,
            skip_optional=skip_opt,
        )
        if start_file is not None:
            cand_start = case_dir / pathlib.PurePosixPath(start_file).name
            if cand_start.is_file():
                start_model_path = cand_start
    derived_rotation, rot_detail = derive_rotation(
        snapshot,
        summary,
        histories,
        wanted,
        start_model_path=start_model_path,
    )
    if derived_rotation is None:
        raise ValueError(
            f"recipe rotation={target.rotation}, cannot tell from capture: "
            f"{rot_detail}"
        )
    if derived_rotation != target.rotation:
        raise ValueError(
            f"recipe rotation={target.rotation} disagrees with derived "
            f"rotation={derived_rotation}: {rot_detail}"
        )
    case: dict[str, Any] = {
        "suite": target.suite,
        "case": target.case,
        "target": target.name,
        "part": target.part,
        "part_inlist": target.part_inlist,
        "skip_optional": not target.full_stages,
        "op_split_burn": target.op_split_burn,
        "rotation": derived_rotation,
    }
    if target.single_stage:
        case["single_stage"] = True
    if case_dir is not None:
        skip_opt = not target.full_stages
        case["part_first_model"] = part_first_model(
            case_dir,
            target.part_inlist,
            skip_optional=skip_opt,
        )
        case["start_model_source"] = (
            "shipped" if (target.single_stage or skip_opt) else "generated"
        )
        if start_file is not None:
            case["start_model_file"] = start_file
    step_start: dict[str, Any] | None = None
    step_start_missing: str | None = None
    if (
        mesa_dir is not None
        and case.get("part_first_model") == window.first
        and isinstance(case.get("start_model_file"), str)
    ):
        start_name = pathlib.PurePosixPath(case["start_model_file"]).name
        src_path: pathlib.Path | None = None
        if case.get("start_model_source") == "shipped":
            cand = (
                pathlib.Path(mesa_dir)
                / target.suite
                / "test_suite"
                / target.case
                / start_name
            )
            if not cand.is_file():
                raise FileNotFoundError(
                    f"{cand}: shipped start model not found for step_start"
                )
            src_path = cand
        else:
            hits = sorted((snapshot / TRACE_DIR).rglob(start_name))
            if not hits:
                step_start_missing = (
                    f"non-shipped start model {start_name!r} not found "
                    f"under {TRACE_DIR}/"
                )
            elif len(hits) > 1:
                cands = ", ".join(_rel(snapshot, h) for h in hits)
                step_start_missing = (
                    f"multiple candidate start models for {start_name!r} "
                    f"under {TRACE_DIR}/: {cands}"
                )
            else:
                src_path = hits[0]
        if src_path is not None:
            rel = f"step_start/{start_name}"
            dst_path = snapshot / rel
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)
            files.append(mf.file_entry(snapshot, rel, "start_model", "model"))
            step_start = {
                "state_point": "step_start",
                "model": case["part_first_model"],
                "path": rel,
                "source_file": case["start_model_file"],
            }
    mv_non_matching: list[str] = []
    mv_start: dict[str, Any] | None = None
    if start_model_path is not None and start_file is not None:
        s_ver = read_mod_version_number(start_model_path)
        s_ok = is_expected_mod_version(s_ver)
        mv_start = {
            "file": start_file,
            "version_number": s_ver or "",
            "matches_expected": s_ok,
        }
        if not s_ok:
            mv_non_matching.append(f"start:{start_file} ({s_ver or 'missing'})")
    mv_end: list[dict[str, Any]] = []
    for f in files:
        if (
            f.role == "artifact"
            and f.facility == "model"
            and f.path.endswith(".mod")
        ):
            e_ver = read_mod_version_number(snapshot / f.path)
            e_ok = is_expected_mod_version(e_ver)
            mv_end.append(
                {
                    "file": f.path,
                    "version_number": e_ver or "",
                    "matches_expected": e_ok,
                }
            )
            if not e_ok:
                mv_non_matching.append(f"end:{f.path} ({e_ver or 'missing'})")
    model_versions: dict[str, Any] | None = None
    if mv_start is not None or mv_end:
        model_versions = {
            "expected": EXPECTED_MOD_VERSION,
            "non_matching": mv_non_matching,
        }
        if mv_start is not None:
            model_versions["start"] = mv_start
        if mv_end:
            model_versions["end"] = mv_end
    doc = mf.build_manifest(
        created_at=created_at,
        engine=engine,
        case=case,
        request=request,
        summary=summary,
        files=files,
        ages_yr=ages,
        ages_by_star=ages_by_star or None,
        gaps=window_gaps(target, window),
        seconds_per_year=SECONDS_PER_YEAR,
        stepdump_path=STEPDUMP,
        op_split_burn=target.op_split_burn,
        step_start=step_start,
        step_start_missing=step_start_missing,
        step_end=step_end,
        model_sidecars=model_sidecars,
        model_versions=model_versions,
    )
    (snapshot / mf.MANIFEST_NAME).write_text(mf.dumps(doc), encoding="utf-8")
    problems = mf.verify(snapshot)
    return Outcome(snapshot, None, missing, incomplete, problems)


def summarize(summary: DumpSummary) -> str:
    """One-line description of a dump scan."""
    models = summary.models(1)
    span = f"{models[0]}-{models[-1]}" if models else "none"
    return f"{len(summary.calls)} solver calls, models {span}"


def execute(
    run: Run,
    *,
    engine: Mapping[str, Any],
    threads: int | None = None,
    niceness: int = 0,
    keep_raw: bool = False,
) -> Outcome:
    """Runs the frozen engine for one window and assembles the snapshot.

    Args:
        run: The planned run.
        engine: ``[engine]`` table for the manifest.
        threads: When set, ``OMP_NUM_THREADS`` and ``RAYON_NUM_THREADS``.
        niceness: Added to the engine process's nice value.
        keep_raw: Keep ``stepdump.raw.txt`` after filtering.

    Returns:
        The outcome.

    Raises:
        FileExistsError: If the snapshot directory exists and is not empty.
        ValueError: If ``engine["commit"]`` is missing or blank.
    """
    if not str(engine.get("commit", "")).strip():
        raise ValueError(
            "engine.commit must be a non-empty string "
            "(pass --engine-commit or set SPYRES_LAB_ENGINE_COMMIT)"
        )
    sdir = run.snapshot_dir
    if sdir.exists() and any(sdir.iterdir()):
        raise FileExistsError(f"{sdir} exists and is not empty")
    sdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(run.env)
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
        env["RAYON_NUM_THREADS"] = str(threads)
    created_at = utc_now()
    mesa_dir = _argv_mesa_dir(run.argv)
    if not run.window.profiles:
        hist_stage_dir: pathlib.Path | None = None
        argv = run.argv
        try:
            if run.window.history_columns:
                if mesa_dir is None:
                    raise ValueError(
                        "window.history_columns requires --mesa-dir to stage "
                        "a copy of the case"
                    )
                hist_stage_dir = pathlib.Path(
                    tempfile.mkdtemp(prefix="spyres-history-stage-")
                )
                _stage_history_mesa_dir(
                    mesa_dir, run.target, run.window, hist_stage_dir
                )
                argv = _argv_replace_flag(
                    run.argv, "--mesa-dir", str(hist_stage_dir)
                )
            with (sdir / "engine.log").open("w", encoding="utf-8") as log:
                proc = subprocess.run(
                    list(argv),
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                    preexec_fn=(lambda: os.nice(niceness))
                    if niceness
                    else None,
                )
        finally:
            if hist_stage_dir is not None:
                shutil.rmtree(hist_stage_dir)
        raw = sdir / STEPDUMP_RAW
        if not raw.is_file():
            return Outcome(
                sdir, proc.returncode, list(run.window.models), [], []
            )
        outcome = assemble(
            sdir,
            run.target,
            run.window,
            engine=engine,
            env=run.env,
            created_at=created_at,
            mesa_dir=mesa_dir,
        )
        if not keep_raw:
            raw.unlink()
        return dataclasses.replace(outcome, returncode=proc.returncode)

    if mesa_dir is None:
        raise ValueError(
            "window.profiles requires --mesa-dir to stage a copy of the case"
        )
    base_dir = pathlib.Path(tempfile.mkdtemp(prefix="spyres-profile-base-"))
    base_mesa_dir: pathlib.Path | None = None
    stage_dir = pathlib.Path(tempfile.mkdtemp(prefix="spyres-profile-stage-"))
    try:
        base_trace = base_dir / TRACE_DIR
        base_dump = base_dir / STEPDUMP_RAW
        base_argv = _argv_replace_flag(run.argv, "--out", str(base_trace))
        if run.window.history_columns:
            base_mesa_dir = pathlib.Path(
                tempfile.mkdtemp(prefix="spyres-profile-base-mesa-")
            )
            _stage_history_mesa_dir(
                mesa_dir, run.target, run.window, base_mesa_dir
            )
            base_argv = _argv_replace_flag(
                base_argv, "--mesa-dir", str(base_mesa_dir)
            )
        base_env = dict(env)
        base_env["SPYRES_STEPDUMP"] = str(base_dump)
        with (base_dir / "engine.log").open("w", encoding="utf-8") as blog:
            base_proc = subprocess.run(
                list(base_argv),
                env=base_env,
                stdout=blog,
                stderr=subprocess.STDOUT,
                check=False,
                preexec_fn=(lambda: os.nice(niceness)) if niceness else None,
            )
        if base_proc.returncode != 0:
            tail = _log_tail(base_dir / "engine.log")
            detail = f"\n{tail}" if tail else ""
            raise ValueError(
                f"baseline un-profiled run exited "
                f"{base_proc.returncode}{detail}"
            )
        _stage_profile_mesa_dir(mesa_dir, run.target, run.window, stage_dir)
        staged_argv = _argv_replace_flag(run.argv, "--mesa-dir", str(stage_dir))
        if "--write-profiles" not in staged_argv:
            staged_argv = (*staged_argv, "--write-profiles")
        with (sdir / "engine.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                list(staged_argv),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                preexec_fn=(lambda: os.nice(niceness)) if niceness else None,
            )
        if proc.returncode != 0:
            tail = _log_tail(sdir / "engine.log")
            detail = f"\n{tail}" if tail else ""
            raise ValueError(f"profile run exited {proc.returncode}{detail}")
        raw = sdir / STEPDUMP_RAW
        if not raw.is_file():
            return Outcome(
                sdir, proc.returncode, list(run.window.models), [], []
            )
        try:
            h_sha, b_sha = _history_sha256_summary(base_trace, sdir / TRACE_DIR)
        except ValueError as exc:
            tail = _log_tail(sdir / "engine.log")
            if tail:
                raise ValueError(f"{exc}\n{tail}") from exc
            raise
        outcome = assemble(
            sdir,
            run.target,
            run.window,
            engine=engine,
            env=run.env,
            created_at=created_at,
            mesa_dir=mesa_dir,
            profiles_info={
                "history_sha256": h_sha,
                "baseline_history_sha256": b_sha,
            },
        )
        if not keep_raw:
            raw.unlink()
        return dataclasses.replace(outcome, returncode=proc.returncode)
    finally:
        shutil.rmtree(stage_dir)
        if base_mesa_dir is not None:
            shutil.rmtree(base_mesa_dir)
        shutil.rmtree(base_dir)
