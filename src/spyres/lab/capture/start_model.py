# SPDX-License-Identifier: GPL-3.0-or-later
"""Authoritative MESA-side ``part_first_model`` resolver (``#2222``).

Determines the first model number that a solver stage evolves directly from
the upstream test-case directory (``rn`` copy mappings, ``&star_job`` controls
following ``read_extra_star_job_inlist``, and the loaded ``.mod`` header),
never from a capture request's ``first_model`` window bound.
"""

from __future__ import annotations

import pathlib
import re

_BOOL_TRUE = {".true.", "t", "true"}
_BOOL_FALSE = {".false.", "f", "false"}
_KV_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\(\s*(\d+)\s*\))?\s*=\s*(.+?)\s*$"
)
_MOD_MODEL_RE = re.compile(r"^\s*model_number\s+(\d+)\s*$")
_SKIP_NEG_RE = re.compile(r"!\s*-n|-z")
_CP_RE = re.compile(
    r"^cp(?:\s+-[A-Za-z]+)*\s+(['\"]?)(\S+?)\1\s+(['\"]?)(\S+?)\3$"
)


def _strip_comment(line: str) -> str:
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


def _unquote(val: str) -> str:
    s = val.strip().rstrip(",").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    return s


def _parse_bool(val: str, key: str, path: pathlib.Path) -> bool:
    low = _unquote(val).lower()
    if low in _BOOL_TRUE:
        return True
    if low in _BOOL_FALSE:
        return False
    raise ValueError(f"{path}: invalid boolean for {key!r}: {val!r}")


def _parse_star_job_raw(
    path: pathlib.Path,
) -> tuple[dict[str, str], dict[int, bool], dict[int, str]]:
    """Extracts scalar assignments and extra-inlist links from ``&star_job``."""
    scalars: dict[str, str] = {}
    read_extra: dict[int, bool] = {}
    extra_name: dict[int, str] = {}
    in_star_job = False
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = _strip_comment(raw).strip()
        if not line:
            continue
        low = line.lower()
        if not in_star_job:
            if low == "&star_job" or low.startswith("&star_job "):
                in_star_job = True
            continue
        if low == "/" or low.startswith("/"):
            in_star_job = False
            continue
        m = _KV_RE.match(line)
        if not m:
            continue
        key = m.group(1).lower()
        idx_s = m.group(2)
        val = m.group(3)
        if key == "read_extra_star_job_inlist" and idx_s is not None:
            read_extra[int(idx_s)] = _parse_bool(val, key, path)
        elif key == "extra_star_job_inlist_name" and idx_s is not None:
            extra_name[int(idx_s)] = _unquote(val)
        elif idx_s is None:
            scalars[key] = val
    return scalars, read_extra, extra_name


def _collect_star_job(
    case_dir: pathlib.Path,
    inlist_name: str,
    seen: set[pathlib.Path],
) -> dict[str, str]:
    """Reads ``&star_job`` following ``read_extra_star_job_inlist`` in order."""
    path = (case_dir / inlist_name).resolve()
    if path in seen:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"{path}: star_job inlist not found")
    seen.add(path)
    scalars, read_extra, extra_name = _parse_star_job_raw(path)
    merged: dict[str, str] = dict(scalars)
    for idx in sorted(read_extra):
        if read_extra[idx] and idx in extra_name:
            merged.update(_collect_star_job(case_dir, extra_name[idx], seen))
    return merged


def _rn_copy_map(
    rn_path: pathlib.Path,
    part_inlist: str,
    *,
    skip_optional: bool,
) -> dict[str, str]:
    """Collects active ``cp <src> <dst>`` mappings prior to ``part_inlist``."""
    if not rn_path.is_file():
        return {}
    cp_map: dict[str, str] = {}
    stack: list[str] = []
    for raw in rn_path.read_text(
        encoding="utf-8", errors="replace"
    ).splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("if ") or s.startswith("if["):
            if "MESA_SKIP_OPTIONAL" not in s:
                raise ValueError(f"{rn_path}: unsupported if line in rn: {s!r}")
            stack.append("skip_else" if _SKIP_NEG_RE.search(s) else "skip_then")
            continue
        if s.startswith("elif ") or s.startswith("elif["):
            raise ValueError(f"{rn_path}: unsupported elif line in rn: {s!r}")
        if s == "else" and stack:
            top = stack[-1]
            if top == "skip_then":
                stack[-1] = "skip_else"
            elif top == "skip_else":
                stack[-1] = "skip_then"
            continue
        if s == "fi" and stack:
            stack.pop()
            continue

        active = True
        for state in stack:
            if state == "skip_then" and not skip_optional:
                active = False
                break
            if state == "skip_else" and skip_optional:
                active = False
                break
        if not active:
            continue

        if s.startswith("do_one "):
            toks = s.split()
            if len(toks) >= 2 and toks[1] == part_inlist:
                break
            continue

        m = _CP_RE.match(s)
        if m:
            src = pathlib.PurePosixPath(m.group(2)).name
            dst = pathlib.PurePosixPath(m.group(4)).name
            cp_map[dst] = src
    return cp_map


EXPECTED_MOD_VERSION = "26.4.1"
"""Expected upstream MESA release for saved ``.mod`` headers."""

_MOD_VERSION_RE = re.compile(r"^\s*version_number\s+['\"]?([^'\"\s]+)['\"]?")


def read_mod_model_number(mod_path: pathlib.Path) -> int:
    """Reads ``model_number`` from a MESA saved ``.mod`` header."""
    for raw in mod_path.read_text(
        encoding="utf-8", errors="replace"
    ).splitlines():
        line = _strip_comment(raw).strip()
        if not line:
            continue
        m = _MOD_MODEL_RE.match(line)
        if m:
            return int(m.group(1))
    raise ValueError(f"{mod_path}: no model_number in .mod header")


def read_mod_version_number(mod_path: pathlib.Path) -> str | None:
    """Reads ``version_number`` from a MESA saved ``.mod`` header."""
    for raw in mod_path.read_text(
        encoding="utf-8", errors="replace"
    ).splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("!"):
            continue
        if stripped.startswith("lnd") and "lnT" in stripped:
            break
        m = _MOD_VERSION_RE.match(raw)
        if m:
            return m.group(1).strip()
    return None


def is_expected_mod_version(
    version: str | None,
    expected: str = EXPECTED_MOD_VERSION,
) -> bool:
    """True when ``version`` matches ``expected`` (allowing leading ``r``)."""
    if version is None:
        return False
    return version.removeprefix("r") == expected.removeprefix("r")


def _resolve_mod_path(
    case_dir: pathlib.Path,
    filename: str,
    cp_map: dict[str, str],
) -> pathlib.Path:
    """Resolves a saved model filename through ``rn`` copy mappings."""
    cur = filename
    seen: set[str] = set()
    while cur in cp_map and cur not in seen:
        seen.add(cur)
        mapped = cp_map[cur]
        cand = case_dir / mapped
        if cand.is_file():
            return cand
        cur = mapped
    direct = case_dir / filename
    if direct.is_file():
        return direct
    mapped_last = case_dir / cur
    if mapped_last.is_file():
        return mapped_last
    raise FileNotFoundError(
        f"{case_dir}: saved model {filename!r} (resolved {cur!r}) not found"
    )


def part_first_model(
    case_dir: pathlib.Path,
    part_inlist: str,
    *,
    skip_optional: bool = True,
) -> int:
    """Returns the first model number that ``part_inlist`` itself evolves.

    Follows the MESA test-case setup only (never a capture window bound):

    1. If ``set_initial_model_number = .true.`` -> ``initial_model_number + 1``
       (default ``initial_model_number = 0`` -> ``1``).
    2. Else if ``load_saved_model = .true.`` -> loaded ``.mod``
       ``model_number + 1``.
    3. Else (pre-MS / new model / binary starting from 0) -> ``1``.

    Args:
        case_dir: Test-case directory (``$MESA_DIR/<suite>/test_suite/<case>``).
        part_inlist: Stage header inlist filename.
        skip_optional: Whether ``MESA_SKIP_OPTIONAL`` is active when resolving
            ``rn`` copy mappings.

    Returns:
        1-based first model number evolved by the stage.

    Raises:
        FileNotFoundError: If ``load_saved_model = .true.`` and the model file
            cannot be resolved under ``case_dir``.
        ValueError: If a boolean/integer setting or ``.mod`` header is invalid.
    """
    if not case_dir.is_dir():
        raise FileNotFoundError(f"{case_dir}: test-case directory not found")
    inlist_path = case_dir / part_inlist
    if not inlist_path.is_file():
        raise FileNotFoundError(f"{inlist_path}: part_inlist not found")
    cp_map = _rn_copy_map(
        case_dir / "rn", part_inlist, skip_optional=skip_optional
    )
    sj = _collect_star_job(case_dir, part_inlist, set())
    if "set_initial_model_number" in sj and _parse_bool(
        sj["set_initial_model_number"], "set_initial_model_number", inlist_path
    ):
        init_raw = sj.get("initial_model_number", "0")
        return int(_unquote(init_raw)) + 1
    if "load_saved_model" in sj and _parse_bool(
        sj["load_saved_model"], "load_saved_model", inlist_path
    ):
        mod_name = _unquote(sj.get("load_model_filename", ""))
        if not mod_name:
            raise ValueError(
                f"{inlist_path}: load_saved_model = .true. without "
                "load_model_filename"
            )
        mod_path = _resolve_mod_path(case_dir, mod_name, cp_map)
        return read_mod_model_number(mod_path) + 1
    return 1


def resolve_start_model_file(
    case_dir: pathlib.Path,
    part_inlist: str,
    *,
    skip_optional: bool = True,
) -> str | None:
    """Returns the resolved start ``.mod`` basename for ``part_inlist``.

    Follows ``&star_job`` (including ``read_extra_star_job_inlist``) and
    ``rn`` copy mappings under ``skip_optional``. Returns ``None`` when the
    stage does not set ``load_saved_model = .true.``.

    Args:
        case_dir: Test-case directory (``$MESA_DIR/<suite>/test_suite/<case>``).
        part_inlist: Stage header inlist filename.
        skip_optional: Whether ``MESA_SKIP_OPTIONAL`` is active when resolving
            ``rn`` copy mappings.

    Returns:
        Basename of the resolved ``.mod`` file (e.g.
        ``"standard_after_core_he_burn.mod"``), or ``None`` if not loading a
        saved model.
    """
    if not case_dir.is_dir():
        raise FileNotFoundError(f"{case_dir}: test-case directory not found")
    inlist_path = case_dir / part_inlist
    if not inlist_path.is_file():
        raise FileNotFoundError(f"{inlist_path}: part_inlist not found")
    cp_map = _rn_copy_map(
        case_dir / "rn", part_inlist, skip_optional=skip_optional
    )
    sj = _collect_star_job(case_dir, part_inlist, set())
    if "load_saved_model" in sj and _parse_bool(
        sj["load_saved_model"], "load_saved_model", inlist_path
    ):
        mod_name = _unquote(sj.get("load_model_filename", ""))
        if not mod_name:
            raise ValueError(
                f"{inlist_path}: load_saved_model = .true. without "
                "load_model_filename"
            )
        return _resolve_mod_path(case_dir, mod_name, cp_map).name
    return None
