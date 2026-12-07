# SPDX-License-Identifier: GPL-3.0-or-later
"""Upstream test inputs replaced by models regenerated with MESA ``26.4.1``.

A few upstream test cases ship a saved model (``standard_*.mod``) that was
written by an older MESA. With ``MESA_SKIP_OPTIONAL`` set, ``./rn`` copies it
over the stage input and runs only the final stage from it. When MESA
``26.4.1`` itself cannot complete that stage from the shipped model, the
case's reference is the final stage of a full-chain MESA ``26.4.1`` run, and
the test starts that stage from the model the chain wrote instead
(``#866``). The case manifest declares each replacement in a
``[[cases.regenerated_inputs]]`` table: the case file it replaces, the
committed regenerated model, its SHA-256, and the issue recording why.

:func:`stage_case_dir` builds a copy of the upstream case directory with the
declared files replaced, under a directory named ``mesa_test_inputs`` so the
Rust tracer treats it as read-only input and stages its own writable copy
(``crates/spyres-star/src/case_staging.rs``). The copy is keyed by the
contents of every input, so concurrent runs share it safely and a changed
input builds a new one. A missing file, a SHA-256 mismatch, or a target the
case does not ship is an error, never a silent fallback (``#147``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import pathlib
import re
import shutil
import tempfile
from typing import Any

__all__ = [
    "RegeneratedInput",
    "parse_regenerated_inputs",
    "stage_case_dir",
]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ISSUE_RE = re.compile(r"^#[1-9][0-9]*$")
_CACHE_DIRNAME = "spyres-regenerated-inputs"
_MARKER = ".regenerated_inputs"
_KEYS = ("file", "path", "sha256", "issue")


@dataclasses.dataclass(frozen=True)
class RegeneratedInput:
    """One upstream case file replaced by a regenerated MESA model.

    Attributes:
        file: Name of the file in the upstream case directory that is
            replaced (for example ``"standard_after_si_burn.mod"``).
        path: Repository-relative path of the committed regenerated model.
        sha256: Lower-case hexadecimal SHA-256 of the regenerated model.
        issue: ``#<number>`` issue recording why the shipped file is not
            used.
    """

    file: str
    path: str
    sha256: str
    issue: str


def parse_regenerated_inputs(
    raw: Any, ctx: str
) -> tuple[RegeneratedInput, ...]:
    """Validate the ``[[cases.regenerated_inputs]]`` tables of one case.

    Args:
        raw: Parsed TOML value (a list of tables), or ``None``.
        ctx: ``suite/case`` label for error messages.

    Returns:
        The validated replacements in manifest order (empty for ``None``).

    Raises:
        ValueError: On a missing key, a file name with a directory part, a
            malformed SHA-256 or issue, or a file replaced twice.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"{ctx}: regenerated_inputs must be a list of tables")
    out: list[RegeneratedInput] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"{ctx}: regenerated_inputs entries are tables")
        vals = {k: str(item.get(k, "")).strip() for k in _KEYS}
        for key, val in vals.items():
            if not val:
                raise ValueError(f"{ctx}: regenerated_inputs.{key} is required")
        if pathlib.PurePath(vals["file"]).name != vals["file"]:
            raise ValueError(
                f"{ctx}: regenerated_inputs.file {vals['file']!r} must be a "
                "file name in the case directory"
            )
        if not _SHA256_RE.match(vals["sha256"]):
            raise ValueError(
                f"{ctx}: regenerated_inputs.sha256 must be 64 lower-case "
                "hexadecimal digits"
            )
        if not _ISSUE_RE.match(vals["issue"]):
            raise ValueError(
                f"{ctx}: regenerated_inputs.issue {vals['issue']!r} must be "
                "'#N'"
            )
        if vals["file"] in seen:
            raise ValueError(f"{ctx}: {vals['file']!r} is replaced twice")
        seen.add(vals["file"])
        out.append(RegeneratedInput(**vals))
    return tuple(out)


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_digest(case_dir: pathlib.Path) -> str:
    h = hashlib.sha256()
    for p in sorted(case_dir.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(case_dir).as_posix().encode())
            h.update(b"\0")
            h.update(_sha256(p).encode())
            h.update(b"\n")
    return h.hexdigest()


def stage_case_dir(
    suite: str,
    case_dir: pathlib.Path,
    replacements: tuple[RegeneratedInput, ...],
    repo_root: pathlib.Path,
    cache_root: pathlib.Path | None = None,
) -> pathlib.Path:
    """Return a case directory with the declared files replaced.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case_dir: Upstream case directory from the test-inputs bundle.
        replacements: Validated replacements of the case (may be empty).
        repo_root: Repository root that ``RegeneratedInput.path`` is
            relative to.
        cache_root: Directory holding the staged copies (default:
            ``<system temp>/spyres-regenerated-inputs``).

    Returns:
        ``case_dir`` itself when there is nothing to replace, otherwise
        ``<cache_root>/<digest>/mesa_test_inputs/<suite>/test_suite/<case>``
        holding the upstream files with the replacements in place.

    Raises:
        FileNotFoundError: If a regenerated model is missing, or the case
            does not ship the file it replaces.
        ValueError: If a regenerated model's SHA-256 differs from the
            manifest.
    """
    if not replacements:
        return case_dir
    sources: list[tuple[RegeneratedInput, pathlib.Path]] = []
    for rep in replacements:
        target = case_dir / rep.file
        if not target.is_file():
            raise FileNotFoundError(
                f"{suite}/{case_dir.name}: regenerated input replaces "
                f"{rep.file!r}, which the case does not ship ({target})"
            )
        src = repo_root / rep.path
        if not src.is_file():
            raise FileNotFoundError(
                f"{suite}/{case_dir.name}: regenerated model {rep.path} for "
                f"{rep.file!r} is missing ({rep.issue})"
            )
        got = _sha256(src)
        if got != rep.sha256:
            raise ValueError(
                f"{suite}/{case_dir.name}: regenerated model {rep.path} has "
                f"SHA-256 {got}, manifest says {rep.sha256}"
            )
        sources.append((rep, src))

    key = hashlib.sha256()
    key.update(f"{suite}/{case_dir.name}\n{_tree_digest(case_dir)}\n".encode())
    for rep, _ in sources:
        key.update(f"{rep.file}={rep.sha256}\n".encode())
    root = cache_root or pathlib.Path(tempfile.gettempdir()) / _CACHE_DIRNAME
    base = root / key.hexdigest()[:16]
    staged = base / "mesa_test_inputs" / suite / "test_suite" / case_dir.name
    if (staged / _MARKER).is_file():
        return staged

    root.mkdir(parents=True, exist_ok=True)
    work = pathlib.Path(tempfile.mkdtemp(prefix="build-", dir=root))
    try:
        dest = work / "mesa_test_inputs" / suite / "test_suite" / case_dir.name
        shutil.copytree(case_dir, dest)
        for rep, src in sources:
            shutil.copyfile(src, dest / rep.file)
        (dest / _MARKER).write_text(
            "".join(f"{r.file} {r.sha256} {r.issue}\n" for r, _ in sources),
            encoding="utf-8",
        )
        try:
            os.rename(work, base)
        except OSError:
            # Another process built the same copy first; use it.
            if not (staged / _MARKER).is_file():
                raise
    finally:
        if work.exists():
            shutil.rmtree(work)
    return staged
