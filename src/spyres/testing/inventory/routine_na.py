# SPDX-License-Identifier: GPL-3.0-or-later
"""Upstream routines declared not applicable to a Rust port (`#611`).

``benchmarks/dashboard/port_status_na.toml`` lists upstream routines that have
no counterpart by design, such as Fortran memory management, module-global
callback adapters, debug helpers, empty stubs, and ``pgstar`` plotting. Each
``[[na]]`` entry carries ``upstream_path``, ``routine``, ``category`` and
``reason``, and may carry ``parent``, ``first`` and ``last`` to pin the
inventory row. Unnamed Fortran 77 ``program``/``blockdata`` entries may use
``routine = ""`` when pinned by both ``first`` and ``last``. The routine table
reports these routines as their own level. They are never counted as mapped and
never removed from the denominators.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import tomllib
from collections.abc import Sequence
from typing import Any

from spyres.testing.inventory import routine_gate

NA_RELPATH = "benchmarks/dashboard/port_status_na.toml"


@dataclasses.dataclass(frozen=True)
class NotApplicable:
    """One routine declared not applicable to the Rust port.

    Attributes:
        upstream_path: Manifest path of the upstream file.
        routine: Fortran routine name.
        category: Reason category, for example ``fortran_mem`` or ``stub``.
        reason: Free-text justification.
        parent: Enclosing routine name, empty for a top-level routine.
        first: First line of the routine in the inventory, or ``None``.
        last: Last line of the routine in the inventory, or ``None``.
    """

    upstream_path: str
    routine: str
    category: str
    reason: str
    parent: str = ""
    first: int | None = None
    last: int | None = None

    def key(self) -> str:
        """Return the ``name`` or ``parent::name`` key of the routine."""
        return f"{self.parent}::{self.routine}" if self.parent else self.routine


def load_na_file(path: pathlib.Path) -> list[NotApplicable]:
    """Parse a single ``port_status_na`` TOML file (monolith or fragment)."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    out: list[NotApplicable] = []
    for item in raw.get("na", []):
        for field in ("upstream_path", "category", "reason"):
            if not item.get(field):
                raise ValueError(f"{path.name}: entry lacks {field!r}: {item}")
        if "routine" not in item or not isinstance(item["routine"], str):
            raise ValueError(f"{path.name}: entry lacks 'routine': {item}")
        if not item["routine"] and ("first" not in item or "last" not in item):
            raise ValueError(
                f"{path.name}: unnamed 'routine' requires 'first' and "
                f"'last': {item}"
            )
        out.append(
            NotApplicable(
                upstream_path=str(item["upstream_path"]),
                routine=str(item["routine"]),
                category=str(item["category"]),
                reason=str(item["reason"]),
                parent=str(item.get("parent", "")),
                first=int(item["first"]) if "first" in item else None,
                last=int(item["last"]) if "last" in item else None,
            )
        )
    return out


def _load_na_fragment_dir(frag_dir: pathlib.Path) -> list[NotApplicable]:
    from spyres.testing.inventory import _toml_fragments

    out: list[NotApplicable] = []
    seen: set[tuple[str, str, str, int | None, int | None]] = set()
    for frag_path in _toml_fragments.iter_fragment_toml_files(frag_dir):
        for entry in load_na_file(frag_path):
            key = (
                entry.upstream_path,
                entry.routine,
                entry.parent,
                entry.first,
                entry.last,
            )
            if key in seen:
                raise ValueError(
                    f"{frag_path}: duplicate N/A entry {entry.upstream_path}::"
                    f"{entry.key()}"
                )
            seen.add(key)
            out.append(entry)
    out.sort(
        key=lambda e: (
            e.upstream_path,
            e.first if e.first is not None else 0,
            e.parent,
            e.routine,
        )
    )
    return out


def load_na_from_repo(repo_root: pathlib.Path) -> list[NotApplicable]:
    """Load repository N/A declarations (fragments first, file fallback)."""
    return load_na(repo_root / NA_RELPATH)


def load_na(path: pathlib.Path) -> list[NotApplicable]:
    """Load the N/A declarations (empty when neither dir nor file exists).

    Raises:
        ValueError: If an entry lacks a required field.
    """
    from spyres.testing.inventory import _toml_fragments

    return _toml_fragments.load_registry_source(
        path,
        "port_status_na.toml",
        require_metadata=False,
        parse_dir=_load_na_fragment_dir,
        parse_file=load_na_file,
        missing_default=list,
    )


def render_na_lines(entry: NotApplicable) -> list[str]:
    """Render one ``[[na]]`` declaration into canonical TOML lines."""
    up = json.dumps(entry.upstream_path, ensure_ascii=False)
    rt = json.dumps(entry.routine, ensure_ascii=False)
    pa = json.dumps(entry.parent, ensure_ascii=False)
    cat = json.dumps(entry.category, ensure_ascii=False)
    rsn = json.dumps(entry.reason, ensure_ascii=False)
    lines = [
        "[[na]]",
        f"upstream_path = {up}",
        f"routine = {rt}",
        f"parent = {pa}",
    ]
    if entry.first is not None:
        lines.append(f"first = {entry.first}")
    if entry.last is not None:
        lines.append(f"last = {entry.last}")
    lines.extend(
        [
            f"category = {cat}",
            f"reason = {rsn}",
            "",
        ]
    )
    return lines


def dump_na(
    entries: Sequence[NotApplicable],
    *,
    header_lines: Sequence[str] | None = None,
) -> str:
    """Serialize N/A entries deterministically sorted by upstream location."""
    head = (
        list(header_lines)
        if header_lines is not None
        else [
            "# SPDX-License-Identifier: GPL-3.0-or-later",
            "# Verified not-applicable upstream routines across audited "
            "core-engine partial files (#610).",
            "# Every entry's (upstream_path, routine, parent, first, last) "
            "matches benchmarks/dashboard/routine_inventory.json.",
            "",
        ]
    )
    ordered = sorted(
        entries,
        key=lambda e: (
            e.upstream_path,
            e.first if e.first is not None else 0,
            e.parent,
            e.routine,
        ),
    )
    lines = list(head)
    for entry in ordered:
        lines.extend(render_na_lines(entry))
    return "\n".join(lines)


def na_row_ids(
    entries: list[NotApplicable], path: str, routines: list[list[Any]]
) -> set[int]:
    """Return ``id()`` of the inventory rows of ``path`` declared N/A."""
    out: set[int] = set()
    for na in entries:
        if na.upstream_path == path:
            rows = routine_gate.na_rows(na, routines)
            if len(rows) == 1:
                out.add(id(rows[0]))
    return out
