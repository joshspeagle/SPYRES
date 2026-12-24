# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic TOML writer for lab-generated files (#2213).

The standard library reads TOML but does not write it; this writer emits
the small subset the lab files need, with a fixed key order so that
regenerated files are byte-identical.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

type TomlValue = (
    str | int | float | bool | Sequence[TomlValue] | Mapping[str, TomlValue]
)

_BARE = re.compile(r"^[A-Za-z0-9_-]+$")


def _key(k: str) -> str:
    return k if _BARE.match(k) else _qstr(k)


def _qstr(s: str) -> str:
    esc = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{esc}"'


def _scalar(v: TomlValue) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError("non-finite float in TOML output")
        return repr(v)
    if isinstance(v, str):
        return _qstr(v)
    if isinstance(v, Sequence):
        if not v:
            return "[]"
        items = [_scalar(x) for x in v]
        one = "[" + ", ".join(items) + "]"
        if len(one) <= 72:
            return one
        return "[\n" + "".join(f"  {x},\n" for x in items) + "]"
    if isinstance(v, Mapping):
        inner = ", ".join(f"{_key(k)} = {_scalar(x)}" for k, x in v.items())
        return "{ " + inner + " }" if inner else "{}"
    raise TypeError(f"unsupported TOML value {type(v)!r}")


def _is_table(v: TomlValue) -> bool:
    return (
        isinstance(v, Mapping)
        and any(isinstance(x, Mapping) for x in v.values())
    ) or (isinstance(v, Mapping) and len(v) > 6)


def dump_toml(doc: Mapping[str, TomlValue], header: str = "") -> str:
    """Serialize a nested mapping as deterministic TOML.

    Scalars and arrays of a table come first, then sub-tables, in insertion
    order. Small leaf dicts become inline tables.

    Args:
        doc: Mapping of TOML values.
        header: Optional comment block placed at the top (lines without
            ``#`` get one).

    Returns:
        TOML text ending in a newline.
    """
    out: list[str] = (
        [f"# {ln}".rstrip() for ln in header.splitlines()] if header else []
    )

    def emit(path: list[str], table: Mapping[str, TomlValue]) -> None:
        leaves = [(k, v) for k, v in table.items() if not _is_table(v)]
        subs = [(k, v) for k, v in table.items() if _is_table(v)]
        if path and (leaves or not subs):
            out.append("")
            out.append("[" + ".".join(_key(p) for p in path) + "]")
        for k, v in leaves:
            out.append(f"{_key(k)} = {_scalar(v)}")
        for k, v in subs:
            assert isinstance(v, Mapping)
            emit([*path, k], v)

    emit([], doc)
    return "\n".join(out).lstrip("\n") + "\n"
