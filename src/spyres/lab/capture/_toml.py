# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic TOML writer for capture manifests (``#2219``).

The standard library reads TOML but does not write it. This writer emits the
subset a ``spyres-capture/1`` manifest uses: scalars, arrays of scalars,
tables and arrays of tables, in insertion order, with floats written as
``repr`` writes them (shortest round-trip digits) so that every value reads
back bit for bit.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

type TomlScalar = str | int | float | bool
type TomlValue = (
    TomlScalar | Sequence[TomlScalar] | Mapping[str, TomlValue] | TomlTables
)
type TomlTables = Sequence[Mapping[str, TomlValue]]

_BARE = re.compile(r"^[A-Za-z0-9_-]+$")


def _key(k: str) -> str:
    return k if _BARE.match(k) else _qstr(k)


def _qstr(s: str) -> str:
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04X}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _scalar(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError("non-finite float in TOML output")
        text = repr(v)
        # TOML needs a digit after the point and before an exponent.
        if "e" in text and "." not in text.split("e")[0]:
            mant, exp = text.split("e")
            text = f"{mant}.0e{exp}"
        return text
    if isinstance(v, str):
        return _qstr(v)
    raise TypeError(f"unsupported TOML scalar {type(v)!r}")


def _is_table(v: object) -> bool:
    return isinstance(v, Mapping)


def _is_table_array(v: object) -> bool:
    return (
        isinstance(v, Sequence)
        and not isinstance(v, str)
        and len(v) > 0
        and all(isinstance(x, Mapping) for x in v)
    )


def _array(v: Sequence[object]) -> str:
    items = [_scalar(x) for x in v]
    one = "[" + ", ".join(items) + "]"
    if len(one) <= 76:
        return one
    return "[\n" + "".join(f"  {x},\n" for x in items) + "]"


def dumps(doc: Mapping[str, TomlValue], header: str = "") -> str:
    """Serialize a nested mapping as deterministic TOML.

    Within each table, scalars and arrays come first, then sub-tables, then
    arrays of tables, each group in insertion order.

    Args:
        doc: The document.
        header: Optional comment placed at the top, one ``#`` per line.

    Returns:
        TOML text ending in a newline.

    Raises:
        TypeError: For a value of an unsupported type.
        ValueError: For a non-finite float.
    """
    out: list[str] = [f"# {ln}".rstrip() for ln in header.splitlines()]

    def emit(path: list[str], table: Mapping[str, object], aot: bool) -> None:
        leaves = [
            (k, v)
            for k, v in table.items()
            if not _is_table(v) and not _is_table_array(v)
        ]
        subs = [(k, v) for k, v in table.items() if _is_table(v)]
        arrays = [(k, v) for k, v in table.items() if _is_table_array(v)]
        if path:
            name = ".".join(_key(p) for p in path)
            if aot:
                out.extend(["", f"[[{name}]]"])
            elif leaves or not (subs or arrays):
                out.extend(["", f"[{name}]"])
        for k, v in leaves:
            if isinstance(v, Sequence) and not isinstance(v, str):
                out.append(f"{_key(k)} = {_array(v)}")
            else:
                out.append(f"{_key(k)} = {_scalar(v)}")
        for k, v in subs:
            assert isinstance(v, Mapping)
            emit([*path, k], v, False)
        for k, v in arrays:
            assert isinstance(v, Sequence)
            for item in v:
                assert isinstance(item, Mapping)
                emit([*path, k], item, True)

    emit([], doc, False)
    return "\n".join(out).lstrip("\n") + "\n"
