# SPDX-License-Identifier: GPL-3.0-or-later
"""Upstream extras routines that differ from the template or skeleton.

A MESA test case's `src/run_star_extras.f90` (and, for binaries,
`src/run_binary_extras.f90`) starts from a template and adds case logic. This
module finds the routines that carry such logic, so each attached handler can
be checked to declare every one of them (`#148`).

A routine is *custom* when its normalized body has at least one line that is
neither boilerplate nor in the template's version of the same routine, or
when it lacks a required line of the template's version of the same routine:

- The template is `<suite>/work/src/<file>` with `include` files from
  `<suite>/job` and `star/job` inlined (`standard_run_star_extras.inc`).
- Declaration lines (`use`, `implicit`, `include`, and type declarations
  without an initializer) are ignored.
- A skeleton routine is one the template defines or that at least
  `SKELETON_FRACTION` of the suite's cases define. For a skeleton routine, a
  line counts as boilerplate when at least `SKELETON_FRACTION` of the cases
  that define the routine contain it (the testhub skeleton every test case
  copies: pointer assignments, `star_ptr` calls, `test_suite_startup` and so
  on). Lines of any other routine are never boilerplate, so a helper routine
  shared by a few cases is always custom.
- A line of the template's routine is required when it is not a declaration
  and at least `SKELETON_FRACTION` of the cases that define the routine
  contain it (the same threshold that makes a case line boilerplate). A case
  routine that lacks a required line, such as an astero `set_param` with the
  template's parameter assignments removed, is custom. Template lines that
  the testhub skeleton itself replaces are not required.

Routine headers may carry any prefix Fortran allows (`pure`, `elemental`,
`recursive`, `module`, or a type such as `real(dp)` or `type(t)`). An
`end subroutine` or `end function` with no open routine, or a routine that is
never closed, raises `ValueError` naming the file and line.

Only `include` files from the case's own `src/` directory are inlined into a
case, as `tests.case_extras.load_fortran_source` does. Standard helpers
included from `star/job` (`test_suite_extras.inc`,
`gyre_in_mesa_extras_finish_step.inc`) are therefore not routines of the case;
a routine that calls one is custom because of the call line.
"""

from __future__ import annotations

import collections
import functools
import pathlib
import re

SKELETON_FRACTION = 0.6

EXTRAS_FILES: dict[str, tuple[str, ...]] = {
    "star": ("run_star_extras.f90",),
    "astero": ("run_star_extras.f90",),
    "binary": ("run_binary_extras.f90", "run_star_extras.f90"),
}

_INCLUDE_RE = re.compile(
    r"""^\s*include\s+['"]([^'"]+)['"]\s*$""", re.IGNORECASE | re.MULTILINE
)
# A type spec with an optional, possibly nested, parenthesized kind or length:
# `integer`, `real(dp)`, `character(len=*)`, `type(star_info)`, `real*8`.
_TYPE_SPEC = (
    r"(?:integer|logical|real|complex|character|double ?precision|type|class)"
    r"(?: ?\((?:[^()]|\([^()]*\))*\)| ?\* ?\d+)?"
)
_PREFIX = (
    r"(?:(?:pure|impure|elemental|recursive|non_recursive|module)"
    rf"|{_TYPE_SPEC})"
)
_START_RE = re.compile(rf"^(?:{_PREFIX} )*(subroutine|function) (\w+)")
_END_RE = re.compile(r"^end ?(subroutine|function)\b")
# Lines that declare rather than act: type declarations, `use`, `implicit`
# and `include 'formats'`. A routine that differs only in these is not custom.
_DECL_RE = re.compile(
    r"^(?:use\b|implicit\b|include\b|"
    r"(?:integer|real|logical|character|complex|double precision|type)\b"
    r".*::[^=]*$)"
)


def _key(line: str) -> str:
    """Comparison key of a normalized line: all whitespace removed."""
    return re.sub(r"\s+", "", line)


# One source line: `(file, 1-based line number, raw text)`.
_Located = tuple[str, int, str]


def _normalize(line: str) -> str:
    """Return a lowercased, comment-free, whitespace-collapsed line."""
    masked = re.sub(r"'[^']*'", lambda m: m.group(0).replace("!", "\x00"), line)
    code = masked.split("!")[0].replace("\x00", "!")
    return " ".join(code.lower().split())


def _locate(text: str, source: str) -> list[_Located]:
    return [(source, i, ln) for i, ln in enumerate(text.splitlines(), 1)]


def _inline(
    path: pathlib.Path, dirs: tuple[pathlib.Path, ...]
) -> list[_Located]:
    """Read `path` and inline `include` files found in `dirs` (depth 4).

    Returns:
        Source lines with the file and line number each came from.
    """

    def expand(file: pathlib.Path, depth: int) -> list[_Located]:
        text = file.read_text(encoding="utf-8", errors="replace")
        out: list[_Located] = []
        for loc in _locate(text, str(file)):
            m = _INCLUDE_RE.match(loc[2]) if depth <= 4 else None
            cand = next(
                (
                    d / m.group(1)
                    for d in dirs
                    if m and (d / m.group(1)).is_file()
                ),
                None,
            )
            out.extend(expand(cand, depth + 1) if cand else [loc])
        return out

    return expand(path, 0)


def split_routines(
    text: str | list[_Located], source: str = "<source>"
) -> dict[str, tuple[str, ...]]:
    """Split Fortran source into top-level routines.

    Args:
        text: Fortran source text, or source lines with their file and line
            number.
        source: File name reported in errors when `text` is a string.

    Returns:
        Normalized body lines of each top-level subroutine or function, keyed
        by lowercased name. Routines contained in another routine stay part
        of their host.

    Raises:
        ValueError: An `end subroutine` or `end function` closes no open
            routine, or a routine is never closed. The message names the
            file and line.
    """
    located = _locate(text, source) if isinstance(text, str) else text
    routines: dict[str, tuple[str, ...]] = {}
    name: str | None = None
    opened: _Located = (source, 0, "")
    buf: list[str] = []
    depth = 0
    for loc in located:
        ln = _normalize(loc[2])
        if not ln:
            continue
        start = _START_RE.match(ln)
        if start:
            if name is None:
                name, buf, depth, opened = start.group(2), [ln], 1, loc
                continue
            depth += 1
        end = _END_RE.match(ln)
        if end and name is None:
            raise ValueError(
                f"{loc[0]}:{loc[1]}: `end {end.group(1)}` with no open "
                "subroutine or function"
            )
        if name is not None:
            buf.append(ln)
            if end:
                depth -= 1
                if depth == 0:
                    routines[name] = tuple(buf)
                    name = None
    if name is not None:
        raise ValueError(
            f"{opened[0]}:{opened[1]}: routine `{name}` is never closed by "
            "`end subroutine` or `end function`"
        )
    return routines


def _case_routines(
    case_dir: pathlib.Path, fname: str
) -> dict[str, tuple[str, ...]]:
    path = case_dir / "src" / fname
    if not path.is_file():
        return {}
    return split_routines(_inline(path, (case_dir / "src",)))


@functools.cache
def _template(root: str, suite: str, fname: str) -> dict[str, tuple[str, ...]]:
    base = pathlib.Path(root)
    path = base / suite / "work" / "src" / fname
    dirs = (path.parent, base / suite / "job", base / "star" / "job")
    return split_routines(_inline(path, dirs))


@functools.cache
def _skeleton(
    root: str, suite: str, fname: str
) -> tuple[dict[str, frozenset[str]], dict[str, frozenset[str]]]:
    """Boilerplate and required line keys of the skeleton routines.

    Returns:
        `(boilerplate, required)`, both keyed by routine name. Boilerplate
        covers every skeleton routine; required covers the template's
        routines and holds their non-declaration lines that the skeleton
        keeps.
    """
    template = _template(root, suite, fname)
    suite_dir = pathlib.Path(root) / suite / "test_suite"
    n_files = 0
    defined: collections.Counter[str] = collections.Counter()
    line_counts: dict[str, collections.Counter[str]] = {}
    for case_dir in sorted(p for p in suite_dir.iterdir() if p.is_dir()):
        routines = _case_routines(case_dir, fname)
        if not routines:
            continue
        n_files += 1
        for rname, body in routines.items():
            defined[rname] += 1
            line_counts.setdefault(rname, collections.Counter()).update(
                {_key(ln) for ln in body}
            )
    skeleton = set(template) | {
        r for r, k in defined.items() if k >= SKELETON_FRACTION * n_files
    }
    boiler: dict[str, frozenset[str]] = {}
    required: dict[str, frozenset[str]] = {}
    for rname in skeleton:
        counts = line_counts.get(rname, collections.Counter())
        need = max(3.0, SKELETON_FRACTION * defined[rname])
        common = {ln for ln, k in counts.items() if k >= need}
        lines = {_key(ln) for ln in template.get(rname, ())}
        boiler[rname] = frozenset(lines | common)
        if rname in template:
            required[rname] = frozenset(
                _key(ln)
                for ln in template[rname]
                if not _DECL_RE.match(ln) and _key(ln) in common
            )
    return boiler, required


def _is_custom(
    rname: str,
    body: tuple[str, ...],
    boiler: dict[str, frozenset[str]],
    required: dict[str, frozenset[str]],
) -> bool:
    """Whether a case routine adds a line or lacks a required one."""
    keys = {_key(ln) for ln in body}
    allowed = boiler.get(rname, frozenset())
    added = any(
        _key(ln) not in allowed and not _DECL_RE.match(ln) for ln in body
    )
    return added or not required.get(rname, frozenset()) <= keys


def _reference_root(case_path: pathlib.Path, suite: str) -> pathlib.Path:
    """Return the MESA root that holds the templates and the suite's cases.

    A case inside a MESA tree (`<root>/<suite>/test_suite/<case>`) is judged
    against that tree. A relocated case directory is judged against the
    configured MESA test-input bundle, so moving a case never changes its
    custom routines.
    """
    if len(case_path.parents) > 2:
        root = case_path.parents[2]
        if (root / suite / "work" / "src").is_dir() and case_path.parent == (
            root / suite / "test_suite"
        ):
            return root
    from spyres.testing.harness.runner_paths import resolve_mesa_test_root

    return pathlib.Path(resolve_mesa_test_root(None))


def custom_routines(
    suite: str, case_dir: pathlib.Path | str
) -> dict[str, tuple[str, ...]]:
    """Return the custom routines of a case's upstream extras files.

    Args:
        suite: Suite identifier (`"star"`, `"binary"`, or `"astero"`).
        case_dir: Case directory. Inside a MESA tree
            (`<root>/<suite>/test_suite/<case>`) the templates and skeleton
            come from that `<root>`; otherwise from the configured MESA
            test-input bundle.

    Returns:
        Sorted custom routine names keyed by extras file name, for every
        extras file the case has.
    """
    case_path = pathlib.Path(case_dir)
    root = str(_reference_root(case_path, suite))
    out: dict[str, tuple[str, ...]] = {}
    for fname in EXTRAS_FILES.get(suite, ()):
        routines = _case_routines(case_path, fname)
        if not routines:
            continue
        boiler, required = _skeleton(root, suite, fname)
        names = sorted(
            rname
            for rname, body in routines.items()
            if _is_custom(rname, body, boiler, required)
        )
        out[fname] = tuple(names)
    return out
