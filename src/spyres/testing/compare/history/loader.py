# SPDX-License-Identifier: GPL-3.0-or-later
"""Full-history TSV/MESA loaders and case reference discovery helpers."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from collections.abc import Sequence

import numpy as np

from spyres.data import fetch
from spyres.testing.compare.history import types as _hist_types


def _disambiguate_column_names(raw_names: Sequence[str]) -> tuple[str, ...]:
    """Preserve duplicate column names deterministically as ``name#2``, etc."""
    counts: dict[str, int] = {}
    out: list[str] = []
    for name in raw_names:
        occ = counts.get(name, 0) + 1
        counts[name] = occ
        out.append(name if occ == 1 else f"{name}#{occ}")
    return tuple(out)


def _parse_float_token(token: str) -> float:
    """Parse one float token, falling back to Fortran exponent syntax."""
    try:
        return float(token)
    except ValueError:
        from spyres.testing.compare import reference_output

        return reference_output.parse_fortran_float(token)


def _load_tsv_history_file(fpath: pathlib.Path) -> _hist_types.FullHistoryTable:
    """Load a synthetic ``#``-commented or ``.tsv`` history table losslessly."""
    raw_lines = fpath.read_text(encoding="utf-8").splitlines()
    body = [ln for ln in raw_lines if ln.strip() and not ln.startswith("#")]
    if not body:
        raise ValueError(f"{fpath}: empty TSV history file")
    sep = "\t" if "\t" in body[0] else None
    raw_names = [
        n.strip()
        for n in (body[0].split(sep) if sep is not None else body[0].split())
    ]
    if not raw_names:
        raise ValueError(f"{fpath}: TSV history file has zero columns")
    col_names = _disambiguate_column_names(raw_names)
    rows: list[list[float]] = []
    for ln in body[1:]:
        parts = ln.split(sep) if sep is not None else ln.split()
        if len(parts) != len(col_names):
            raise ValueError(
                f"{fpath}: column count mismatch ({len(parts)} vs "
                f"{len(col_names)})"
            )
        rows.append([_parse_float_token(tok) for tok in parts])
    if not rows:
        col_vecs = tuple(np.empty(0, dtype=np.float64) for _ in col_names)
        return _hist_types.FullHistoryTable(
            header={},
            column_names=col_names,
            column_values=col_vecs,
            num_rows=0,
            mesa_version_number="",
        )
    matrix = np.asarray(rows, dtype=np.float64)
    col_vecs = tuple(
        np.ascontiguousarray(matrix[:, idx], dtype=np.float64)
        for idx in range(len(col_names))
    )
    return _hist_types.FullHistoryTable(
        header={},
        column_names=col_names,
        column_values=col_vecs,
        num_rows=len(rows),
        mesa_version_number="",
    )


def load_full_history_file(
    path: pathlib.Path | str,
) -> _hist_types.FullHistoryTable:
    """Load one 6-line MESA ASCII or synthetic TSV history file losslessly.

    Uses ``_rust.mesa_read_log_file`` for standard 6-line MESA logs and falls
    back to lossless TSV parsing for synthetic ``#``-prefixed or ``.tsv``
    fixtures, without column aliasing or multi-star row scrubbing.

    Args:
        path: Path to a MESA ``history.data``, ``map_history.data``,
            ``binary_history.data``, search track file, or synthetic ``.tsv``.

    Returns:
        ``FullHistoryTable`` with 1D ``float64`` arrays of shape
        ``(n_models,)`` in MESA output units.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file is malformed or lacks column headers.
    """
    fpath = pathlib.Path(path)
    if not fpath.is_file():
        raise FileNotFoundError(f"missing history file: {fpath}")
    with fpath.open(encoding="utf-8") as fh:
        first_line = fh.readline()
    if not first_line:
        raise ValueError(f"{fpath}: empty history file")
    if (
        first_line.startswith("#")
        or "\t" in first_line
        or fpath.suffix.lower() == ".tsv"
    ):
        return _load_tsv_history_file(fpath)

    from spyres import _rust

    parsed = _rust.mesa_read_log_file(str(fpath))
    raw_names = [str(n) for n in parsed["column_names"]]
    if not raw_names:
        raise ValueError(f"{fpath}: history file has zero columns")
    col_names = _disambiguate_column_names(raw_names)
    col_vecs = tuple(
        np.ascontiguousarray(arr, dtype=np.float64)
        for arr in parsed["column_values"]
    )
    num_rows = int(parsed["num_rows"])
    hdr = {str(k): v for k, v in dict(parsed.get("header", {})).items()}
    mesa_ver = str(hdr.get("version_number", "")).strip()
    return _hist_types.FullHistoryTable(
        header=hdr,
        column_names=col_names,
        column_values=col_vecs,
        num_rows=num_rows,
        mesa_version_number=mesa_ver,
    )


def join_full_history_tables(
    tables: Sequence[_hist_types.FullHistoryTable],
    *,
    extra_labels: Sequence[str] = (),
) -> _hist_types.FullHistoryTable:
    """Concatenate ordered ``FullHistoryTable`` chunks from one run.

    Args:
        tables: Non-empty sequence of ``FullHistoryTable`` objects with
            identical positional column labels and shape ``(n_models,)``
            columns.
        extra_labels: Optional labels for ``tables[1:]`` headers preserved
            in ``extra_headers`` (defaulting to ``part_<idx>``).

    Returns:
        Single combined ``FullHistoryTable`` preserving all columns, rows,
        and continuation file headers.

    Raises:
        ValueError: If ``tables`` is empty, columns differ across files, or
            a continuation file's first ``model_number`` does not follow the
            previous file's final ``model_number``.
    """
    if not tables:
        raise ValueError("cannot join zero history tables")
    first = tables[0]
    if len(tables) == 1:
        return first
    for tbl in tables[1:]:
        if tbl.column_names != first.column_names:
            raise ValueError("history files of one run differ in columns")
    if "model_number" in first.column_names and all(
        t.num_rows > 0 for t in tables
    ):
        m_idx = first.column_names.index("model_number")
        last = float(first.column_values[m_idx][-1])
        for tbl in tables[1:]:
            head = float(tbl.column_values[m_idx][0])
            if head <= last:
                raise ValueError(
                    f"history file starts at model {head:g}, which does not "
                    f"follow model {last:g} of the file before it"
                )
            last = float(tbl.column_values[m_idx][-1])
    joined_vecs = tuple(
        np.ascontiguousarray(
            np.concatenate([t.column_values[idx] for t in tables]),
            dtype=np.float64,
        )
        for idx in range(len(first.column_names))
    )
    extras: list[tuple[str, dict[str, str | int | float]]] = list(
        first.extra_headers
    )
    for idx, tbl in enumerate(tables[1:], start=1):
        lbl = (
            extra_labels[idx - 1]
            if idx - 1 < len(extra_labels)
            else f"part_{idx}"
        )
        extras.append((lbl, tbl.header))
        extras.extend(tbl.extra_headers)
    return _hist_types.FullHistoryTable(
        header=first.header,
        column_names=first.column_names,
        column_values=joined_vecs,
        num_rows=sum(t.num_rows for t in tables),
        mesa_version_number=first.mesa_version_number,
        extra_headers=tuple(extras),
    )


def load_full_run_history(
    path: pathlib.Path | str,
    *,
    join_map_history: bool = True,
) -> _hist_types.FullHistoryTable:
    """Load a run history file, joining sibling ``map_history.data`` if present.

    Args:
        path: Path to ``history.data`` or ``binary_history.data``.
        join_map_history: When True and ``path`` is named ``history.data``,
            appends sibling ``map_history.data`` if present on disk.

    Returns:
        Combined ``FullHistoryTable`` with shape ``(n_models,)`` arrays.
    """
    fpath = pathlib.Path(path)
    primary = load_full_history_file(fpath)
    extra = fpath.parent / _hist_types.MAP_HISTORY_NAME
    if (
        not join_map_history
        or fpath.name != "history.data"
        or not extra.is_file()
    ):
        return primary
    return join_full_history_tables(
        [primary, load_full_history_file(extra)],
        extra_labels=(_hist_types.MAP_HISTORY_NAME,),
    )


def _files_byte_identical(
    ref_paths: Sequence[pathlib.Path],
    run_paths: Sequence[pathlib.Path],
) -> bool:
    """Return True iff the ordered reference and run file sequences match."""
    if len(ref_paths) != len(run_paths):
        return False
    for rp, fp in zip(ref_paths, run_paths, strict=True):
        if not (rp.is_file() and fp.is_file()):
            return False
        if rp.stat().st_size != fp.stat().st_size:
            return False
        if rp.read_bytes() != fp.read_bytes():
            return False
    return True


@dataclasses.dataclass(frozen=True)
class _ResolvedPart:
    part: str
    ref_path: pathlib.Path
    reference_kind: _hist_types.ReferenceKind
    is_judged: bool


def _discover_ref_history_files(
    ref_dir: pathlib.Path,
    suite: str,
) -> tuple[list[str], bool]:
    """Return ordered history relative paths in ``ref_dir`` and ``has_history``.

    Reads ``case_result.json["history_files"]`` when present; otherwise scans
    for ``binary_history.data``, ``LOGS*/history.data``, and
    ``part_*/LOGS*/history.data``.
    """
    cr_path = ref_dir / "case_result.json"
    if cr_path.is_file():
        raw = json.loads(cr_path.read_text(encoding="utf-8"))
        hfiles = [
            str(p) for p in raw.get("history_files", ()) if str(p).strip()
        ]
        if not hfiles:
            return [], False
        if suite == "binary" and "binary_history.data" in hfiles:
            ordered = ["binary_history.data"] + [
                h for h in hfiles if h != "binary_history.data"
            ]
            return ordered, True
        return hfiles, True

    found: list[str] = []
    if (ref_dir / "binary_history.data").is_file():
        found.append("binary_history.data")
    for sub in sorted(ref_dir.glob("LOGS*/history.data")):
        found.append(sub.relative_to(ref_dir).as_posix())
    for sub in sorted(ref_dir.glob("part_*/LOGS*/history.data")):
        found.append(sub.relative_to(ref_dir).as_posix())
    if not found and (ref_dir / "history.data").is_file():
        found.append("history.data")
    return found, bool(found)


def resolve_case_reference_parts(
    suite: str,
    case: str,
    *,
    ref_dir: pathlib.Path | str | None = None,
    astero_tracks_dir: pathlib.Path | str | None = None,
    include_astero_tracks: bool = True,
) -> tuple[list[_ResolvedPart], bool]:
    """Resolve ordered reference parts for a MESA ``26.4.1`` case directory.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case: Case directory name.
        ref_dir: Explicit reference directory or file; defaults to
            ``<mesa_histories>/runs/<suite>/<case>``.
        astero_tracks_dir: Optional directory containing ``track_NNNN.data``
            files for ``astero`` search cases.
        include_astero_tracks: Include per-track ``astero`` references when
            present.

    Returns:
        ``(parts, has_history)`` where ``has_history`` is False for
        zero-step artifact cases such as ``star/rsp_check_2nd_crossing``.
    """
    if ref_dir is None:
        rdir = fetch.resolve_mesa_histories_dir() / "runs" / suite / case
    else:
        rdir = pathlib.Path(ref_dir)

    if rdir.is_file():
        return [
            _ResolvedPart(
                part=rdir.name,
                ref_path=rdir,
                reference_kind="full",
                is_judged=True,
            )
        ], True
    if not rdir.is_dir():
        raise FileNotFoundError(f"missing reference case directory: {rdir}")

    rel_parts, has_history = _discover_ref_history_files(rdir, suite)
    if not has_history:
        return [], False

    judged_rel = rel_parts[0] if suite == "binary" else rel_parts[-1]
    resolved: list[_ResolvedPart] = [
        _ResolvedPart(
            part=rel,
            ref_path=rdir / rel,
            reference_kind="full",
            is_judged=(rel == judged_rel),
        )
        for rel in rel_parts
    ]

    if suite == "astero" and include_astero_tracks:
        tdir: pathlib.Path | None = None
        track_kind: _hist_types.ReferenceKind = "full"
        if astero_tracks_dir is not None:
            tdir = pathlib.Path(astero_tracks_dir)
        elif (rdir / "tracks").is_dir():
            tdir = rdir / "tracks"
        if tdir is not None and tdir.is_dir():
            tracks: dict[int, pathlib.Path] = {}
            for tp in tdir.iterdir():
                m = _hist_types._TRACK_RE.match(tp.name)
                if m is not None and tp.is_file():
                    tracks[int(m.group(1))] = tp
            for idx in sorted(tracks):
                resolved.append(
                    _ResolvedPart(
                        part=f"track_{idx:04d}",
                        ref_path=tracks[idx],
                        reference_kind=track_kind,
                        is_judged=False,
                    )
                )

    return resolved, True
