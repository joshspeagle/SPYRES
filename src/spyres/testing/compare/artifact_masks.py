# SPDX-License-Identifier: GPL-3.0-or-later
"""Declared byte masks for MESA artifacts that upstream writes irreproducibly.

Some words that MESA 26.4.1 writes are not reproducible from one MESA run to
the next, so no port can match them byte for byte. One example is a
Fortran local that is never set and whose stack slot holds an address.
Each such location is declared once in
``benchmarks/history_harness/artifact_masks.toml``, with the reason and an
issue, and the declared-artifact comparator skips exactly those words
(``#1024``). Every other byte of the file is still compared, and the case
table reports each mask that hid a difference.

Two layouts are supported. ``fortran_unformatted`` is a gfortran
sequential unformatted file in which each record is a 4-byte little-endian
length marker, the payload, and the same marker again; a mask names the
number of ``float64`` words in the records it applies to and the 1-based
word to skip in each of them. ``mesa_star_photo`` is a MESA 26.4.1 star
photo (``output_star_photo``, ``star/private/photo_out.f90:31-176``) in that
record format; a mask names per-zone arrays of the photo's second part
(``photo_arrays``) and skips them only in photos whose ``photo_when``
condition holds (``rotation_off``, the default, or ``rsp``).
``mesa_rsp_photo_ghost_cells`` skips cell ``NZN+1`` of the 33 per-zone
arrays of the RSP record of a star photo written with ``RSP_flag`` on
(``rsp_photo_out``, ``star/private/rsp_def.f90:365-394``).
``mesa_rsp_photo_scalars`` skips named float64 scalars (``rsp_scalars``) in
the middle scalar block of that RSP record (``rsp_def.f90:384-388``) when
``RSP_flag`` is on and ``rsp_when`` holds (``loaded_model``: ``PERIODLIN``
still holds the ``-finit-real=snan`` signalling NaN ``0x7FF4000000000000``).
``mesa_text_table`` skips named fixed-width body cells (``column`` across
1-based ``zones = { lo = <int>, hi = <int | "nz"> }``) in MESA text tables
(6 header/column lines followed by zone rows ``7..``), requiring a non-empty
``case`` filter and repo-relative JSON ``evidence`` file naming the mask id
and every declared column.
"""

from __future__ import annotations

import collections
import dataclasses
import fnmatch
import json
import pathlib
import re
import struct
import tomllib
from collections.abc import Mapping, Sequence

_UNFORMATTED = "fortran_unformatted"
_STAR_PHOTO = "mesa_star_photo"
_RSP_GHOST = "mesa_rsp_photo_ghost_cells"
_RSP_SCALARS = "mesa_rsp_photo_scalars"
_MESA_TEXT_TABLE = "mesa_text_table"
_LAYOUTS: frozenset[str] = frozenset(
    {
        _UNFORMATTED,
        _STAR_PHOTO,
        _RSP_GHOST,
        _RSP_SCALARS,
        _MESA_TEXT_TABLE,
    }
)
# Token pattern matching MESA text table cells (quoted text or bare value).
_TEXT_TOKEN_RE = re.compile(r'"[^"]*"|\'[^\']*\'|\S+')
_PHOTO_WHEN: frozenset[str] = frozenset({"rotation_off", "rsp"})
_RSP_WHEN: frozenset[str] = frozenset({"loaded_model"})
# `rsp_photo_out` (`star/private/rsp_def.f90:370-393`): bytes before the 24
# face arrays beyond `xa(1:species)` (10 doubles, 2 integers, 7 doubles,
# 3 doubles, 2 integers, then the double `Psurf_from_atm`), between the
# face arrays and the 9 work arrays (27 + 2 doubles, 5 integers and
# logicals, 6 doubles, 4 integers and logicals), and the array counts.
_RSP_HEAD_BYTES = 184
_RSP_MID_BYTES = 316
_RSP_FACE_ARRAYS = 24
_RSP_WORK_ARRAYS = 9
# Float64 scalars in the middle block of `rsp_photo_out`, in write order
# immediately after the 24 face arrays (`star/private/rsp_def.f90:384-388`).
_RSP_MID_SCALARS: tuple[str, ...] = (
    "ETOT",
    "EGRV",
    "ETHE",
    "EKIN",
    "EDE_start",
    "ECON",
    "TE",
    "ELSTA",
    "TEFF",
    "E0",
    "TT1",
    "TE_start",
    "T0",
    "UN",
    "ULL",
    "VMAX",
    "RMAX",
    "LMAX",
    "LMIN",
    "EKMAX",
    "EKMIN",
    "EKMAXL",
    "EKDEL",
    "RSTA",
    "RMIN",
    "PERIODL",
    "PERIODLIN",
    "PDVWORK",
    "FASE0",
)
# Signalling NaN written by gfortran `-finit-real=snan`
# (`utils/makefile_header:132`).
_SNAN_BYTES = struct.pack("<Q", 0x7FF4_0000_0000_0000)
# Per-zone arrays of photo part 2, in write order after `xa` and `xh`
# (`photo_out.f90:76-80`): dq, xa(species), xh(nvar_hydro), then these.
_PHOTO_TAIL_ARRAYS: tuple[str, ...] = (
    "omega",
    "j_rot",
    "mlt_vc",
    "conv_vel",
    "D_ST_start",
    "nu_ST_start",
)
_ISSUE_RE = re.compile(r"^#\d+$")
_WORD_BYTES = 8
_MARKER_BYTES = 4


@dataclasses.dataclass(frozen=True)
class ArtifactMask:
    """One declared word location skipped in a declared artifact file.

    Attributes:
        mask_id: Short identifier reported in the case table.
        file: ``fnmatch`` patterns, each matched against the file name,
            or against the case-relative path when it contains ``/``; the
            mask covers a file any of them matches.
        layout: ``fortran_unformatted``, ``mesa_star_photo``,
            ``mesa_rsp_photo_ghost_cells``, ``mesa_rsp_photo_scalars`` or
            ``mesa_text_table``.
        record_words: Number of ``float64`` words in the records masked
            (``fortran_unformatted``; ``0`` otherwise).
        word: 1-based word skipped in each such record
            (``fortran_unformatted``; ``0`` otherwise).
        photo_arrays: Part-2 arrays skipped (``mesa_star_photo``; empty
            otherwise).
        photo_when: Photos the part-2 mask applies to: ``rotation_off``
            (``rotation_flag`` off) or ``rsp`` (``RSP_flag`` on).
        rsp_scalars: Middle-block RSP photo scalars skipped
            (``mesa_rsp_photo_scalars``; empty otherwise).
        rsp_when: RSP photos the scalar mask applies to: ``loaded_model``
            (``RSP_flag`` on and ``PERIODLIN`` holds ``-finit-real=snan``).
        case: Optional ``suite/case`` (or ``case``) ``fnmatch`` patterns;
            required and non-empty for ``mesa_text_table``.
        column: Column names skipped (``mesa_text_table``; empty otherwise).
        zones: Inclusive 1-based ``(lo, hi)`` range where ``hi`` may be
            ``"nz"`` (``mesa_text_table``; empty otherwise).
        evidence: Repo-relative JSON evidence path recording ``mask_id`` and
            every declared column (``mesa_text_table``; ``""`` otherwise).
        reason: Why upstream's value cannot be reproduced.
        issue: Issue recording the mask (``#NNN``).
    """

    mask_id: str
    file: tuple[str, ...]
    layout: str
    record_words: int
    word: int
    reason: str
    issue: str
    photo_arrays: tuple[str, ...] = ()
    photo_when: str = "rotation_off"
    rsp_scalars: tuple[str, ...] = ()
    rsp_when: str = "loaded_model"
    case: tuple[str, ...] = ()
    column: tuple[str, ...] = ()
    zones: tuple[int | str, ...] = ()
    evidence: str = ""

    def applies_to(self, relpath: str, case: str | None = None) -> bool:
        """Return whether the mask covers ``relpath`` (and ``case``)."""
        if self.case:
            if case is None:
                return False
            norm_case = case.strip("/")
            short_case = norm_case.rsplit("/", 1)[-1]
            if not any(
                fnmatch.fnmatchcase(
                    norm_case if "/" in pat else short_case, pat
                )
                for pat in self.case
            ):
                return False
        base = pathlib.PurePosixPath(relpath).name
        return any(
            fnmatch.fnmatchcase(relpath if "/" in pat else base, pat)
            for pat in self.file
        )


def default_masks_path(repo_root: pathlib.Path) -> pathlib.Path:
    """Return the declared mask list under ``repo_root``."""
    return repo_root / "benchmarks" / "history_harness" / "artifact_masks.toml"


def _patterns(value: object) -> tuple[str, ...]:
    """Return the ``file`` key as a tuple: one pattern or a list of them."""
    if isinstance(value, str):
        return (value,)
    if (
        isinstance(value, list)
        and value
        and all(isinstance(v, str) for v in value)
    ):
        return tuple(value)
    raise ValueError(f"file must be a pattern or a list of them, got {value!r}")


def _parse_optional_case(value: object, where: str) -> tuple[str, ...]:
    """Return optional ``case`` pattern tuple, rejecting empty entries."""
    if value is None:
        return ()
    if isinstance(value, str):
        pat = value.strip()
        if not pat:
            raise ValueError(f"{where}: empty case pattern")
        return (pat,)
    if (
        isinstance(value, list)
        and value
        and all(isinstance(v, str) and v.strip() for v in value)
    ):
        return tuple(v.strip() for v in value)
    raise ValueError(
        f"{where}: case must be a pattern or list of them, got {value!r}"
    )


def _parse_columns(value: object, where: str) -> tuple[str, ...]:
    """Validate and normalize the ``column`` key for a text-table mask."""
    raw_cols: list[object]
    if isinstance(value, str):
        raw_cols = [value]
    elif isinstance(value, list) and value:
        raw_cols = list(value)
    else:
        raise ValueError(
            f"{where}: column must be a string or list of strings, "
            f"got {value!r}"
        )
    cols: list[str] = []
    for item in raw_cols:
        if (
            not isinstance(item, str)
            or not item
            or any(c.isspace() for c in item)
        ):
            raise ValueError(
                f"{where}: column names must be non-empty tokens, got {item!r}"
            )
        cols.append(item)
    return tuple(dict.fromkeys(cols))


def _is_pos_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _parse_zones(value: object, where: str) -> tuple[int, int | str]:
    """Validate ``zones`` as ``{ lo = <int>=1, hi = <int>=lo | "nz" }``."""
    if not isinstance(value, dict):
        raise ValueError(
            f"{where}: zones must be a table "
            "{ lo = <int>=1, hi = <int>=lo | 'nz' }, "
            f"got {value!r}"
        )
    keys = set(value)
    if keys != {"lo", "hi"}:
        raise ValueError(
            f"{where}: zones table must have exact keys 'lo' and 'hi', "
            f"got {sorted(keys)!r}"
        )
    lo = value["lo"]
    hi = value["hi"]
    if not _is_pos_int(lo):
        raise ValueError(f"{where}: zones.lo must be integer >= 1, got {lo!r}")
    if hi == "nz":
        return (int(lo), "nz")
    if not _is_pos_int(hi) or int(hi) < int(lo):
        raise ValueError(
            f"{where}: zones.hi must be 'nz' or integer >= {lo}, got {hi!r}"
        )
    return (int(lo), int(hi))


def _repo_root_hint() -> pathlib.Path | None:
    """Locate the repository root containing ``pyproject.toml``, if present."""
    here = pathlib.Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return None


def _resolve_evidence(
    value: object,
    masks_path: pathlib.Path,
    repo_root: pathlib.Path | None,
    where: str,
) -> tuple[str, pathlib.Path]:
    """Validate repo-relative ``evidence`` path and return ``(rel, path)``."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{where}: evidence must be a non-empty repo-relative path"
        )
    ev = value.strip()
    if ev != value or "\\" in ev or ":" in ev:
        raise ValueError(
            f"{where}: evidence {value!r} must be a normalized POSIX path"
        )
    pure = pathlib.PurePosixPath(ev)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(
            f"{where}: evidence {ev!r} must be relative to the repository root"
        )
    if repo_root is not None:
        cand = repo_root / ev
        if not cand.is_file():
            raise ValueError(
                f"{where}: evidence file {ev!r} does not exist "
                f"under {repo_root}"
            )
        return ev, cand
    resolved = masks_path.resolve()
    candidates = [resolved.parent, *resolved.parents]
    hint = _repo_root_hint()
    if hint is not None and hint not in candidates:
        candidates.append(hint)
    for base in candidates:
        cand = base / ev
        if cand.is_file():
            return ev, cand
    raise ValueError(
        f"{where}: evidence file {ev!r} not found under repository root"
    )


def _collect_entry_columns(entry: Mapping[str, object]) -> set[str]:
    """Extract declared column name strings from an evidence mapping."""
    cols: set[str] = set()
    col = entry.get("column")
    if isinstance(col, str) and col.strip():
        cols.add(col.strip())
    raw_cols = entry.get("columns")
    if isinstance(raw_cols, list):
        for item in raw_cols:
            if isinstance(item, str) and item.strip():
                cols.add(item.strip())
            elif isinstance(item, Mapping):
                cname = item.get("name") or item.get("column")
                if isinstance(cname, str) and cname.strip():
                    cols.add(cname.strip())
    return cols


def _load_evidence_mask_columns(
    ev_path: pathlib.Path,
    ev_label: str,
    where: str,
) -> dict[str, set[str]]:
    """Parse an evidence JSON file into ``mask_id -> {column, ...}``."""
    try:
        data = json.loads(ev_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"{where}: failed to parse evidence JSON {ev_label!r}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"{where}: evidence JSON {ev_label!r} root must be an object"
        )
    by_mask: dict[str, set[str]] = collections.defaultdict(set)
    findings = data.get("findings")
    if findings is not None:
        if not isinstance(findings, list):
            raise ValueError(
                f"{where}: evidence JSON {ev_label!r} 'findings' must be a list"
            )
        for item in findings:
            if not isinstance(item, Mapping):
                continue
            mid = item.get("mask_id")
            if isinstance(mid, str) and mid.strip():
                by_mask[mid.strip()].update(_collect_entry_columns(item))
            files = item.get("files")
            if isinstance(files, list):
                for fitem in files:
                    if not isinstance(fitem, Mapping):
                        continue
                    fcols = fitem.get("columns")
                    if not isinstance(fcols, list):
                        continue
                    for citem in fcols:
                        if not isinstance(citem, Mapping):
                            continue
                        cmid = citem.get("mask_id")
                        cname = citem.get("name") or citem.get("column")
                        if (
                            isinstance(cmid, str)
                            and cmid.strip()
                            and isinstance(cname, str)
                            and cname.strip()
                        ):
                            by_mask[cmid.strip()].add(cname.strip())
    raw_masks = data.get("masks")
    if isinstance(raw_masks, Mapping):
        for mid, val in raw_masks.items():
            if (
                isinstance(mid, str)
                and mid.strip()
                and isinstance(val, Mapping)
            ):
                by_mask[mid.strip()].update(_collect_entry_columns(val))
    elif isinstance(raw_masks, list):
        for item in raw_masks:
            if not isinstance(item, Mapping):
                continue
            mid = item.get("mask_id") or item.get("id")
            if isinstance(mid, str) and mid.strip():
                by_mask[mid.strip()].update(_collect_entry_columns(item))
    return dict(by_mask)


def load_artifact_masks(
    path: pathlib.Path,
    *,
    repo_root: pathlib.Path | None = None,
) -> tuple[ArtifactMask, ...]:
    """Load and validate the declared mask list.

    Args:
        path: ``artifact_masks.toml``.
        repo_root: Optional explicit repository root used to resolve
            ``evidence`` paths on ``mesa_text_table`` entries.

    Returns:
        The masks in file order.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If an entry is incomplete, repeats an id, names an
            unknown layout, has a word outside its record, lacks an
            ``#NNN`` issue, or declares invalid text-table columns, zones,
            or evidence.
    """
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    masks: list[ArtifactMask] = []
    seen: set[str] = set()
    ev_cache: dict[pathlib.Path, dict[str, set[str]]] = {}
    for idx, entry in enumerate(raw.get("masks", ())):
        where = f"{path.name} masks[{idx}]"
        try:
            layout = str(entry["layout"])
            photo = layout == _STAR_PHOTO
            rsp_scalars_layout = layout == _RSP_SCALARS
            text_table_layout = layout == _MESA_TEXT_TABLE
            no_words = layout in (
                _STAR_PHOTO,
                _RSP_GHOST,
                _RSP_SCALARS,
                _MESA_TEXT_TABLE,
            )
            raw_rsp_scalars = entry["rsp_scalars"] if rsp_scalars_layout else ()
            if rsp_scalars_layout and (
                not isinstance(raw_rsp_scalars, list)
                or not all(isinstance(s, str) for s in raw_rsp_scalars)
            ):
                raise ValueError(
                    f"{where}: rsp_scalars must be a list of scalar names, "
                    f"got {raw_rsp_scalars!r}"
                )
            raw_rsp_when = (
                entry["rsp_when"] if rsp_scalars_layout else "loaded_model"
            )
            if rsp_scalars_layout and not isinstance(raw_rsp_when, str):
                raise ValueError(
                    f"{where}: rsp_when must be a string, got {raw_rsp_when!r}"
                )
            case = _parse_optional_case(entry.get("case"), where)
            if text_table_layout and not case:
                raise ValueError(
                    f"{where}: mesa_text_table masks require a non-empty case"
                )
            columns = (
                _parse_columns(entry["column"], where)
                if text_table_layout
                else ()
            )
            zones = (
                _parse_zones(entry["zones"], where) if text_table_layout else ()
            )
            ev_path: pathlib.Path | None = None
            if text_table_layout:
                evidence, ev_path = _resolve_evidence(
                    entry["evidence"], path, repo_root, where
                )
            else:
                evidence = ""
            mask = ArtifactMask(
                mask_id=str(entry["id"]),
                file=_patterns(entry["file"]),
                layout=layout,
                record_words=0 if no_words else int(entry["record_words"]),
                word=0 if no_words else int(entry["word"]),
                reason=str(entry["reason"]).strip(),
                issue=str(entry["issue"]),
                photo_arrays=(
                    tuple(str(a) for a in entry["photo_arrays"])
                    if photo
                    else ()
                ),
                photo_when=str(entry.get("photo_when", "rotation_off")),
                rsp_scalars=tuple(raw_rsp_scalars),
                rsp_when=raw_rsp_when,
                case=case,
                column=columns,
                zones=zones,
                evidence=evidence,
            )
        except KeyError as exc:
            raise ValueError(f"{where}: missing key {exc}") from exc
        if mask.mask_id in seen:
            raise ValueError(f"{where}: duplicate id {mask.mask_id!r}")
        seen.add(mask.mask_id)
        if mask.layout not in _LAYOUTS:
            raise ValueError(f"{where}: unknown layout {mask.layout!r}")
        if mask.layout == _STAR_PHOTO:
            bad = [a for a in mask.photo_arrays if a not in _PHOTO_TAIL_ARRAYS]
            if not mask.photo_arrays or bad:
                raise ValueError(
                    f"{where}: photo_arrays must name some of "
                    f"{list(_PHOTO_TAIL_ARRAYS)}, got {list(mask.photo_arrays)}"
                )
            if mask.photo_when not in _PHOTO_WHEN:
                raise ValueError(
                    f"{where}: photo_when must be one of "
                    f"{sorted(_PHOTO_WHEN)}, got {mask.photo_when!r}"
                )
        elif mask.layout == _RSP_GHOST:
            pass
        elif mask.layout == _MESA_TEXT_TABLE:
            assert ev_path is not None
            ev_key = ev_path.resolve()
            if ev_key not in ev_cache:
                ev_cache[ev_key] = _load_evidence_mask_columns(
                    ev_path, mask.evidence, where
                )
            ev_cols = ev_cache[ev_key]
            if mask.mask_id not in ev_cols:
                raise ValueError(
                    f"{where}: evidence {mask.evidence!r} does not record "
                    f"mask_id {mask.mask_id!r}"
                )
            missing_cols = [
                col for col in mask.column if col not in ev_cols[mask.mask_id]
            ]
            if missing_cols:
                raise ValueError(
                    f"{where}: evidence {mask.evidence!r} for "
                    f"{mask.mask_id!r} missing column(s): "
                    f"{', '.join(missing_cols)}"
                )
        elif mask.layout == _RSP_SCALARS:
            bad = [s for s in mask.rsp_scalars if s not in _RSP_MID_SCALARS]
            if not mask.rsp_scalars or bad:
                raise ValueError(
                    f"{where}: rsp_scalars must name some of "
                    f"{list(_RSP_MID_SCALARS)}, got {list(mask.rsp_scalars)}"
                )
            if mask.rsp_when not in _RSP_WHEN:
                raise ValueError(
                    f"{where}: rsp_when must be one of "
                    f"{sorted(_RSP_WHEN)}, got {mask.rsp_when!r}"
                )
        elif mask.record_words < 1 or not 1 <= mask.word <= mask.record_words:
            raise ValueError(
                f"{where}: word {mask.word} outside records of "
                f"{mask.record_words} words"
            )
        if not mask.reason:
            raise ValueError(f"{where}: empty reason")
        if not _ISSUE_RE.match(mask.issue):
            raise ValueError(f"{where}: issue {mask.issue!r} is not #NNN")
        masks.append(mask)
    return tuple(masks)


def _records(data: bytes) -> list[tuple[int, int]] | None:
    """Return ``(start, length)`` of each record payload, or ``None``.

    ``None`` when ``data`` is not a well-formed sequence of gfortran
    unformatted records (markers that disagree or run past the end).
    """
    out: list[tuple[int, int]] = []
    pos = 0
    while pos < len(data):
        if pos + _MARKER_BYTES > len(data):
            return None
        (n,) = struct.unpack_from("<i", data, pos)
        end = pos + _MARKER_BYTES + n
        if n < 0 or end + _MARKER_BYTES > len(data):
            return None
        if data[end : end + _MARKER_BYTES] != data[pos : pos + _MARKER_BYTES]:
            return None
        out.append((pos + _MARKER_BYTES, n))
        pos = end + _MARKER_BYTES
    return out


def _photo_header(
    data: bytes, recs: list[tuple[int, int]]
) -> dict[str, int] | None:
    """Read part 1 of a version-17 MESA star photo, or ``None``.

    Part 1 (``photo_out.f90:51-72``) holds ``initial_z``,
    ``total_num_solver_iterations``, ``nz``, ``nvar_hydro``, ``nvar_chem``,
    ``nvar_total``, then the logicals ``v_flag, u_flag, rotation_flag,
    RSP2_flag, RSP_flag, ...`` and, after the 11 logicals, ``species``.
    """
    if len(recs) < 6:
        return None
    lengths = [n for _, n in recs[:5]]
    if lengths[0] != 4 or lengths[1] != 4 or lengths[4] != 4:
        return None
    (version,) = struct.unpack_from("<i", data, recs[0][0])
    (part1,) = struct.unpack_from("<i", data, recs[1][0])
    (part2,) = struct.unpack_from("<i", data, recs[4][0])
    if (version, part1, part2) != (17, 1, 2) or lengths[2] < 76:
        return None
    body = recs[2][0]
    nz, nvar_hydro = struct.unpack_from("<2i", data, body + 12)
    (rotation_flag,) = struct.unpack_from("<i", data, body + 36)
    (rsp_flag,) = struct.unpack_from("<i", data, body + 44)
    (species,) = struct.unpack_from("<i", data, body + 72)
    return {
        "nz": nz,
        "nvar_hydro": nvar_hydro,
        "rotation_flag": rotation_flag,
        "rsp_flag": rsp_flag,
        "species": species,
    }


def _photo_word_ranges(
    data: bytes,
    recs: list[tuple[int, int]],
    arrays: Sequence[str],
    when: str,
) -> tuple[int, list[tuple[int, int]]] | None:
    """Locate ``arrays`` in the part-2 record of a MESA star photo.

    Returns the index of the part-2 record and the ``[lo, hi)`` byte ranges
    of the named arrays inside its payload, ``(5, [])`` when the photo does
    not meet ``when`` (``rotation_off``: ``rotation_flag`` off; ``rsp``:
    ``RSP_flag`` on), or ``None`` when ``data`` is not a version-17 star
    photo.
    """
    hdr = _photo_header(data, recs)
    if hdr is None:
        return None
    nz, nvar_hydro, species = hdr["nz"], hdr["nvar_hydro"], hdr["species"]
    if when == "rsp":
        if hdr["rsp_flag"] == 0:
            return 5, []
    elif hdr["rotation_flag"] != 0:
        return 5, []
    tail0 = nz * (1 + species + nvar_hydro)
    ranges = []
    for name in arrays:
        lo = (tail0 + _PHOTO_TAIL_ARRAYS.index(name) * nz) * _WORD_BYTES
        ranges.append((lo, lo + nz * _WORD_BYTES))
    if ranges and max(hi for _, hi in ranges) > recs[5][1]:
        return None
    return 5, ranges


def _find_rsp_record(
    data: bytes, recs: list[tuple[int, int]], species: int
) -> tuple[int, int, int] | None:
    """Locate the RSP payload record after its ``NZN`` record.

    Returns ``(rec_index, head_bytes, n)`` where ``n = NZN + 1``, or ``None``
    when no matching RSP record exists (`star/private/rsp_def.f90:365-394`).
    """
    head = species * _WORD_BYTES + _RSP_HEAD_BYTES
    arrays = _RSP_FACE_ARRAYS + _RSP_WORK_ARRAYS
    for i in range(6, len(recs)):
        if recs[i - 1][1] != 4:
            continue
        (nzn,) = struct.unpack_from("<i", data, recs[i - 1][0])
        n = nzn + 1
        if nzn < 1 or recs[i][1] != head + arrays * n * _WORD_BYTES + (
            _RSP_MID_BYTES
        ):
            continue
        return i, head, n
    return None


def _rsp_ghost_ranges(
    data: bytes, recs: list[tuple[int, int]]
) -> tuple[int, list[tuple[int, int]]] | None:
    """Locate cell ``NZN+1`` of each per-zone array of the RSP record.

    ``rsp_photo_out`` writes ``NZN`` in one record and, in the next,
    ``xa(1:species)``, scalars, 24 arrays of ``n = NZN+1`` cells, scalars
    and 9 more such arrays (``star/private/rsp_def.f90:365-394``). Returns
    the record index and the byte range of cell ``n`` of each of the 33
    arrays, ``(0, [])`` for a star photo with ``RSP_flag`` off, or ``None``
    when ``data`` is not a version-17 star photo or holds no record of the
    expected length after an ``NZN`` record.
    """
    hdr = _photo_header(data, recs)
    if hdr is None:
        return None
    if hdr["rsp_flag"] == 0:
        return 0, []
    found = _find_rsp_record(data, recs, hdr["species"])
    if found is None:
        return None
    rec_idx, head, n = found
    work0 = head + _RSP_FACE_ARRAYS * n * _WORD_BYTES + _RSP_MID_BYTES
    starts = [head + j * n * _WORD_BYTES for j in range(_RSP_FACE_ARRAYS)]
    starts += [work0 + j * n * _WORD_BYTES for j in range(_RSP_WORK_ARRAYS)]
    ghost = (n - 1) * _WORD_BYTES
    return rec_idx, [(a + ghost, a + ghost + _WORD_BYTES) for a in starts]


def _rsp_scalar_ranges(
    data: bytes,
    recs: list[tuple[int, int]],
    scalars: Sequence[str],
    when: str,
) -> tuple[int, list[tuple[int, int]]] | None:
    """Locate named middle-block scalars of the RSP record.

    Returns ``(rec_idx, ranges)``, ``(0, [])`` when ``RSP_flag`` is off,
    ``(rec_idx, [])`` when ``when`` does not hold (for ``loaded_model``,
    ``PERIODLIN`` is not the ``-finit-real=snan`` signalling NaN), or ``None``
    when ``data`` is not a version-17 star photo with an RSP record.
    """
    hdr = _photo_header(data, recs)
    if hdr is None:
        return None
    if hdr["rsp_flag"] == 0:
        return 0, []
    found = _find_rsp_record(data, recs, hdr["species"])
    if found is None:
        return None
    rec_idx, head, n = found
    mid0 = head + _RSP_FACE_ARRAYS * n * _WORD_BYTES
    if when == "loaded_model":
        plin_off = (
            recs[rec_idx][0]
            + mid0
            + _RSP_MID_SCALARS.index("PERIODLIN") * _WORD_BYTES
        )
        if data[plin_off : plin_off + _WORD_BYTES] != _SNAN_BYTES:
            return rec_idx, []
    ranges = []
    for name in scalars:
        lo = mid0 + _RSP_MID_SCALARS.index(name) * _WORD_BYTES
        ranges.append((lo, lo + _WORD_BYTES))
    return rec_idx, ranges


def _split_eol(line: str) -> tuple[str, str]:
    """Return ``(body, line_ending)`` while preserving CRLF, LF, or EOF."""
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith("\n"):
        return line[:-1], "\n"
    return line, ""


def _parse_int_zone(line: str, zone_col: int) -> int | None:
    """Return the integer zone index at ``zone_col`` on a table body row."""
    if '"' not in line and "'" not in line:
        parts = line.split(None, zone_col + 1)
        if len(parts) <= zone_col:
            return None
        tok = parts[zone_col]
    else:
        matches = list(_TEXT_TOKEN_RE.finditer(line))
        if len(matches) <= zone_col:
            return None
        tok = matches[zone_col].group()
    try:
        return int(tok)
    except ValueError:
        return None


def _zone_matches(zone: int, nz: int, zones: tuple[int | str, ...]) -> bool:
    """Return whether 1-based ``zone`` matches ``{lo, hi}`` for ``nz``."""
    if len(zones) != 2:
        return False
    lo = int(zones[0])
    hi = nz if zones[1] == "nz" else int(zones[1])
    return lo <= zone <= hi


def _mask_table_row(
    ref_line: str,
    run_line: str,
    ncols: int,
    zone_col: int,
    row_masks: Sequence[tuple[ArtifactMask, tuple[int, ...]]],
) -> tuple[str, dict[str, int]] | None:
    """Patch only masked fixed-width cell spans on one body row."""
    if len(ref_line) != len(run_line):
        return None
    ref_toks = list(_TEXT_TOKEN_RE.finditer(ref_line))
    run_toks = list(_TEXT_TOKEN_RE.finditer(run_line))
    if len(ref_toks) != ncols or len(run_toks) != ncols:
        return None
    if ref_toks[zone_col].group() != run_toks[zone_col].group():
        return None
    chars = list(run_line)
    row_hidden: collections.Counter[str] = collections.Counter()
    for mask, target_cols in row_masks:
        for col_i in target_cols:
            lo = min(ref_toks[col_i].start(), run_toks[col_i].start())
            hi = max(ref_toks[col_i].end(), run_toks[col_i].end())
            if col_i > 0:
                prev_end = max(
                    ref_toks[col_i - 1].end(), run_toks[col_i - 1].end()
                )
                if lo <= prev_end:
                    return None
            if col_i + 1 < ncols:
                next_start = min(
                    ref_toks[col_i + 1].start(), run_toks[col_i + 1].start()
                )
                if hi >= next_start:
                    return None
            ref_slice = ref_line[lo:hi]
            if "".join(chars[lo:hi]) != ref_slice:
                row_hidden[mask.mask_id] += 1
                chars[lo:hi] = ref_slice
    return "".join(chars), dict(row_hidden)


def _parse_text_table_preamble(
    ref_parts: list[tuple[str, str]],
    run_parts: list[tuple[str, str]],
) -> tuple[int, int, dict[str, int]] | None:
    """Validate MESA preamble and return ``(ncols, zone_col, col_idx)``."""
    if (
        ref_parts[0][0] != run_parts[0][0]
        or ref_parts[1][0] != run_parts[1][0]
        or ref_parts[3][0] != run_parts[3][0]
        or bool(ref_parts[3][0].strip())
        or ref_parts[4][0] != run_parts[4][0]
        or ref_parts[5][0] != run_parts[5][0]
    ):
        return None
    hdr_ids = ref_parts[0][0].split()
    hdr_names = ref_parts[1][0].split()
    if not hdr_ids or hdr_ids != [str(i) for i in range(1, len(hdr_ids) + 1)]:
        return None
    if len(hdr_names) != len(hdr_ids):
        return None
    if len(list(_TEXT_TOKEN_RE.finditer(ref_parts[2][0]))) != len(
        hdr_ids
    ) or len(list(_TEXT_TOKEN_RE.finditer(run_parts[2][0]))) != len(hdr_ids):
        return None
    body_ids = ref_parts[4][0].split()
    body_names = ref_parts[5][0].split()
    ncols = len(body_ids)
    if not body_ids or body_ids != [str(i) for i in range(1, ncols + 1)]:
        return None
    if len(body_names) != ncols or "zone" not in body_names:
        return None
    zone_col = body_names.index("zone")
    col_index = {name: i for i, name in enumerate(body_names)}
    return ncols, zone_col, col_index


@dataclasses.dataclass(frozen=True)
class _PreparedTextTable:
    ref_parts: list[tuple[str, str]]
    run_parts: list[tuple[str, str]]
    ncols: int
    zone_col: int
    row_zones: list[int]
    nz: int
    mask_targets: list[tuple[ArtifactMask, tuple[int, ...]]]


def _prepare_text_table(
    ref_bytes: bytes,
    run_bytes: bytes,
    text_masks: Sequence[ArtifactMask],
) -> _PreparedTextTable | None:
    """Decode matching MESA text tables and resolve active mask targets."""
    try:
        ref_text = ref_bytes.decode("utf-8", errors="strict")
        run_text = run_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return None
    ref_lines = ref_text.splitlines(keepends=True)
    run_lines = run_text.splitlines(keepends=True)
    if len(ref_lines) < 7 or len(ref_lines) != len(run_lines):
        return None
    ref_parts = [_split_eol(ln) for ln in ref_lines]
    run_parts = [_split_eol(ln) for ln in run_lines]
    if any(
        a_eol != b_eol
        for (_, a_eol), (_, b_eol) in zip(ref_parts, run_parts, strict=True)
    ):
        return None

    preamble = _parse_text_table_preamble(ref_parts, run_parts)
    if preamble is None:
        return None
    ncols, zone_col, col_index = preamble

    row_zones: list[int] = []
    for ref_b, _ in ref_parts[6:]:
        z = _parse_int_zone(ref_b, zone_col)
        if z is None or z < 1:
            return None
        row_zones.append(z)
    nz = max(row_zones)

    mask_targets: list[tuple[ArtifactMask, tuple[int, ...]]] = []
    for m in text_masks:
        cols = tuple(col_index[c] for c in m.column if c in col_index)
        if cols and any(_zone_matches(z, nz, m.zones) for z in row_zones):
            mask_targets.append((m, cols))
    return _PreparedTextTable(
        ref_parts=ref_parts,
        run_parts=run_parts,
        ncols=ncols,
        zone_col=zone_col,
        row_zones=row_zones,
        nz=nz,
        mask_targets=mask_targets,
    )


def _resolve_binary_mask_ranges(
    data: bytes,
    recs: list[tuple[int, int]],
    mask: ArtifactMask,
) -> list[tuple[int, list[tuple[int, int]]]]:
    """Return ``[(rec_index, [(lo, hi), ...]), ...]`` targeted by ``mask``."""
    if mask.layout == _STAR_PHOTO:
        loc = _photo_word_ranges(data, recs, mask.photo_arrays, mask.photo_when)
        return [loc] if loc is not None and loc[1] else []
    if mask.layout == _RSP_GHOST:
        loc = _rsp_ghost_ranges(data, recs)
        return [loc] if loc is not None and loc[1] else []
    if mask.layout == _RSP_SCALARS:
        loc = _rsp_scalar_ranges(data, recs, mask.rsp_scalars, mask.rsp_when)
        return [loc] if loc is not None and loc[1] else []
    if mask.layout == _UNFORMATTED:
        lo = (mask.word - 1) * _WORD_BYTES
        hi = lo + _WORD_BYTES
        target_len = mask.record_words * _WORD_BYTES
        return [
            (irec, [(lo, hi)])
            for irec, (_, length) in enumerate(recs)
            if length == target_len
        ]
    return []


def applicable_masks(
    relpath: str,
    ref_bytes: bytes,
    run_bytes: bytes,
    masks: Sequence[ArtifactMask],
    *,
    case: str | None = None,
) -> tuple[str, ...]:
    """Return sorted ``mask_id`` values that target at least one byte/cell.

    Used by stale-mask reporting so only masks whose layout, ``when`` guards,
    table columns, and zone bounds genuinely cover ``(relpath, ref_bytes)``
    are tracked as applicable.
    """
    active = [m for m in masks if m.applies_to(relpath, case=case)]
    if not active:
        return ()
    applicable: set[str] = set()
    text_masks = [m for m in active if m.layout == _MESA_TEXT_TABLE]
    if text_masks:
        prep = _prepare_text_table(ref_bytes, run_bytes, text_masks)
        if prep is not None:
            applicable.update(m.mask_id for m, _ in prep.mask_targets)
    bin_masks = [m for m in active if m.layout != _MESA_TEXT_TABLE]
    if bin_masks:
        ref_recs = _records(ref_bytes)
        run_recs = _records(run_bytes)
        if ref_recs is not None and ref_recs == run_recs:
            for mask in bin_masks:
                if _resolve_binary_mask_ranges(ref_bytes, ref_recs, mask):
                    applicable.add(mask.mask_id)
    return tuple(sorted(applicable))


def apply_text_table_masks(
    relpath: str,
    ref_bytes: bytes,
    run_bytes: bytes,
    masks: Sequence[ArtifactMask],
    *,
    case: str | None = None,
) -> tuple[bytes, dict[str, int]] | None:
    """Replace masked ``mesa_text_table`` cells in ``run_bytes`` with reference.

    Preserves line count, line endings, line width, line 3 header values, and
    every unmasked column/row byte-for-byte so ``provenance_skips`` and
    remainder checks compose cleanly. Returns ``None`` when no text-table
    mask applies or either file is not a matching MESA text table.
    """
    active = [
        m
        for m in masks
        if m.layout == _MESA_TEXT_TABLE and m.applies_to(relpath, case=case)
    ]
    if not active:
        return None
    prep = _prepare_text_table(ref_bytes, run_bytes, active)
    if prep is None:
        return None
    if not prep.mask_targets:
        return run_bytes, {}

    out_lines = [body + eol for body, eol in prep.run_parts]
    hidden: collections.Counter[str] = collections.Counter()
    for idx in range(6, len(prep.ref_parts)):
        ref_b, eol = prep.ref_parts[idx]
        run_b, _ = prep.run_parts[idx]
        if ref_b == run_b:
            continue
        z = prep.row_zones[idx - 6]
        row_masks = [
            (m, cols)
            for m, cols in prep.mask_targets
            if _zone_matches(z, prep.nz, m.zones)
        ]
        if not row_masks:
            continue
        patched = _mask_table_row(
            ref_b, run_b, prep.ncols, prep.zone_col, row_masks
        )
        if patched is None:
            continue
        new_body, row_hidden = patched
        out_lines[idx] = new_body + eol
        hidden.update(row_hidden)
    return "".join(out_lines).encode("utf-8"), dict(sorted(hidden.items()))


def equal_under_masks(
    relpath: str,
    ref_bytes: bytes,
    run_bytes: bytes,
    masks: Sequence[ArtifactMask],
    *,
    case: str | None = None,
) -> dict[str, int] | None:
    """Compare two files with declared words or table cells skipped.

    Args:
        relpath: Case-relative path of the artifact.
        ref_bytes: MESA reference file.
        run_bytes: SPYRES file.
        masks: Declared masks; those not covering ``relpath`` (and
            ``case``, when scoped) are ignored.
        case: Optional ``suite/case`` (or ``case``) identifier for masks
            that declare a ``case`` filter.

    Returns:
        ``None`` when no mask covers the file, either file is not in the
        mask's layout, the structure differs, or any unmasked byte differs.
        Otherwise the number of masked words or cells that differed, by
        mask id (only masks that hid a difference are listed).
    """
    active = [m for m in masks if m.applies_to(relpath, case=case)]
    if not active:
        return None
    text_masks = [m for m in active if m.layout == _MESA_TEXT_TABLE]
    if text_masks:
        applied = apply_text_table_masks(
            relpath, ref_bytes, run_bytes, text_masks, case=case
        )
        if applied is not None:
            patched_run, text_hidden = applied
            return text_hidden if patched_run == ref_bytes else None
        if len(text_masks) == len(active):
            return None
    ref_recs = _records(ref_bytes)
    run_recs = _records(run_bytes)
    if ref_recs is None or ref_recs != run_recs:
        return None
    hidden: collections.Counter[str] = collections.Counter()
    by_rec: dict[int, list[tuple[str, list[tuple[int, int]]]]] = (
        collections.defaultdict(list)
    )
    for mask in active:
        if mask.layout == _MESA_TEXT_TABLE:
            continue
        for rec_idx, ranges in _resolve_binary_mask_ranges(
            ref_bytes, ref_recs, mask
        ):
            by_rec[rec_idx].append((mask.mask_id, ranges))
    for irec, (start, length) in enumerate(ref_recs):
        ref_rec = bytearray(ref_bytes[start : start + length])
        run_rec = bytearray(run_bytes[start : start + length])
        for mask_id, ranges in by_rec.get(irec, ()):
            for lo, hi in ranges:
                for w in range(lo, hi, _WORD_BYTES):
                    if (
                        ref_rec[w : w + _WORD_BYTES]
                        != run_rec[w : w + _WORD_BYTES]
                    ):
                        hidden[mask_id] += 1
                run_rec[lo:hi] = ref_rec[lo:hi]
        if ref_rec != run_rec:
            return None
    # Markers sit at the same offsets in both files (equal record lists), so
    # the bytes outside the payloads are the markers themselves.
    return dict(sorted(hidden.items()))
