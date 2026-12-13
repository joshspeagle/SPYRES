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
"""

from __future__ import annotations

import collections
import dataclasses
import fnmatch
import pathlib
import re
import struct
import tomllib
from collections.abc import Sequence

_UNFORMATTED = "fortran_unformatted"
_STAR_PHOTO = "mesa_star_photo"
_RSP_GHOST = "mesa_rsp_photo_ghost_cells"
_RSP_SCALARS = "mesa_rsp_photo_scalars"
_LAYOUTS: frozenset[str] = frozenset(
    {_UNFORMATTED, _STAR_PHOTO, _RSP_GHOST, _RSP_SCALARS}
)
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
            ``mesa_rsp_photo_ghost_cells`` or ``mesa_rsp_photo_scalars``.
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

    def applies_to(self, relpath: str) -> bool:
        """Return whether the mask covers the file at ``relpath``."""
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


def load_artifact_masks(path: pathlib.Path) -> tuple[ArtifactMask, ...]:
    """Load and validate the declared mask list.

    Args:
        path: ``artifact_masks.toml``.

    Returns:
        The masks in file order.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If an entry is incomplete, repeats an id, names an
            unknown layout, has a word outside its record, or lacks an
            ``#NNN`` issue.
    """
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    masks: list[ArtifactMask] = []
    seen: set[str] = set()
    for idx, entry in enumerate(raw.get("masks", ())):
        where = f"{path.name} masks[{idx}]"
        try:
            layout = str(entry["layout"])
            photo = layout == _STAR_PHOTO
            rsp_scalars_layout = layout == _RSP_SCALARS
            no_words = layout in (_STAR_PHOTO, _RSP_GHOST, _RSP_SCALARS)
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


def equal_under_masks(
    relpath: str,
    ref_bytes: bytes,
    run_bytes: bytes,
    masks: Sequence[ArtifactMask],
) -> dict[str, int] | None:
    """Compare two files with the declared words of ``relpath`` skipped.

    Args:
        relpath: Case-relative path of the artifact.
        ref_bytes: MESA reference file.
        run_bytes: SPYRES file.
        masks: Declared masks; those not covering ``relpath`` are ignored.

    Returns:
        ``None`` when no mask covers the file, either file is not in the
        mask's layout, the record structure differs, or any unmasked byte
        differs. Otherwise the number of masked words that differed, by
        mask id (only masks that hid a difference are listed).
    """
    active = [m for m in masks if m.applies_to(relpath)]
    if not active:
        return None
    ref_recs = _records(ref_bytes)
    run_recs = _records(run_bytes)
    if ref_recs is None or ref_recs != run_recs:
        return None
    hidden: collections.Counter[str] = collections.Counter()
    photo_ranges: dict[str, tuple[int, list[tuple[int, int]]]] = {}
    for mask in active:
        # A file the pattern matches that is not a star photo (a binary
        # photo, say) is compared without this mask.
        if mask.layout == _STAR_PHOTO:
            loc = _photo_word_ranges(
                ref_bytes, ref_recs, mask.photo_arrays, mask.photo_when
            )
        elif mask.layout == _RSP_GHOST:
            loc = _rsp_ghost_ranges(ref_bytes, ref_recs)
        elif mask.layout == _RSP_SCALARS:
            loc = _rsp_scalar_ranges(
                ref_bytes, ref_recs, mask.rsp_scalars, mask.rsp_when
            )
        else:
            continue
        if loc is not None:
            photo_ranges[mask.mask_id] = loc
    for irec, (start, length) in enumerate(ref_recs):
        ref_rec = bytearray(ref_bytes[start : start + length])
        run_rec = bytearray(run_bytes[start : start + length])
        for mask in active:
            if mask.layout in (_STAR_PHOTO, _RSP_GHOST, _RSP_SCALARS):
                if mask.mask_id not in photo_ranges:
                    continue
                rec_idx, ranges = photo_ranges[mask.mask_id]
                if irec != rec_idx:
                    continue
                for lo, hi in ranges:
                    for w in range(lo, hi, _WORD_BYTES):
                        if (
                            ref_rec[w : w + _WORD_BYTES]
                            != run_rec[w : w + _WORD_BYTES]
                        ):
                            hidden[mask.mask_id] += 1
                    run_rec[lo:hi] = ref_rec[lo:hi]
                continue
            if length != mask.record_words * _WORD_BYTES:
                continue
            lo = (mask.word - 1) * _WORD_BYTES
            hi = lo + _WORD_BYTES
            if ref_rec[lo:hi] != run_rec[lo:hi]:
                hidden[mask.mask_id] += 1
                run_rec[lo:hi] = ref_rec[lo:hi]
        if ref_rec != run_rec:
            return None
    # Markers sit at the same offsets in both files (equal record lists), so
    # the bytes outside the payloads are the markers themselves.
    return dict(sorted(hidden.items()))
