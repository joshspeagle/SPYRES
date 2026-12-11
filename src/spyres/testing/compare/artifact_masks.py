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

The only supported layout is ``fortran_unformatted``: a gfortran sequential
unformatted file in which each record is a 4-byte little-endian length
marker, the payload, and the same marker again. A mask names the number of
``float64`` words in the records it applies to and the 1-based word to skip
in each of them.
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

_LAYOUTS: frozenset[str] = frozenset({"fortran_unformatted"})
_ISSUE_RE = re.compile(r"^#\d+$")
_WORD_BYTES = 8
_MARKER_BYTES = 4


@dataclasses.dataclass(frozen=True)
class ArtifactMask:
    """One declared word location skipped in a declared artifact file.

    Attributes:
        mask_id: Short identifier reported in the case table.
        file: ``fnmatch`` pattern matched against the file name.
        layout: File layout; only ``fortran_unformatted``.
        record_words: Number of ``float64`` words in the records masked.
        word: 1-based word skipped in each such record.
        reason: Why upstream's value cannot be reproduced.
        issue: Issue recording the mask (``#NNN``).
    """

    mask_id: str
    file: str
    layout: str
    record_words: int
    word: int
    reason: str
    issue: str

    def applies_to(self, relpath: str) -> bool:
        """Return whether the mask covers the file at ``relpath``."""
        return fnmatch.fnmatchcase(
            pathlib.PurePosixPath(relpath).name, self.file
        )


def default_masks_path(repo_root: pathlib.Path) -> pathlib.Path:
    """Return the declared mask list under ``repo_root``."""
    return repo_root / "benchmarks" / "history_harness" / "artifact_masks.toml"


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
            mask = ArtifactMask(
                mask_id=str(entry["id"]),
                file=str(entry["file"]),
                layout=str(entry["layout"]),
                record_words=int(entry["record_words"]),
                word=int(entry["word"]),
                reason=str(entry["reason"]).strip(),
                issue=str(entry["issue"]),
            )
        except KeyError as exc:
            raise ValueError(f"{where}: missing key {exc}") from exc
        if mask.mask_id in seen:
            raise ValueError(f"{where}: duplicate id {mask.mask_id!r}")
        seen.add(mask.mask_id)
        if mask.layout not in _LAYOUTS:
            raise ValueError(f"{where}: unknown layout {mask.layout!r}")
        if mask.record_words < 1 or not 1 <= mask.word <= mask.record_words:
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
    for start, length in ref_recs:
        ref_rec = bytearray(ref_bytes[start : start + length])
        run_rec = bytearray(run_bytes[start : start + length])
        for mask in active:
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
