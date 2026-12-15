# SPDX-License-Identifier: GPL-3.0-or-later
"""Upstream's photo-restart check and SPYRES's restart instrument.

MESA's test suite runs each case twice (``star/test_suite/each_test_run``,
the same script for ``binary`` and ``astero``). ``check_run`` (lines
208-278) runs ``./rn`` and records ``md5sum`` of the final model named by
the third ``do_one`` argument of ``do1_test_source`` in ``checks.md5``.
``check_restart`` (lines 131-205) then reads the fourth argument, the
restart photo:

* ``skip``: no restart;
* ``auto``: the antepenultimate photo, the third newest file in
  ``photos/`` by modification time (``antepenultimate_photo``, lines
  118-129; for ``binary`` the third newest ``b_*`` file without its
  ``b_`` prefix);
* any other value (for example ``x150``): that photo.

It deletes the final model, runs ``./re <photo>``, which restarts the last
``do_one`` inlist (the ``inlist`` the last stage copied) from the photo,
and runs ``./ck``, which requires ``md5sum -c checks.md5`` to pass
(``star/test_suite/test_suite_helpers``, ``check_one``): the restarted
run's final model must match the uninterrupted run's byte for byte.

SPYRES's restart instrument (:func:`run_photo_restart_case` and
:func:`compare_restart`) restarts the final ``star`` stage or ``binary``
case from MESA's stored photo via ``trace_star_photo_restart`` or
``trace_binary_photo_restart``, prefers the exact ``upstream_restart_photo``
recorded by ``capture_mesa_artifacts.py`` in ``artifacts_manifest.json``
when available, uses header/history-bracket photo selection ONLY as an
explicitly flagged interim heuristic for ``mesa-artifacts-v1`` bundles
until ``mesa-artifacts-v2`` bundles carry ``upstream_restart_photo``
(``#1756``), stages cold-run generated ``nets/`` exclusively from SPYRES's
own cold run (never from MESA's artifact directory) after gating them
byte-identical to MESA reference ``nets/*.net``, checks termination code
and stage step count against upstream, deletes any pre-existing target
``final_model``, errors if the restarted run does not write
``final_model``, and verifies that ``final_model``, post-photo
``history.data`` / ``binary_history.data``, and binary component
``LOGS1``/``LOGS2`` ``history.data`` match MESA's uninterrupted run row
for row and byte for byte.

Equivalence chain: SPYRES restarts from MESA's stored photo and compares its
restarted final model and post-photo histories against uninterrupted MESA.
Upstream's ``check_restart`` instead checks self-consistency (own photo
to own restart equals own uninterrupted). The two establish the same
property only when SPYRES's own cold-run photos are gated identical to
MESA's in the declared-artifact gate; therefore the restart instrument
explicitly asserts that the restart photo and any cold-run ``nets/*.net``
files were compared and passed against MESA and never reports ``pass``
otherwise.
"""

from __future__ import annotations

import dataclasses
import io
import itertools
import json
import logging
import math
import pathlib
import shlex
import struct
from collections.abc import Mapping, Sequence
from typing import Any, BinaryIO, Literal

from spyres.testing.compare import declared_artifacts

_LOGGER = logging.getLogger(__name__)
_SECYER = 3.15576e7
# MESA star photo record 1 (`photo_version`, int32) = 4+4+4 = 12 B,
# record 2 (`species`, int32) = 4+4+4 = 12 B, and record 3 has a 508 B payload
# (`star/private/photo_out.f90:87-105`, ending with 256-char
# `revised_net_name`), i.e. 4+508+4 = 516 B total record size, making
# 12 + 12 + (4 + 508 + 4) = 540 B for records 1..3.
# MESA binary photo record 1 (`binary_photo_version`, int32) = 12 B and
# record 2 has a 1544 B payload (`binary/private/binary_photos.f90:85-134`,
# trailing `ixtra`/`xtra`/`lxtra` pairs), i.e. 4+1544+4 = 1552 B total record
# size, making 12 + 1552 = 1564 B for records 1..2.
# Records are read dynamically from the open stream via their 4-byte markers,
# bounded by `_MAX_HEADER_RECORD_BYTES` against corrupt files.
_MAX_HEADER_RECORD_BYTES = 1024 * 1024

INTERIM_V1_NOTE = (
    "Header/history-bracket selection is an interim heuristic for "
    "mesa-artifacts-v1 bundles until mesa-artifacts-v2 bundles carry "
    "upstream_restart_photo (#1756)."
)

__all__ = [
    "INTERIM_V1_NOTE",
    "UNSUPPORTED_REASON",
    "PhotoSelection",
    "RestartCheck",
    "RestartDirective",
    "antepenultimate_photo",
    "check_status",
    "compare_restart",
    "format_photo_restart_log_line",
    "load_manifest_restart_photo",
    "load_restart_directives",
    "parse_do1_test_source",
    "resolve_restart_photo",
    "resolve_restart_photo_with_source",
    "resolve_restart_references",
    "select_restart_photo",
    "verify_cold_run_nets",
    "verify_restart_photo_artifact",
]

#: Legacy diagnostic message used by :func:`check_status` when no runner runs.
UNSUPPORTED_REASON = (
    "SPYRES has no restart-from-photo stage runner (the counterpart of "
    "upstream's ./re): every stage starts from its inlist's model with "
    "restart = false"
)


@dataclasses.dataclass(frozen=True)
class RestartDirective:
    """One ``do_one`` line of a suite's ``do1_test_source``.

    Attributes:
        case: Case directory name.
        final_model: Model whose checksum the restart must reproduce, or
            ``"skip"``.
        photo: Restart photo: ``"auto"``, ``"skip"``, a photo name, or
            ``""`` when the line gives none (upstream then prints a warning
            and does not restart).
    """

    case: str
    final_model: str
    photo: str

    @property
    def restarts(self) -> bool:
        """Return whether upstream restarts this case from a photo."""
        return self.photo not in ("", "skip")


@dataclasses.dataclass(frozen=True)
class RestartCheck:
    """Result of the photo-restart check of one case.

    Attributes:
        status: ``"unknown"``, ``"not restarted upstream"``,
            ``"no reference yet"``, ``"unsupported"``,
            ``"diagnostic (N controls ignored)"``, ``"pass"``, or ``"fail"``.
        photo: The photo upstream restarts from.
        photo_source: Exact selection rule recorded for the restart photo
            (e.g., ``"manifest:upstream_restart_photo"``, ``"explicit:<name>"``,
            ``"v1_interim:mtime"``, ``"v1_interim:stage_history_exact"``,
            ``"v1_interim:stage_history_bracket"``, ``"fallback:*"``, or
            ``""``).
        photo_selection_meta: Structured selection metadata dictionary with
            exact rule, interim ``mesa-artifacts-v1`` note (``#1756``),
            final-stage candidate counts, and fallback diagnostic if rejected.
        reason: Why the check did not pass, or did not run.
        elapsed_sec: Optional wall-clock duration of the restart run in seconds.
        photo_model_number: Optional ``model_number`` carried by the photo.
        remaining_rows: Optional number of history rows written after the photo.
        controls_ignored: Whether strict validation rejected unsupported
            controls and ran with ``allow_unsupported_controls=True``.
        n_controls_ignored: Number of unsupported controls/sections ignored.
        strict_rejection: Strict control rejection error message, if any.
        observed_termination: Termination code returned by the restarted run.
        required_termination: Manifest required termination expression.
        termination_matches: Whether restarted termination satisfied manifest.
        steps_taken: Restarted stage steps completed after the photo.
        expected_steps: Expected restarted steps from upstream stage counts.
        artifact_verified: Whether the restart photo and any cold-run
            ``nets/*.net`` passed declared-artifact parity checks.
        component_rows: Post-photo row counts compared in binary component logs.
    """

    status: str
    photo: str = ""
    photo_source: str = ""
    photo_selection_meta: dict[str, Any] | None = None
    reason: str = ""
    elapsed_sec: float | None = None
    photo_model_number: int | None = None
    remaining_rows: int | None = None
    controls_ignored: bool = False
    n_controls_ignored: int = 0
    strict_rejection: str = ""
    observed_termination: str = ""
    required_termination: str = ""
    termination_matches: bool | None = None
    steps_taken: int | None = None
    expected_steps: int | None = None
    artifact_verified: bool | None = None
    component_rows: dict[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON form written to ``case_result`` rows."""
        out: dict[str, Any] = {"status": self.status, "photo": self.photo}
        if self.photo_source:
            out["photo_source"] = self.photo_source
        if self.photo_selection_meta is not None:
            out["photo_selection"] = dict(self.photo_selection_meta)
        if self.reason:
            out["reason"] = self.reason
        if self.elapsed_sec is not None:
            out["elapsed_sec"] = round(self.elapsed_sec, 4)
        if self.photo_model_number is not None:
            out["photo_model_number"] = self.photo_model_number
        if self.remaining_rows is not None:
            out["remaining_rows"] = self.remaining_rows
        if self.controls_ignored:
            out["controls_ignored"] = True
            out["n_controls_ignored"] = self.n_controls_ignored
        if self.strict_rejection:
            out["strict_rejection"] = self.strict_rejection
        if self.observed_termination:
            out["observed_termination"] = self.observed_termination
        if self.required_termination:
            out["required_termination"] = self.required_termination
        if self.termination_matches is not None:
            out["termination_matches"] = self.termination_matches
        if self.steps_taken is not None:
            out["steps_taken"] = self.steps_taken
        if self.expected_steps is not None:
            out["expected_steps"] = self.expected_steps
        if self.artifact_verified is not None:
            out["artifact_verified"] = self.artifact_verified
        if self.component_rows is not None:
            out["component_rows"] = dict(self.component_rows)
        return out


def parse_do1_test_source(text: str) -> dict[str, RestartDirective]:
    """Parse the ``do_one`` lines of a ``do1_test_source`` file.

    Args:
        text: File contents. Comment lines and lines other than ``do_one``
            calls are ignored.

    Returns:
        ``{case: directive}``.
    """
    out: dict[str, RestartDirective] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("do_one "):
            continue
        words = shlex.split(stripped)
        args = [*words[1:], "", "", ""]
        out[args[0]] = RestartDirective(
            case=args[0], final_model=args[2], photo=args[3]
        )
    return out


def load_restart_directives(
    mesa_dir: pathlib.Path, suite: str
) -> dict[str, RestartDirective]:
    """Read ``<mesa_dir>/<suite>/test_suite/do1_test_source``.

    Returns:
        ``{case: directive}``.

    Raises:
        FileNotFoundError: The suite has no ``do1_test_source``, so which
            cases upstream restarts is not known.
    """
    path = mesa_dir / suite / "test_suite" / "do1_test_source"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: upstream's restart photos are unknown"
        )
    return parse_do1_test_source(path.read_text(encoding="utf-8"))


def antepenultimate_photo(
    photo_dir: pathlib.Path, *, binary: bool = False
) -> str | None:
    """Return the photo upstream's ``auto`` restarts from.

    Args:
        photo_dir: The case's ``photos/`` directory.
        binary: Pick among ``b_*`` files and drop the prefix, as upstream
            does for the ``binary`` suite.

    Returns:
        The third newest file by modification time (``ls -t * | head -3 |
        tail -1``), the oldest one when there are fewer than three, or
        ``None`` when there is none.
    """
    if not photo_dir.is_dir():
        return None
    files = [
        p
        for p in photo_dir.iterdir()
        if p.is_file() and (not binary or p.name.startswith("b_"))
    ]
    if not files:
        return None
    files.sort(key=lambda p: (-p.stat().st_mtime_ns, p.name))
    name = files[min(2, len(files) - 1)].name
    return name.removeprefix("b_") if binary else name


def _read_fortran_records_stream(
    fh: BinaryIO,
    count: int,
    *,
    max_record_bytes: int = _MAX_HEADER_RECORD_BYTES,
) -> list[bytes] | None:
    """Read ``count`` Fortran sequential unformatted records from ``fh``.

    Reads each leading 4-byte little-endian signed length marker ``<i``, reads
    that exact payload length dynamically from the open stream, and verifies
    that the trailing 4-byte record marker matches and stays within
    ``[0, max_record_bytes]``.
    """
    out: list[bytes] = []
    for _ in range(count):
        head = fh.read(4)
        if len(head) != 4:
            return None
        (size,) = struct.unpack("<i", head)
        if size < 0 or size > max_record_bytes:
            return None
        payload = fh.read(size)
        if len(payload) != size:
            return None
        tail_raw = fh.read(4)
        if len(tail_raw) != 4:
            return None
        (tail,) = struct.unpack("<i", tail_raw)
        if tail != size:
            return None
        out.append(payload)
    return out


def _read_fortran_records(raw: bytes, count: int) -> list[bytes] | None:
    """Read up to ``count`` sequential Fortran records from ``raw``."""
    return _read_fortran_records_stream(io.BytesIO(raw), count)


def _read_photo_model_and_time(
    path: pathlib.Path, *, binary: bool = False
) -> tuple[int, float] | None:
    """Read ``(model_number, age_yr)`` from a MESA star or binary photo."""
    try:
        with path.open("rb") as fh:
            if binary:
                recs = _read_fortran_records_stream(fh, 2)
                if recs is None or len(recs[0]) != 4 or len(recs[1]) < 24:
                    return None
                age_yr, _age_old, mnum, _mnum_old = struct.unpack_from(
                    "<2d2i", recs[1], 0
                )
                age_f = float(age_yr)
                if not math.isfinite(age_f):
                    return None
                return int(mnum), age_f
            recs = _read_fortran_records_stream(fh, 3)
            if (
                recs is None
                or len(recs[0]) != 4
                or len(recs[1]) != 4
                or len(recs[2]) < 148
            ):
                return None
            (mnum,) = struct.unpack_from("<i", recs[2], 80)
            (time_sec,) = struct.unpack_from("<d", recs[2], 140)
            age_yr = float(time_sec) / _SECYER
            if not math.isfinite(age_yr):
                return None
            return int(mnum), age_yr
    except OSError:
        return None


def _age_tolerance(age_yr: float) -> float:
    """Return relative comparison tolerance in yr for ``star_age``."""
    return 1.0e-9 * abs(age_yr) if age_yr != 0.0 else 1.0e-30


def _history_model_and_age_rows(
    history_path: pathlib.Path | None,
) -> list[tuple[int, float]] | None:
    """Return ``[(model_number, star_age_yr), ...]`` from ``history_path``."""
    if history_path is None or not history_path.is_file():
        return None
    try:
        lines = history_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
    except OSError:
        return None
    if len(lines) < 7:
        return None
    names = lines[5].split()
    try:
        col_m = names.index("model_number")
    except ValueError:
        return None
    col_age = (
        names.index("star_age")
        if "star_age" in names
        else (names.index("age") if "age" in names else -1)
    )
    if col_age < 0:
        return None
    rows: list[tuple[int, float]] = []
    try:
        for ln in lines[6:]:
            parts = ln.split()
            if not parts:
                continue
            rows.append((int(float(parts[col_m])), float(parts[col_age])))
    except (IndexError, ValueError):
        return None
    return rows or None


def _photo_match_kind(
    mnum: int,
    age_yr: float,
    rows: Sequence[tuple[int, float]],
) -> Literal["exact", "bracket"] | None:
    """Return ``"exact"`` or ``"bracket"`` if ``(mnum, age_yr)`` fits rows."""
    first_mnum = min(m for m, _ in rows)
    max_mnum = max(m for m, _ in rows)
    if mnum < first_mnum or mnum > max_mnum:
        return None
    exact_matches = [a_i for m_i, a_i in rows if m_i == mnum]
    if exact_matches:
        if any(
            abs(age_yr - a_i) <= _age_tolerance(a_i) for a_i in exact_matches
        ):
            return "exact"
        return None
    for (m_lo, a_lo), (m_hi, a_hi) in itertools.pairwise(rows):
        if m_lo < mnum < m_hi:
            lo_a, hi_a = (a_lo, a_hi) if a_lo <= a_hi else (a_hi, a_lo)
            tol_lo = _age_tolerance(lo_a)
            tol_hi = _age_tolerance(hi_a)
            if (lo_a - tol_lo) <= age_yr <= (hi_a + tol_hi):
                return "bracket"
    return None


def _photo_matches_history_rows(
    mnum: int,
    age_yr: float,
    rows: Sequence[tuple[int, float]],
) -> bool:
    """Return whether ``(mnum, age_yr)`` lies on the history trajectory."""
    return _photo_match_kind(mnum, age_yr, rows) is not None


@dataclasses.dataclass(frozen=True)
class PhotoSelection:
    """Explicit outcome of selecting one restart photo and its exact rule.

    Header/history-bracket selection is strictly an interim heuristic for
    ``mesa-artifacts-v1`` bundles until ``mesa-artifacts-v2`` bundles carry
    ``upstream_restart_photo`` (``#1756``). Disallowed fallbacks (such as
    ``fallback:mnum_bounded``, ``fallback:upper_bounded``,
    ``fallback:unbounded``, ``fallback:mod_header_bounded``,
    ``fallback:unbounded_mtime``, ``fallback:unparsed_name``, or
    ``fallback:final_stage_lt3_photos``) always set ``is_fallback=True`` and
    ``photo=None`` so the harness never executes or passes on a silent guess.

    Attributes:
        photo: Chosen restart photo stem (without ``b_`` for binary), or
            ``None`` when selection failed or requires a disallowed fallback.
        model_number: Photo ``model_number`` decoded from the Fortran header.
        selection_rule: Exact rule string identifying how ``photo`` was
            chosen or why selection failed.
        interim_v1_heuristic: ``True`` when the ``auto`` heuristic for
            ``mesa-artifacts-v1`` bundles was invoked (clean or failed).
        is_fallback: ``True`` when selection failed or encountered a
            disallowed silent fallback branch.
        failure_reason: Explicit diagnostic explanation when ``is_fallback``.
        fallback_candidate: Photo name that an unsafe fallback would have
            guessed, recorded solely for diagnostics.
        total_photos: Total photo files scanned in ``photo_dir``.
        final_stage_photos: Count of photos verified on the final stage's
            history trajectory.
        interim_note: Human-readable ``mesa-artifacts-v1`` heuristic note
            (``INTERIM_V1_NOTE`` when ``interim_v1_heuristic`` else ``""``).
    """

    photo: str | None
    model_number: int | None
    selection_rule: str
    interim_v1_heuristic: bool = False
    is_fallback: bool = False
    failure_reason: str = ""
    fallback_candidate: str | None = None
    total_photos: int = 0
    final_stage_photos: int = 0
    interim_note: str = ""

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize selection details for JSON output and structured logs."""
        out: dict[str, Any] = {
            "photo": self.photo or "",
            "selection_rule": self.selection_rule,
            "interim_v1_heuristic": self.interim_v1_heuristic,
            "is_fallback": self.is_fallback,
        }
        if self.model_number is not None:
            out["model_number"] = self.model_number
        if self.total_photos > 0 or self.final_stage_photos > 0:
            out["total_photos"] = self.total_photos
            out["final_stage_photos"] = self.final_stage_photos
        if self.interim_note:
            out["interim_note"] = self.interim_note
        if self.fallback_candidate:
            out["fallback_candidate"] = self.fallback_candidate
        if self.failure_reason:
            out["failure_reason"] = self.failure_reason
        return out


def _clean_photo_name(path: pathlib.Path, *, binary: bool) -> str:
    return path.name.removeprefix("b_") if binary else path.name


def _log_photo_selection(case_label: str, sel: PhotoSelection) -> None:
    label = case_label or "<case>"
    level = logging.WARNING if sel.is_fallback else logging.INFO
    msg = (
        "photo_restart.select case=%s photo=%s rule=%s interim_v1=%s "
        "is_fallback=%s final_stage_photos=%d/%d"
    )
    args: tuple[Any, ...] = (
        label,
        sel.photo or "<none>",
        sel.selection_rule,
        sel.interim_v1_heuristic,
        sel.is_fallback,
        sel.final_stage_photos,
        sel.total_photos,
    )
    if sel.failure_reason:
        msg += " reason=%s"
        args = (*args, sel.failure_reason)
    elif sel.interim_v1_heuristic:
        msg += " note=%s"
        args = (*args, INTERIM_V1_NOTE)
    _LOGGER.log(level, msg, *args)


def format_photo_restart_log_line(
    suite: str,
    case: str,
    chk: RestartCheck,
) -> str:
    """Format a structured summary line for one restarted case."""
    photo_disp = chk.photo or "<none>"
    rule_disp = chk.photo_source or "<unspecified>"
    parts = [
        f"case={suite}/{case}",
        f"status={chk.status}",
        f"photo={photo_disp}",
        f"rule={rule_disp}",
    ]
    if chk.photo_selection_meta and chk.photo_selection_meta.get(
        "interim_v1_heuristic"
    ):
        parts.append("interim=v1_until_v2(#1756)")
    if chk.reason:
        parts.append(f"reason={chk.reason}")
    return " ".join(parts)


def select_restart_photo(
    directive: RestartDirective,
    photo_dir: pathlib.Path,
    *,
    binary: bool = False,
    full_history_path: pathlib.Path | None = None,
    full_model_path: pathlib.Path | None = None,
    manifest_photo: str | None = None,
    has_manifest_photo: bool = False,
    case_label: str = "",
) -> PhotoSelection:
    """Resolve restart photo + exact rule without silent fallbacks.

    When ``has_manifest_photo`` is ``True`` (``mesa-artifacts-v2+`` bundle),
    uses ``upstream_restart_photo`` directly under rule
    ``"manifest:upstream_restart_photo"``. When ``directive.photo`` names an
    explicit photo, uses ``"explicit:<name>"``. For ``"auto"`` directives on
    ``mesa-artifacts-v1`` bundles, header/history-bracket selection acts as an
    interim heuristic (``#1756``) and requires all of: valid Fortran photo
    headers (read dynamically), a readable ``full_history_path`` confirming the
    selected photo lies on the final stage's exact or bracketed trajectory, and
    at least 3 final-stage photos. Missing/unbounded trajectories,
    ``mnum_bounded`` / ``upper_bounded`` guesses, unreadable headers, and
    ``<3`` final-stage photos fail loudly with an explicit ``fallback:*`` rule
    and ``photo=None``.
    """
    label = case_label or directive.case

    def _ret(sel: PhotoSelection) -> PhotoSelection:
        _log_photo_selection(label, sel)
        return sel

    if has_manifest_photo:
        return _ret(_select_manifest_photo(photo_dir, manifest_photo, binary))
    if not directive.restarts:
        return _ret(
            PhotoSelection(
                photo=None,
                model_number=None,
                selection_rule="not_restarted",
                failure_reason="case is not restarted upstream",
            )
        )
    if not photo_dir.is_dir():
        is_auto = directive.photo == "auto"
        return _ret(
            PhotoSelection(
                photo=None,
                model_number=None,
                selection_rule="fallback:missing_photo_dir",
                interim_v1_heuristic=is_auto,
                is_fallback=True,
                failure_reason=f"missing reference photo dir {photo_dir}",
                interim_note=INTERIM_V1_NOTE if is_auto else "",
            )
        )
    if directive.photo != "auto":
        return _ret(_select_explicit_photo(photo_dir, directive.photo, binary))
    return _ret(
        _select_v1_auto_photo(
            photo_dir,
            binary=binary,
            full_history_path=full_history_path,
            full_model_path=full_model_path,
        )
    )


def _select_manifest_photo(
    photo_dir: pathlib.Path,
    manifest_photo: str | None,
    binary: bool,
) -> PhotoSelection:
    if not manifest_photo:
        return PhotoSelection(
            photo=None,
            model_number=None,
            selection_rule="fallback:manifest_null_photo",
            is_fallback=True,
            failure_reason=(
                "artifacts_manifest.json sets upstream_restart_photo to "
                "null/empty"
            ),
        )
    if not photo_dir.is_dir():
        return PhotoSelection(
            photo=None,
            model_number=None,
            selection_rule="fallback:missing_photo_dir",
            is_fallback=True,
            fallback_candidate=manifest_photo,
            failure_reason=f"missing reference photo dir {photo_dir}",
        )
    target = photo_dir / (f"b_{manifest_photo}" if binary else manifest_photo)
    if not target.is_file():
        return PhotoSelection(
            photo=None,
            model_number=None,
            selection_rule="fallback:manifest_photo_missing",
            is_fallback=True,
            fallback_candidate=manifest_photo,
            failure_reason=(
                f"manifest upstream_restart_photo {manifest_photo!r} "
                f"missing from {photo_dir}"
            ),
        )
    hdr = _read_photo_model_and_time(target, binary=binary)
    return PhotoSelection(
        photo=manifest_photo,
        model_number=(hdr[0] if hdr is not None else None),
        selection_rule="manifest:upstream_restart_photo",
    )


def _select_explicit_photo(
    photo_dir: pathlib.Path,
    exp_name: str,
    binary: bool,
) -> PhotoSelection:
    target = photo_dir / (f"b_{exp_name}" if binary else exp_name)
    if not target.is_file():
        return PhotoSelection(
            photo=None,
            model_number=None,
            selection_rule="fallback:explicit_missing",
            is_fallback=True,
            fallback_candidate=exp_name,
            failure_reason=(
                f"explicit restart photo {exp_name!r} missing from {photo_dir}"
            ),
        )
    hdr = _read_photo_model_and_time(target, binary=binary)
    return PhotoSelection(
        photo=exp_name,
        model_number=(hdr[0] if hdr is not None else None),
        selection_rule=f"explicit:{exp_name}",
    )


def _v1_fallback(
    rule: str,
    reason: str,
    *,
    total_photos: int = 0,
    final_stage_photos: int = 0,
    fallback_candidate: str | None = None,
) -> PhotoSelection:
    return PhotoSelection(
        photo=None,
        model_number=None,
        selection_rule=rule,
        interim_v1_heuristic=True,
        is_fallback=True,
        failure_reason=reason,
        fallback_candidate=fallback_candidate,
        total_photos=total_photos,
        final_stage_photos=final_stage_photos,
        interim_note=INTERIM_V1_NOTE,
    )


def _select_v1_auto_photo(
    photo_dir: pathlib.Path,
    *,
    binary: bool,
    full_history_path: pathlib.Path | None,
    full_model_path: pathlib.Path | None,
) -> PhotoSelection:
    files = sorted(
        (
            p
            for p in photo_dir.iterdir()
            if p.is_file() and (not binary or p.name.startswith("b_"))
        ),
        key=lambda p: p.name,
    )
    total_photos = len(files)
    if total_photos == 0:
        return _v1_fallback(
            "fallback:empty_photo_dir", f"no restart photos in {photo_dir}"
        )
    if total_photos < 3:
        return _v1_fallback(
            "fallback:final_stage_lt3_photos",
            (
                f"refusing auto photo selection: only {total_photos} photo(s) "
                f"in {photo_dir} (require >= 3 final-stage photos so "
                "each_test_run ls -t | head -3 | tail -1 is well-defined; "
                f"{INTERIM_V1_NOTE})"
            ),
            total_photos=total_photos,
            final_stage_photos=total_photos,
            fallback_candidate=_clean_photo_name(files[-1], binary=binary),
        )

    parsed: list[tuple[pathlib.Path, int, float]] = []
    unparsed: list[pathlib.Path] = []
    for p in files:
        hdr = _read_photo_model_and_time(p, binary=binary)
        if hdr is None:
            unparsed.append(p)
        else:
            parsed.append((p, hdr[0], hdr[1]))
    if unparsed:
        files_desc = sorted(files, key=lambda p: p.name, reverse=True)
        bad_names = ", ".join(p.name for p in unparsed)
        return _v1_fallback(
            "fallback:unparsed_name",
            (
                "unreadable or corrupt Fortran photo header(s) "
                f"[{bad_names}] in {photo_dir}; refusing filename fallback"
            ),
            total_photos=total_photos,
            fallback_candidate=_clean_photo_name(files_desc[2], binary=binary),
        )

    mtimes = [p.stat().st_mtime_ns for p in files]
    mtime_sorted = sorted(files, key=lambda p: (-p.stat().st_mtime_ns, p.name))
    mtime_third = mtime_sorted[2]
    third_ns = mtime_third.stat().st_mtime_ns
    tie_at_third = mtime_sorted[1].stat().st_mtime_ns == third_ns or (
        len(mtime_sorted) > 3 and mtime_sorted[3].stat().st_mtime_ns == third_ns
    )
    use_mtime = len(set(mtimes)) > 1 and not tie_at_third

    if full_history_path is None:
        mod_ok = _mod_header_model_and_age(full_model_path) is not None
        rule = (
            "fallback:mod_header_bounded"
            if mod_ok
            else (
                "fallback:unbounded_mtime"
                if use_mtime
                else "fallback:unbounded"
            )
        )
        opt_cand: str | None = (
            _clean_photo_name(mtime_third, binary=binary) if use_mtime else None
        )
        return _v1_fallback(
            rule,
            (
                "full_history_path is required for mesa-artifacts-v1 auto "
                f"photo selection; refusing {rule} without final-stage "
                f"history verification ({INTERIM_V1_NOTE})"
            ),
            total_photos=total_photos,
            fallback_candidate=opt_cand,
        )

    hist_rows = _history_model_and_age_rows(full_history_path)
    if hist_rows is None:
        return _v1_fallback(
            "fallback:history_unreadable",
            (
                f"unreadable reference history {full_history_path}; "
                "cannot verify final-stage trajectory for v1 auto selection"
            ),
            total_photos=total_photos,
        )

    stage_bounded: list[
        tuple[pathlib.Path, int, float, Literal["exact", "bracket"]]
    ] = []
    stage_by_path: dict[
        pathlib.Path, tuple[int, float, Literal["exact", "bracket"]]
    ] = {}
    for p, mnum, age_yr in parsed:
        kind = _photo_match_kind(mnum, age_yr, hist_rows)
        if kind is not None:
            stage_bounded.append((p, mnum, age_yr, kind))
            stage_by_path[p] = (mnum, age_yr, kind)

    n_stage = len(stage_bounded)
    if n_stage == 0:
        first_mnum = min(m for m, _ in hist_rows)
        max_mnum = max(m for m, _ in hist_rows)
        if any(first_mnum <= m <= max_mnum for _, m, _ in parsed):
            fail_rule = "fallback:mnum_bounded"
        elif any(m <= max_mnum for _, m, _ in parsed):
            fail_rule = "fallback:upper_bounded"
        else:
            fail_rule = "fallback:unbounded"
        return _v1_fallback(
            fail_rule,
            (
                f"no photos in {photo_dir} match final-stage history "
                f"trajectory ({full_history_path}); refusing unsafe "
                f"{fail_rule} fallback ({INTERIM_V1_NOTE})"
            ),
            total_photos=total_photos,
        )

    if use_mtime:
        mtime_name = _clean_photo_name(mtime_third, binary=binary)
        if n_stage < 3:
            return _v1_fallback(
                "fallback:final_stage_lt3_photos",
                (
                    f"final stage has only {n_stage} verified photo(s) "
                    "(require >= 3 to prevent mtime/antepenultimate selection "
                    "from picking an earlier stage)"
                ),
                total_photos=total_photos,
                final_stage_photos=n_stage,
                fallback_candidate=mtime_name,
            )
        if mtime_third not in stage_by_path:
            return _v1_fallback(
                "fallback:mtime_stage_mismatch",
                (
                    f"antepenultimate mtime photo {mtime_name!r} is not on the "
                    f"final-stage trajectory ({full_history_path})"
                ),
                total_photos=total_photos,
                final_stage_photos=n_stage,
                fallback_candidate=mtime_name,
            )
        mnum, _age, _kind = stage_by_path[mtime_third]
        return PhotoSelection(
            photo=mtime_name,
            model_number=mnum,
            selection_rule="v1_interim:mtime",
            interim_v1_heuristic=True,
            is_fallback=False,
            total_photos=total_photos,
            final_stage_photos=n_stage,
            interim_note=INTERIM_V1_NOTE,
        )

    if n_stage < 3:
        stage_sorted = sorted(
            stage_bounded, key=lambda item: (-item[2], -item[1], item[0].name)
        )
        return _v1_fallback(
            "fallback:final_stage_lt3_photos",
            (
                f"final stage has only {n_stage} verified photo(s) in "
                f"{photo_dir} (require >= 3 final-stage photos; "
                f"{INTERIM_V1_NOTE})"
            ),
            total_photos=total_photos,
            final_stage_photos=n_stage,
            fallback_candidate=_clean_photo_name(
                stage_sorted[-1][0], binary=binary
            ),
        )

    stage_bounded.sort(key=lambda item: (-item[2], -item[1], item[0].name))
    picked_path, picked_mnum, _, picked_kind = stage_bounded[2]
    return PhotoSelection(
        photo=_clean_photo_name(picked_path, binary=binary),
        model_number=picked_mnum,
        selection_rule=f"v1_interim:stage_history_{picked_kind}",
        interim_v1_heuristic=True,
        is_fallback=False,
        total_photos=total_photos,
        final_stage_photos=n_stage,
        interim_note=INTERIM_V1_NOTE,
    )


def _mod_header_model_and_age(
    mod_path: pathlib.Path | None,
) -> tuple[int, float] | None:
    """Return ``(model_number, star_age_yr)`` parsed from a MESA ``.mod``."""
    if mod_path is None or not mod_path.is_file():
        return None
    mnum: int | None = None
    age_yr: float | None = None
    try:
        with mod_path.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                if idx > 80:
                    break
                parts = line.split()
                if len(parts) < 2:
                    continue
                if parts[0] == "model_number":
                    mnum = int(parts[1])
                elif parts[0] == "star_age":
                    age_yr = float(parts[1].replace("D", "E").replace("d", "e"))
                if mnum is not None and age_yr is not None:
                    return mnum, age_yr
    except (OSError, ValueError):
        return None
    return None


def load_manifest_restart_photo(
    suite: str,
    case: str,
    ref_roots: Sequence[pathlib.Path],
) -> tuple[bool, str | None]:
    """Read ``upstream_restart_photo`` from ``artifacts_manifest.json``.

    ``capture_mesa_artifacts.py`` records the exact photo name selected by
    ``each_test_run`` into ``artifacts_manifest.json`` (``mesa-artifacts-v2``).
    Earlier ``mesa-artifacts-v1`` bundles omit that key.

    Returns:
        ``(has_manifest_key, photo_name)`` where ``has_manifest_key`` is
        ``True`` if an ``artifacts_manifest.json`` entry in ``ref_roots``
        declares ``"upstream_restart_photo"``.
    """
    for root in ref_roots:
        for cand in (root / "runs" / suite / case, root / suite / case):
            mf_path = cand / "artifacts_manifest.json"
            if not mf_path.is_file():
                continue
            try:
                raw = json.loads(mf_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(raw, dict) and "upstream_restart_photo" in raw:
                val = raw["upstream_restart_photo"]
                if isinstance(val, str) and val.strip():
                    return True, val.strip()
                return True, None
    return False, None


def resolve_restart_photo_with_source(
    directive: RestartDirective,
    photo_dir: pathlib.Path,
    *,
    binary: bool = False,
    full_history_path: pathlib.Path | None = None,
    full_model_path: pathlib.Path | None = None,
    manifest_photo: str | None = None,
    has_manifest_photo: bool = False,
) -> tuple[str | None, int | None, str]:
    """Resolve ``(photo_name, model_number, selection_rule)`` for a restart.

    Delegates to :func:`select_restart_photo` so silent fallback branches return
    ``(None, None, "fallback:<rule>")`` rather than guessing an unverified
    photo. See :func:`select_restart_photo` for full details and the interim
    ``mesa-artifacts-v1`` note (``#1756``).
    """
    sel = select_restart_photo(
        directive,
        photo_dir,
        binary=binary,
        full_history_path=full_history_path,
        full_model_path=full_model_path,
        manifest_photo=manifest_photo,
        has_manifest_photo=has_manifest_photo,
    )
    return sel.photo, sel.model_number, sel.selection_rule


def resolve_restart_photo(
    directive: RestartDirective,
    photo_dir: pathlib.Path,
    *,
    binary: bool = False,
    full_history_path: pathlib.Path | None = None,
    full_model_path: pathlib.Path | None = None,
    manifest_photo: str | None = None,
    has_manifest_photo: bool = False,
) -> tuple[str | None, int | None]:
    """Resolve ``(photo_name, model_number)`` for a MESA restart directive."""
    photo_name, mnum, _ = resolve_restart_photo_with_source(
        directive,
        photo_dir,
        binary=binary,
        full_history_path=full_history_path,
        full_model_path=full_model_path,
        manifest_photo=manifest_photo,
        has_manifest_photo=has_manifest_photo,
    )
    return photo_name, mnum


def resolve_restart_references(
    suite: str,
    case: str,
    directive: RestartDirective,
    ref_roots: Sequence[pathlib.Path],
    full_history_path: pathlib.Path | None,
) -> tuple[pathlib.Path | None, pathlib.Path | None, str]:
    """Locate MESA reference ``(photo_dir, full_model_path, error_reason)``."""
    ref_map = declared_artifacts.discover_reference_artifacts(
        suite, case, ref_roots
    )
    if not ref_map:
        return None, None, f"no reference artifacts found for {suite}/{case}"

    photo_paths = [
        (rel, path) for rel, (kind, path) in ref_map.items() if kind == "photo"
    ]
    preferred_photos = [
        path for rel, path in photo_paths if rel.startswith("photos/")
    ]
    photo_dir = (
        preferred_photos[0].parent
        if preferred_photos
        else (photo_paths[0][1].parent if photo_paths else None)
    )
    if photo_dir is None:
        return None, None, f"no reference photos/ directory for {suite}/{case}"

    target_mod = (
        directive.final_model
        if directive.final_model not in ("", "skip")
        else "final.mod"
    )
    full_mod_item = ref_map.get(target_mod)
    if full_mod_item is None and target_mod != "final.mod":
        full_mod_item = ref_map.get("final.mod")
    if full_mod_item is None:
        mod_candidates = [
            path
            for rel, (kind, path) in ref_map.items()
            if kind == "mod" and "/" not in rel
        ]
        full_mod_path = mod_candidates[0] if len(mod_candidates) == 1 else None
    else:
        full_mod_path = full_mod_item[1]

    if full_mod_path is None or not full_mod_path.is_file():
        return (
            photo_dir,
            None,
            f"missing reference final model {target_mod!r} for {suite}/{case}",
        )
    if full_history_path is None or not full_history_path.is_file():
        return (
            photo_dir,
            full_mod_path,
            f"missing reference full history for {suite}/{case}",
        )
    return photo_dir, full_mod_path, ""


def verify_cold_run_nets(
    ref_map: Mapping[str, tuple[declared_artifacts.ArtifactKind, pathlib.Path]],
    cold_nets_dir: pathlib.Path | None,
    *,
    has_ref_manifest: bool = False,
    artifacts_comparison: declared_artifacts.CaseArtifactsComparison
    | None = None,
) -> str:
    """Gate SPYRES cold-run ``nets/*.net`` against MESA ``nets/*.net``.

    Ensures photo restart uses only SPYRES's own cold-run generated networks
    and fails loudly whenever a case has MESA reference ``nets/*.net`` files
    (e.g., ``star/adjust_net``) and ``cold_nets_dir`` is missing, incomplete,
    contains unexpected ``*.net`` files, or differs by even a single byte from
    MESA's reference ``nets/*.net``.

    Args:
        ref_map: Reference artifact map from
            :func:`declared_artifacts.discover_reference_artifacts`.
        cold_nets_dir: Path to SPYRES's own cold-run ``nets/`` directory, or
            ``None`` when none was produced.
        has_ref_manifest: Whether ``artifacts_manifest.json`` is present for
            the case (so unexpected cold-run ``*.net`` files can also be
            flagged when MESA declared zero ``nets/*.net``).
        artifacts_comparison: Optional declared-artifact comparison summary
            checked for ``extras_output`` parity when reference nets exist.

    Returns:
        Empty string when gated clean, or a non-empty failure reason.
    """
    ref_nets = {
        rel: path
        for rel, (_, path) in ref_map.items()
        if rel.startswith("nets/") and rel.endswith(".net")
    }
    cold_nets: dict[str, pathlib.Path] = {}
    if cold_nets_dir is not None:
        if not cold_nets_dir.is_dir():
            return (
                f"cold_nets_dir {cold_nets_dir} does not exist or is not "
                "a directory"
            )
        for entry in sorted(cold_nets_dir.iterdir()):
            if entry.suffix == ".net" and entry.is_file():
                cold_nets[f"nets/{entry.name}"] = entry
            elif entry.is_symlink() and entry.suffix == ".net":
                return (
                    f"cold_nets_dir contains broken symlink nets/{entry.name}"
                )

    if not ref_nets:
        if has_ref_manifest and cold_nets:
            extra_names = ", ".join(sorted(cold_nets))
            return (
                "unexpected cold-run nets/*.net generated with zero MESA "
                f"reference nets: [{extra_names}]"
            )
        return ""

    if cold_nets_dir is None or not cold_nets:
        want = ", ".join(sorted(ref_nets))
        return (
            f"cold-run nets/ missing or empty (required byte-identical match "
            f"to MESA reference nets: [{want}])"
        )

    missing = [rel for rel in sorted(ref_nets) if rel not in cold_nets]
    if missing:
        return "cold-run nets/ missing MESA reference file(s): " + ", ".join(
            missing
        )
    extra = [rel for rel in sorted(cold_nets) if rel not in ref_nets]
    if extra:
        return (
            "cold-run nets/ has extra file(s) not in MESA reference: "
            + ", ".join(extra)
        )

    for rel in sorted(ref_nets):
        ref_path = ref_nets[rel]
        if not ref_path.is_file():
            return f"missing reference net file {ref_path}"
        cold_bytes = cold_nets[rel].read_bytes()
        ref_bytes = ref_path.read_bytes()
        if cold_bytes != ref_bytes:
            return (
                f"cold-run net {rel} is not byte-identical to MESA reference "
                f"({len(cold_bytes)}B vs {len(ref_bytes)}B)"
            )

    if artifacts_comparison is not None:
        if "extras_output" not in artifacts_comparison.covered_kinds:
            return (
                "declared-artifact comparison did not cover kind "
                "'extras_output' needed for nets/*.net parity"
            )
        ext_counts = artifacts_comparison.counts_by_kind.get(
            "extras_output", {}
        )
        if ext_counts.get("differs", 0) > 0:
            return (
                "declared-artifact comparison recorded differing extras_output "
                "(nets/*.net)"
            )
        if ext_counts.get("missing_run_file", 0) > 0:
            return (
                "declared-artifact comparison recorded missing extras_output "
                "(nets/*.net)"
            )
        if artifacts_comparison.files and not artifacts_comparison.slimmed:
            by_rel = {f.relpath: f for f in artifacts_comparison.files}
            for rel in sorted(ref_nets):
                fcomp = by_rel.get(rel)
                if fcomp is None:
                    return f"reference net {rel} not in compared artifacts"
                if fcomp.status != "identical" or not fcomp.byte_identical:
                    return (
                        f"reference net {rel} failed byte-identical artifact "
                        f"check ({fcomp.diff_category})"
                    )
    return ""


def verify_restart_photo_artifact(
    photo_relpaths: Sequence[str],
    artifacts_comparison: declared_artifacts.CaseArtifactsComparison | None,
    *,
    ref_map: dict[str, tuple[declared_artifacts.ArtifactKind, pathlib.Path]]
    | None = None,
    cold_nets_dir: pathlib.Path | None = None,
    check_cold_nets: bool = False,
    has_ref_manifest: bool = False,
) -> str:
    """Assert the restart photo (and cold-run nets if gated) passed parity.

    Returns ``""`` when every required restart photo relative path is verified
    identical against MESA ``26.4.1`` (up to declared ``artifact_masks.toml``
    masks for uninitialized upstream words) and (when ``check_cold_nets`` and
    ``ref_map`` are provided) SPYRES's cold-run ``nets/*.net`` match MESA byte
    for byte; otherwise returns an explicit failure reason so the restart
    instrument never reports ``pass``.
    """
    if artifacts_comparison is None:
        return (
            "restart photo byte-identity unverified: no artifact comparison "
            "recorded for case (requires --compare-artifacts or baseline "
            "artifacts_comparison)"
        )
    if artifacts_comparison.status == "no_reference":
        return "restart photo artifact comparison has status 'no_reference'"
    if "photo" not in artifacts_comparison.covered_kinds:
        return "restart photo artifact comparison did not cover kind 'photo'"
    if (
        artifacts_comparison.status != "ok"
        or not artifacts_comparison.byte_identical
    ):
        detail = (
            artifacts_comparison.error
            or artifacts_comparison.first_failure_summary()
            or artifacts_comparison.status
        )
        return f"restart photo artifact comparison failed ({detail})"

    photo_counts = artifacts_comparison.counts_by_kind.get("photo", {})
    if photo_counts.get("ref_files", 0) <= 0:
        return "artifact comparison recorded zero reference photos"
    if photo_counts.get("differs", 0) > 0:
        return "artifact comparison recorded differing photos"
    if photo_counts.get("missing_run_file", 0) > 0:
        return "artifact comparison recorded missing run photos"

    if artifacts_comparison.files and not artifacts_comparison.slimmed:
        by_rel = {f.relpath: f for f in artifacts_comparison.files}
        for rel in photo_relpaths:
            fcomp = by_rel.get(rel)
            if fcomp is None:
                return f"restart photo {rel} not in compared artifacts"
            if fcomp.status != "identical":
                return (
                    f"restart photo {rel} failed artifact comparison "
                    f"({fcomp.diff_category})"
                )
    elif ref_map is not None:
        for rel in photo_relpaths:
            if rel not in ref_map:
                return f"restart photo {rel} missing from reference artifacts"
    if check_cold_nets and ref_map is not None:
        net_err = verify_cold_run_nets(
            ref_map,
            cold_nets_dir,
            has_ref_manifest=has_ref_manifest,
            artifacts_comparison=artifacts_comparison,
        )
        if net_err:
            return net_err
    return ""


def _compare_history_after(
    full_history: pathlib.Path,
    restart_history: pathlib.Path,
    photo_model_number: int,
    *,
    label: str = "",
) -> tuple[str | None, int]:
    want = _rows_after(full_history, photo_model_number)
    if not restart_history.is_file():
        if not want:
            return None, 0
        prefix = f"{label} " if label else ""
        return (
            f"{prefix}restart wrote no history file {restart_history.name} "
            f"(expected {len(want)} rows)",
            0,
        )
    got = _rows_after(restart_history, photo_model_number)
    prefix = f"{label} " if label else ""
    for idx, (a, b) in enumerate(zip(want, got, strict=False)):
        if a != b:
            return (
                f"{prefix}history row {idx + 1} after the photo differs",
                len(got),
            )
    if len(want) != len(got):
        return (
            f"{prefix}restart wrote {len(got)} history rows after the photo, "
            f"the uninterrupted run {len(want)}",
            len(got),
        )
    return None, len(got)


def compare_restart(
    full_model: pathlib.Path,
    restart_model: pathlib.Path,
    full_history: pathlib.Path,
    restart_history: pathlib.Path,
    photo_model_number: int,
    *,
    component_histories: Sequence[
        tuple[str, pathlib.Path, pathlib.Path | None, int | None]
    ] = (),
) -> RestartCheck:
    """Compare a restarted run with the uninterrupted run.

    Args:
        full_model: Final model of the uninterrupted run.
        restart_model: Final model of the restarted run.
        full_history: ``history.data`` (or ``binary_history.data``) of the
            uninterrupted run's last stage.
        restart_history: Primary history file the restarted run wrote.
        photo_model_number: Model number of the photo the run restarted from.
        component_histories: Optional ``(name, full_path, restart_path,
            comp_photo_model_number)`` tuples for binary ``LOGS1``/``LOGS2``.

    Returns:
        ``pass`` when the two final models are identical bytes and every
        restarted history matches MESA's rows after the photo model number
        row for row and byte for byte; otherwise ``fail`` with the first
        difference.
    """
    if not restart_model.is_file():
        return RestartCheck("fail", reason="restart wrote no final model")
    if full_model.read_bytes() != restart_model.read_bytes():
        return RestartCheck(
            "fail", reason=f"final model {full_model.name} differs"
        )
    err, n_rows = _compare_history_after(
        full_history, restart_history, photo_model_number
    )
    if err is not None:
        return RestartCheck("fail", reason=err, remaining_rows=n_rows)

    comp_rows: dict[str, int] = {}
    for comp_name, ref_comp, run_comp, comp_mnum in component_histories:
        mnum = photo_model_number if comp_mnum is None else comp_mnum
        want_rows = _rows_after(ref_comp, mnum)
        if run_comp is None or not run_comp.is_file():
            if want_rows:
                return RestartCheck(
                    "fail",
                    reason=(
                        f"{comp_name} restart wrote no history "
                        f"(expected {len(want_rows)} rows)"
                    ),
                    remaining_rows=n_rows,
                )
            comp_rows[comp_name] = 0
            continue
        c_err, c_count = _compare_history_after(
            ref_comp, run_comp, mnum, label=comp_name
        )
        comp_rows[comp_name] = c_count
        if c_err is not None:
            return RestartCheck(
                "fail",
                reason=c_err,
                remaining_rows=n_rows,
                component_rows=comp_rows,
            )

    return RestartCheck(
        "pass",
        remaining_rows=n_rows,
        component_rows=comp_rows if component_histories else None,
    )


def _rows_after(path: pathlib.Path, model_number: int) -> list[bytes]:
    """Return the data rows of a MESA history file after ``model_number``.

    The column names are on line 6 and the data start on line 7 (MESA's
    ``history.data`` layout: three header lines, a blank line, the column
    numbers, the column names); a row is kept when its ``model_number`` column
    exceeds ``model_number``.
    """
    lines = path.read_bytes().splitlines()
    if len(lines) < 6:
        return []
    col = lines[5].split().index(b"model_number")
    return [
        row
        for row in lines[6:]
        if row.split() and int(row.split()[col]) > model_number
    ]


def check_status(directive: RestartDirective | None) -> RestartCheck:
    """Return the restart-check result SPYRES can give a case today.

    Args:
        directive: The case's ``do1_test_source`` line, or ``None`` when the
            file does not list the case.

    Returns:
        ``unknown`` when the case has no line (upstream's choice is not
        known), ``not restarted upstream`` for a ``skip`` or empty photo,
        else ``unsupported`` with :data:`UNSUPPORTED_REASON`.
    """
    if directive is None:
        return RestartCheck("unknown", reason="case not in do1_test_source")
    if not directive.restarts:
        return RestartCheck("not restarted upstream", photo=directive.photo)
    return RestartCheck(
        "unsupported", photo=directive.photo, reason=UNSUPPORTED_REASON
    )
