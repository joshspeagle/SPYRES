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
when available (falling back explicitly on ``mesa-artifacts-v1`` bundles
that predate that manifest key), checks termination code and stage step
count against upstream, deletes any pre-existing target ``final_model``,
errors if the restarted run does not write ``final_model``, and verifies
that ``final_model``, post-photo ``history.data`` / ``binary_history.data``,
and binary component ``LOGS1``/``LOGS2`` ``history.data`` match MESA's
uninterrupted run row for row and byte for byte.

Equivalence chain: SPYRES restarts from MESA's stored photo and compares its
restarted final model and post-photo histories against uninterrupted MESA.
Upstream's ``check_restart`` instead checks self-consistency (own photo
to own restart equals own uninterrupted). The two establish the same
property only when SPYRES's own cold-run photos are gated identical to
MESA's in the declared-artifact gate; therefore the restart instrument
explicitly asserts that the restart photo was compared and passed in the
case's artifact comparison and never reports ``pass`` otherwise.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import pathlib
import shlex
import struct
from collections.abc import Sequence
from typing import Any

from spyres.testing.compare import declared_artifacts

_SECYER = 3.15576e7
# MESA star photo records 1..3 span 12 + 12 + 516 = 540 bytes because record 3
# includes the 256-char `revised_net_name` (`star/private/photo_in.f90:58-90`).
# MESA binary photo records 1..2 span 12 + 1552 = 1564 bytes due to trailing
# `ixtra`/`xtra`/`lxtra` pairs (`binary/private/binary_photos.f90:85-134`).
_PHOTO_HEADER_READ_BYTES = 2048

__all__ = [
    "UNSUPPORTED_REASON",
    "RestartCheck",
    "RestartDirective",
    "antepenultimate_photo",
    "check_status",
    "compare_restart",
    "load_manifest_restart_photo",
    "load_restart_directives",
    "parse_do1_test_source",
    "resolve_restart_photo",
    "resolve_restart_photo_with_source",
    "resolve_restart_references",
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
        photo_source: Provenance of the resolved restart photo name:
            ``"manifest:upstream_restart_photo"``, ``"directive:explicit"``,
            ``"fallback:mtime"``, ``"fallback:header_age_model"``,
            ``"fallback:name"``, or ``""``.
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
        artifact_verified: Whether the restart photo passed artifact comparison.
        component_rows: Post-photo row counts compared in binary component logs.
    """

    status: str
    photo: str = ""
    photo_source: str = ""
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


def _read_fortran_records(raw: bytes, count: int) -> list[bytes] | None:
    """Read up to ``count`` sequential Fortran records from ``raw``."""
    out: list[bytes] = []
    pos = 0
    total = len(raw)
    for _ in range(count):
        if pos + 4 > total:
            return None
        (size,) = struct.unpack_from("<i", raw, pos)
        end = pos + 4 + size
        if size < 0 or end + 4 > total:
            return None
        (tail,) = struct.unpack_from("<i", raw, end)
        if tail != size:
            return None
        out.append(raw[pos + 4 : end])
        pos = end + 4
    return out


def _read_photo_model_and_time(
    path: pathlib.Path, *, binary: bool = False
) -> tuple[int, float] | None:
    """Read ``(model_number, age_yr)`` from a MESA star or binary photo."""
    try:
        with path.open("rb") as fh:
            raw = fh.read(_PHOTO_HEADER_READ_BYTES)
    except OSError:
        return None
    if binary:
        recs = _read_fortran_records(raw, 2)
        if recs is None or len(recs[1]) < 24:
            return None
        age_yr, _age_old, mnum, _mnum_old = struct.unpack_from(
            "<2d2i", recs[1], 0
        )
        return int(mnum), float(age_yr)
    recs = _read_fortran_records(raw, 3)
    if recs is None or len(recs[2]) < 148:
        return None
    (mnum,) = struct.unpack_from("<i", recs[2], 80)
    (time_sec,) = struct.unpack_from("<d", recs[2], 140)
    return int(mnum), float(time_sec) / _SECYER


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


def _photo_matches_history_rows(
    mnum: int,
    age_yr: float,
    rows: Sequence[tuple[int, float]],
) -> bool:
    """Return whether ``(mnum, age_yr)`` lies on the history trajectory."""
    first_mnum = min(m for m, _ in rows)
    max_mnum = max(m for m, _ in rows)
    if mnum < first_mnum or mnum > max_mnum:
        return False
    exact_matches = [a_i for m_i, a_i in rows if m_i == mnum]
    if exact_matches:
        return any(
            abs(age_yr - a_i) <= _age_tolerance(a_i) for a_i in exact_matches
        )
    for (m_lo, a_lo), (m_hi, a_hi) in itertools.pairwise(rows):
        if m_lo < mnum < m_hi:
            lo_a, hi_a = (a_lo, a_hi) if a_lo <= a_hi else (a_hi, a_lo)
            tol_lo = _age_tolerance(lo_a)
            tol_hi = _age_tolerance(hi_a)
            if (lo_a - tol_lo) <= age_yr <= (hi_a + tol_hi):
                return True
    return False


def _select_stage_candidates(
    parsed: list[tuple[pathlib.Path, int, float]],
    full_history_path: pathlib.Path | None,
    full_model_path: pathlib.Path | None,
) -> list[tuple[pathlib.Path, int, float]]:
    """Filter parsed photos to those matching the final stage's trajectory."""
    hist_rows = _history_model_and_age_rows(full_history_path)
    if hist_rows is not None:
        first_mnum = min(m for m, _ in hist_rows)
        max_mnum = max(m for m, _ in hist_rows)
        stage_bounded = [
            item
            for item in parsed
            if _photo_matches_history_rows(item[1], item[2], hist_rows)
        ]
        if stage_bounded:
            return stage_bounded
        mnum_bounded = [
            item for item in parsed if first_mnum <= item[1] <= max_mnum
        ]
        if mnum_bounded:
            return mnum_bounded
        upper_bounded = [item for item in parsed if item[1] <= max_mnum]
        if upper_bounded:
            return upper_bounded
        return parsed

    mod_hdr = _mod_header_model_and_age(full_model_path)
    if mod_hdr is not None:
        max_mnum, max_age = mod_hdr
        tol_hi = _age_tolerance(max_age)
        bounded = [
            item
            for item in parsed
            if item[1] <= max_mnum and item[2] <= max_age + tol_hi
        ]
        if bounded:
            return bounded
    return parsed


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
    """Resolve ``(photo_name, model_number, photo_source)`` for a restart.

    When ``has_manifest_photo`` is ``True`` (a ``mesa-artifacts-v2+`` bundle
    carrying ``upstream_restart_photo`` recorded from upstream
    ``each_test_run``), that recorded name is used directly without mtime or
    age reconstruction (``"manifest:upstream_restart_photo"``). Otherwise
    (``mesa-artifacts-v1`` bundles that predate ``upstream_restart_photo``),
    explicit directive names return ``"directive:explicit"`` and ``"auto"``
    uses ``"fallback:mtime"``, ``"fallback:header_age_model"``, or
    ``"fallback:name"``.
    """
    if has_manifest_photo:
        src = "manifest:upstream_restart_photo"
        if not manifest_photo or not photo_dir.is_dir():
            return None, None, src
        target = photo_dir / (
            f"b_{manifest_photo}" if binary else manifest_photo
        )
        if not target.is_file():
            return None, None, src
        hdr = _read_photo_model_and_time(target, binary=binary)
        return manifest_photo, (hdr[0] if hdr is not None else None), src

    if not directive.restarts or not photo_dir.is_dir():
        return None, None, ""
    if directive.photo != "auto":
        src = "directive:explicit"
        target = photo_dir / (
            f"b_{directive.photo}" if binary else directive.photo
        )
        if not target.is_file():
            return None, None, src
        hdr = _read_photo_model_and_time(target, binary=binary)
        return directive.photo, (hdr[0] if hdr is not None else None), src

    files = [
        p
        for p in photo_dir.iterdir()
        if p.is_file() and (not binary or p.name.startswith("b_"))
    ]
    if not files:
        return None, None, ""

    mtimes = {p.stat().st_mtime_ns for p in files}
    if len(mtimes) > 1:
        files.sort(key=lambda p: (-p.stat().st_mtime_ns, p.name))
        picked = files[min(2, len(files) - 1)]
        hdr = _read_photo_model_and_time(picked, binary=binary)
        name = picked.name.removeprefix("b_") if binary else picked.name
        return name, (hdr[0] if hdr is not None else None), "fallback:mtime"

    parsed: list[tuple[pathlib.Path, int, float]] = []
    for p in files:
        hdr = _read_photo_model_and_time(p, binary=binary)
        if hdr is not None:
            parsed.append((p, hdr[0], hdr[1]))
    if not parsed:
        files.sort(key=lambda p: p.name, reverse=True)
        picked = files[min(2, len(files) - 1)]
        name = picked.name.removeprefix("b_") if binary else picked.name
        return name, None, "fallback:name"

    candidates = _select_stage_candidates(
        parsed, full_history_path, full_model_path
    )

    candidates.sort(key=lambda item: (-item[2], -item[1], item[0].name))
    picked_path, picked_mnum, _ = candidates[min(2, len(candidates) - 1)]
    name = picked_path.name.removeprefix("b_") if binary else picked_path.name
    return name, picked_mnum, "fallback:header_age_model"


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


def verify_restart_photo_artifact(
    photo_relpaths: Sequence[str],
    artifacts_comparison: declared_artifacts.CaseArtifactsComparison | None,
    *,
    ref_map: dict[str, tuple[declared_artifacts.ArtifactKind, pathlib.Path]]
    | None = None,
) -> str:
    """Assert the restart photo passed the case's declared-artifact comparison.

    Returns ``""`` when every required restart photo relative path is verified
    identical against MESA ``26.4.1`` (up to declared ``artifact_masks.toml``
    masks for uninitialized upstream words); otherwise returns an explicit
    failure reason so the restart instrument never reports ``pass``.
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
