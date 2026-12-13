# SPDX-License-Identifier: GPL-3.0-or-later
"""Upstream's photo-restart check and its status for each harness case.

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
run's final model must be byte for byte the uninterrupted run's.

SPYRES's check (:func:`compare_restart`) is that comparison plus one on
the histories: the restarted run's final model file must equal the
uninterrupted run's byte for byte, and its history rows must be, line for
line and byte for byte, the uninterrupted run's rows after the photo's
model number.

SPYRES writes photos during a run (``photo_interval``,
``save_photo_when_terminate``) and reads them
(``spyres_star::photo_io::read_photo_bytes``), but its stage runner has no
restart path: every stage starts from its inlist's model, with
``restart = false`` (``crates/spyres-star/src/star_job_init.rs``), so
there is no counterpart of ``./re``. The ``verify_restart`` option of
``star.run_test_suite_case`` is not one either: after the first stage that
ends normally it serializes the in-memory model, reloads it, takes one
``star_evolve_step`` with each copy (no stage loop, extras or termination
checks) and compares the two serialized states
(``verify_photo_restart_parity``); it never reads a photo the run wrote.
Until a restart runner exists, every case upstream restarts is reported
``unsupported`` (:data:`UNSUPPORTED_REASON`), and nothing is run.
"""

from __future__ import annotations

import dataclasses
import pathlib
import shlex
import struct
from collections.abc import Sequence
from typing import Any

from spyres.testing.compare import declared_artifacts

_SECYER = 3.15576e7

__all__ = [
    "UNSUPPORTED_REASON",
    "RestartCheck",
    "RestartDirective",
    "antepenultimate_photo",
    "check_status",
    "compare_restart",
    "load_restart_directives",
    "parse_do1_test_source",
    "resolve_restart_photo",
    "resolve_restart_references",
]

#: Why no case's restart check runs in SPYRES yet.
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
            ``"unsupported"``, ``"pass"`` or ``"fail"``.
        photo: The photo upstream restarts from (``do1_test_source``).
        reason: Why the check did not pass, or did not run.
        elapsed_sec: Optional wall-clock duration of the restart run in seconds.
        photo_model_number: Optional ``model_number`` carried by the photo.
        remaining_rows: Optional number of history rows written after the photo.
    """

    status: str
    photo: str = ""
    reason: str = ""
    elapsed_sec: float | None = None
    photo_model_number: int | None = None
    remaining_rows: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON form written to ``case_result`` rows."""
        out: dict[str, Any] = {"status": self.status, "photo": self.photo}
        if self.reason:
            out["reason"] = self.reason
        if self.elapsed_sec is not None:
            out["elapsed_sec"] = round(self.elapsed_sec, 4)
        if self.photo_model_number is not None:
            out["photo_model_number"] = self.photo_model_number
        if self.remaining_rows is not None:
            out["remaining_rows"] = self.remaining_rows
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
            raw = fh.read(512)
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


def _history_age_and_model_bounds(
    history_path: pathlib.Path | None,
) -> tuple[float, float, int] | None:
    """Return ``(first_age_yr, last_age_yr, last_model_number)``."""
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
    data_rows = [ln.split() for ln in lines[6:] if ln.strip()]
    if not data_rows:
        return None
    first = data_rows[0]
    last = data_rows[-1]
    try:
        return (
            float(first[col_age]),
            float(last[col_age]),
            int(float(last[col_m])),
        )
    except (IndexError, ValueError):
        return None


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


def resolve_restart_photo(
    directive: RestartDirective,
    photo_dir: pathlib.Path,
    *,
    binary: bool = False,
    full_history_path: pathlib.Path | None = None,
    full_model_path: pathlib.Path | None = None,
) -> tuple[str | None, int | None]:
    """Resolve ``(photo_name, model_number)`` for a MESA restart directive.

    For ``directive.photo == "auto"``, preserves upstream ``mtime`` sorting when
    timestamps in ``photo_dir`` differ, and falls back to photo header
    ``(star_age, model_number)`` bounded by the final stage's history/model when
    archive extraction yields uniform modification times.
    """
    if not directive.restarts or not photo_dir.is_dir():
        return None, None
    if directive.photo != "auto":
        target = photo_dir / (
            f"b_{directive.photo}" if binary else directive.photo
        )
        if not target.is_file():
            return None, None
        hdr = _read_photo_model_and_time(target, binary=binary)
        return directive.photo, (hdr[0] if hdr is not None else None)

    files = [
        p
        for p in photo_dir.iterdir()
        if p.is_file() and (not binary or p.name.startswith("b_"))
    ]
    if not files:
        return None, None

    mtimes = {p.stat().st_mtime_ns for p in files}
    if len(mtimes) > 1:
        files.sort(key=lambda p: (-p.stat().st_mtime_ns, p.name))
        picked = files[min(2, len(files) - 1)]
        hdr = _read_photo_model_and_time(picked, binary=binary)
        name = picked.name.removeprefix("b_") if binary else picked.name
        return name, (hdr[0] if hdr is not None else None)

    parsed: list[tuple[pathlib.Path, int, float]] = []
    for p in files:
        hdr = _read_photo_model_and_time(p, binary=binary)
        if hdr is not None:
            parsed.append((p, hdr[0], hdr[1]))
    if not parsed:
        files.sort(key=lambda p: p.name, reverse=True)
        picked = files[min(2, len(files) - 1)]
        name = picked.name.removeprefix("b_") if binary else picked.name
        return name, None

    candidates = parsed
    hist_bounds = _history_age_and_model_bounds(full_history_path)
    if hist_bounds is not None:
        min_age, max_age, max_mnum = hist_bounds
        tol_lo = 1.0e-9 * max(1.0, abs(min_age))
        tol_hi = 1.0e-9 * max(1.0, abs(max_age))
        stage_bounded = [
            item
            for item in parsed
            if item[1] <= max_mnum
            and (min_age - tol_lo) <= item[2] <= (max_age + tol_hi)
        ]
        if stage_bounded:
            candidates = stage_bounded
        else:
            mnum_bounded = [item for item in parsed if item[1] <= max_mnum]
            if mnum_bounded:
                candidates = mnum_bounded
    else:
        mod_hdr = _mod_header_model_and_age(full_model_path)
        if mod_hdr is not None:
            max_mnum, max_age = mod_hdr
            tol_hi = 1.0e-9 * max(1.0, abs(max_age))
            bounded = [
                item
                for item in parsed
                if item[1] <= max_mnum and item[2] <= max_age + tol_hi
            ]
            if bounded:
                candidates = bounded

    candidates.sort(key=lambda item: (-item[2], -item[1], item[0].name))
    picked_path, picked_mnum, _ = candidates[min(2, len(candidates) - 1)]
    name = picked_path.name.removeprefix("b_") if binary else picked_path.name
    return name, picked_mnum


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


def compare_restart(
    full_model: pathlib.Path,
    restart_model: pathlib.Path,
    full_history: pathlib.Path,
    restart_history: pathlib.Path,
    photo_model_number: int,
) -> RestartCheck:
    """Compare a restarted run with the uninterrupted run.

    Args:
        full_model: Final model of the uninterrupted run.
        restart_model: Final model of the restarted run.
        full_history: ``history.data`` of the uninterrupted run's last stage.
        restart_history: ``history.data`` the restarted run wrote.
        photo_model_number: Model number of the photo the run restarted from.

    Returns:
        ``pass`` when the two final models are identical bytes and the
        restarted run's data rows are exactly the uninterrupted run's rows
        whose model number exceeds ``photo_model_number``, in order and
        byte for byte; otherwise ``fail`` with the first difference.
    """
    if not restart_model.is_file():
        return RestartCheck("fail", reason="restart wrote no final model")
    if full_model.read_bytes() != restart_model.read_bytes():
        return RestartCheck(
            "fail", reason=f"final model {full_model.name} differs"
        )
    want = _rows_after(full_history, photo_model_number)
    got = _rows_after(restart_history, photo_model_number)
    for idx, (a, b) in enumerate(zip(want, got, strict=False)):
        if a != b:
            return RestartCheck(
                "fail",
                reason=f"history row {idx + 1} after the photo differs",
            )
    if len(want) != len(got):
        return RestartCheck(
            "fail",
            reason=(
                f"restart wrote {len(got)} history rows after the photo, "
                f"the uninterrupted run {len(want)}"
            ),
            remaining_rows=len(got),
        )
    return RestartCheck("pass", remaining_rows=len(got))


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
