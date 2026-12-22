# SPDX-License-Identifier: GPL-3.0-or-later
"""MESA ``26.4.1`` ``./re`` photo discovery for ``spyres run`` and ``trace``.

Mirrors upstream ``star/work/re:1-31`` and ``binary/work/re:1-31`` without
importing ``spyres.testing``:

- ``star`` / ``rsp``: picks the most recent non-hidden regular file in
  ``photo_directory`` (tie-broken by trailing numeric index so fast runs that
  write multiple photos in the same tick pick the newest model), or falls back
  to ``restart_photo`` when no photo directory entry exists.
- ``binary``: picks the most recent ``b_<stem>`` file in ``photo_directory``
  (or the stem recorded in ``.restart``), accepts a bare stem ``<stem>``,
  ``b_<stem>``, or path, and requires companion ``1_<stem>`` in the same
  directory.
"""

from __future__ import annotations

import pathlib
import re

_TRAILING_DIGITS_RE = re.compile(r"(\d+)$")


def _photo_sort_key(
    path: pathlib.Path, *, prefix: str = ""
) -> tuple[int, int, str]:
    """Return descending sort key ``(st_mtime_ns, trailing_int, name)``."""
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        mtime_ns = -1
    name = path.name
    stem = name.removeprefix(prefix) if prefix else name
    match = _TRAILING_DIGITS_RE.search(stem)
    num = int(match.group(1)) if match is not None else -1
    return (mtime_ns, num, stem)


def _newest_in_dir(
    photo_dir: pathlib.Path,
    *,
    prefix: str = "",
) -> pathlib.Path | None:
    """Return the newest matching non-hidden regular file in ``photo_dir``."""
    if not photo_dir.is_dir():
        return None
    candidates: list[pathlib.Path] = []
    for entry in photo_dir.iterdir():
        if entry.name.startswith(".") or not entry.is_file():
            continue
        if prefix and not entry.name.startswith(prefix):
            continue
        candidates.append(entry)
    if not candidates:
        return None
    return max(candidates, key=lambda p: _photo_sort_key(p, prefix=prefix))


def _dedupe_paths(paths: list[pathlib.Path]) -> list[pathlib.Path]:
    """Deduplicate paths preserving order."""
    seen: set[pathlib.Path] = set()
    out: list[pathlib.Path] = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _validate_binary_photo(photo_path: pathlib.Path) -> pathlib.Path:
    """Validate ``b_<stem>`` naming and companion ``1_<stem>`` presence."""
    if not photo_path.name.startswith("b_"):
        raise ValueError(
            f"binary restart photo {photo_path} must be named b_<stem>"
        )
    stem = photo_path.name[2:]
    if not stem:
        raise ValueError(
            f"binary restart photo {photo_path} has an empty stem after 'b_'"
        )
    companion_1 = photo_path.parent / f"1_{stem}"
    if not companion_1.is_file():
        raise FileNotFoundError(
            f"binary restart photo {photo_path} is missing companion "
            f"{companion_1} (binary/work/re:19-23)"
        )
    return photo_path.resolve()


def _resolve_star_photo(
    restart_arg: str,
    *,
    output_dir: pathlib.Path,
    inputs_base_dir: pathlib.Path,
    photo_directory: str,
) -> pathlib.Path:
    """Resolve a star or RSP restart photo (``star/work/re:1-31``)."""
    roots = _dedupe_paths([output_dir, inputs_base_dir])
    if restart_arg == "":
        for root in roots:
            found = _newest_in_dir(root / photo_directory)
            if found is not None:
                return found.resolve()
        for root in roots:
            marker = root / "restart_photo"
            if marker.is_file():
                return marker.resolve()
        checked = ", ".join(str(r / photo_directory) for r in roots)
        raise FileNotFoundError(
            f"no restart photo found in {checked} or restart_photo "
            "(star/work/re:7-22)"
        )

    raw_path = pathlib.Path(restart_arg).expanduser()
    candidates = [raw_path]
    for root in roots:
        candidates.append(root / restart_arg)
        candidates.append(root / photo_directory / restart_arg)
    for cand in _dedupe_paths(candidates):
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        f"specified restart photo {restart_arg!r} does not exist "
        f"(checked direct path, {photo_directory}/ under {output_dir} and "
        f"{inputs_base_dir}; star/work/re:18-22)"
    )


def _resolve_binary_photo(
    restart_arg: str,
    *,
    output_dir: pathlib.Path,
    inputs_base_dir: pathlib.Path,
    photo_directory: str,
) -> pathlib.Path:
    """Resolve a binary restart photo set (``binary/work/re:1-31``)."""
    roots = _dedupe_paths([output_dir, inputs_base_dir])
    if restart_arg == "":
        for root in roots:
            found = _newest_in_dir(root / photo_directory, prefix="b_")
            if found is not None:
                return _validate_binary_photo(found)
        for root in roots:
            dot_restart = root / ".restart"
            if dot_restart.is_file():
                stem = dot_restart.read_text(encoding="utf-8").strip()
                if stem:
                    for cand_root in roots:
                        cand = cand_root / photo_directory / f"b_{stem}"
                        if cand.is_file():
                            return _validate_binary_photo(cand)
                    raise FileNotFoundError(
                        f".restart names photo stem {stem!r}, but "
                        f"{photo_directory}/b_{stem} does not exist "
                        "(binary/work/re:19-26)"
                    )
        checked = ", ".join(str(r / photo_directory) for r in roots)
        raise FileNotFoundError(
            f"no binary restart photo (b_*) found in {checked} or .restart "
            "(binary/work/re:7-23)"
        )

    raw_path = pathlib.Path(restart_arg).expanduser()
    candidates: list[pathlib.Path] = [raw_path]
    if not raw_path.name.startswith("b_"):
        if raw_path.parent != pathlib.Path("."):
            candidates.append(raw_path.parent / f"b_{raw_path.name}")
    for root in roots:
        candidates.append(root / restart_arg)
        candidates.append(root / photo_directory / restart_arg)
        if (
            not restart_arg.startswith("b_")
            and "/" not in restart_arg
            and "\\" not in restart_arg
        ):
            candidates.append(root / photo_directory / f"b_{restart_arg}")
    for cand in _dedupe_paths(candidates):
        if cand.is_file():
            return _validate_binary_photo(cand)
    raise FileNotFoundError(
        f"specified binary restart photo {restart_arg!r} does not exist "
        f"(checked direct path and {photo_directory}/{{,b_}}{restart_arg} "
        f"under {output_dir} and {inputs_base_dir}; binary/work/re:19-23)"
    )


def resolve_restart_photo(
    suite: str,
    restart_arg: str,
    *,
    output_dir: pathlib.Path,
    inputs_base_dir: pathlib.Path,
    photo_directory: str = "photos",
) -> pathlib.Path:
    """Resolve a ``./re`` restart photo path for ``spyres run`` or ``trace``.

    Args:
        suite: Suite name (``"star"``, ``"rsp"``, ``"binary"``, or
            ``"astero"``).
        restart_arg: Photo argument from ``--restart [PHOTO]``; ``""`` selects
            the most recent photo (or ``restart_photo`` / ``.restart``).
        output_dir: Run output directory searched first.
        inputs_base_dir: Case/work directory searched second.
        photo_directory: Photo subdirectory name (default ``"photos"``).

    Returns:
        Resolved path to the restart photo file (``b_<stem>`` for ``binary``).

    Raises:
        ValueError: If ``suite`` does not support ``./re`` restart or a binary
            photo name lacks the ``b_`` prefix.
        FileNotFoundError: If no matching photo (or binary companion
            ``1_<stem>``) exists.
    """
    eff_photo_dir = photo_directory.strip() or "photos"
    if suite in ("star", "rsp"):
        return _resolve_star_photo(
            restart_arg,
            output_dir=output_dir,
            inputs_base_dir=inputs_base_dir,
            photo_directory=eff_photo_dir,
        )
    if suite == "binary":
        return _resolve_binary_photo(
            restart_arg,
            output_dir=output_dir,
            inputs_base_dir=inputs_base_dir,
            photo_directory=eff_photo_dir,
        )
    raise ValueError(
        f"--restart is not supported for suite {suite!r} "
        "(only 'star', 'rsp', and 'binary' have upstream ./re)"
    )
