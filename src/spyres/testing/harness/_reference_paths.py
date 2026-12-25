# SPDX-License-Identifier: GPL-3.0-or-later
"""Reference history path resolution, search tracks, and run-stat extraction."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re

import numpy as np

from spyres.data import fetch
from spyres.testing.compare import history_compare, history_types
from spyres.testing.harness import (
    _step_gate,
    _trace_types,
    _verdict_types,
    case_manifest,
)
from spyres.testing.harness import stage_steps as stage_steps_mod


def resolve_reference_history_path(
    reference_path: str,
    root_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Resolve ``reference_path`` against ``root_dir``, repo root, or cache."""
    if not reference_path:
        raise FileNotFoundError("empty reference_path")
    candidates: list[pathlib.Path] = []
    if root_dir is not None:
        candidates.append(root_dir / reference_path)
    candidates.append(case_manifest.repo_root() / reference_path)
    candidates.append(fetch.resolve_mesa_histories_dir() / reference_path)
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"missing reference history {reference_path!r} "
        "(run 'spyres data fetch --include-test-inputs')"
    )


def resolve_full_reference_case_dir(
    suite: str,
    case: str,
    root_dir: pathlib.Path | None = None,
) -> pathlib.Path | None:
    """Return ``runs/<suite>/<case>`` directory when present, else ``None``."""
    roots: list[pathlib.Path] = []
    if root_dir is not None:
        roots.append(root_dir)
    roots.extend(
        [case_manifest.repo_root(), fetch.resolve_mesa_histories_dir()]
    )
    for rroot in roots:
        cand = rroot / "runs" / suite / case
        if cand.is_dir():
            return cand
    return None


def resolve_full_chain_reference_dir(
    bundle_name: str,
    *,
    root_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Locate an unpacked on-demand full-chain reference bundle (``#2210``).

    Checks ``<root_dir>/<bundle_name>`` when ``root_dir`` is provided and
    differs from the repository root (for hermetic tests), then
    ``fetch.resolve_data_dir() / <bundle_name>``. Does not fall back to
    ``mesa_histories``.

    Args:
        bundle_name: On-demand bundle name (e.g. ``"mesa_12m_full_chain"``).
        root_dir: Optional root directory override for tests.

    Returns:
        Path to the unpacked bundle directory holding ``LOGS/history.data``
        and ``stage_logs/``.

    Raises:
        FileNotFoundError: If the bundle directory or its required layout
            is missing.
    """
    if not bundle_name:
        raise FileNotFoundError("empty full_chain_bundle name")
    repo = case_manifest.repo_root()
    candidates: list[pathlib.Path] = []
    if root_dir is not None and root_dir.resolve() != repo.resolve():
        candidates.append(root_dir / bundle_name)
    candidates.append(fetch.resolve_data_dir() / bundle_name)
    for cand in candidates:
        if (cand / "LOGS" / "history.data").is_file() and (
            cand / "stage_logs"
        ).is_dir():
            return cand
    raise FileNotFoundError(
        f"missing full-chain reference bundle {bundle_name!r} "
        f"(run 'spyres data fetch --bundle {bundle_name}')"
    )


def resolve_binary_component_reference_paths(
    case: str,
    root_dir: pathlib.Path | None = None,
) -> dict[str, pathlib.Path]:
    """Locate stored ``LOGS1``/``LOGS2`` component reference tracks."""
    repo = case_manifest.repo_root()
    if root_dir is not None and root_dir.resolve() != repo.resolve():
        # The fetched bundle holds the binary references: keep it as the
        # fallback for an overridden root, as `resolve_reference_history_path`
        # does (#409).
        search_roots = [root_dir, fetch.resolve_mesa_histories_dir()]
    else:
        search_roots = [repo, fetch.resolve_mesa_histories_dir()]

    found: dict[str, pathlib.Path] = {}
    for comp_name in ("LOGS1", "LOGS2"):
        for sroot in search_roots:
            cand = sroot / "runs" / "binary" / case / comp_name / "history.data"
            if cand.is_file():
                found[comp_name] = cand
                break
    return found


def resolve_full_reference_history_paths(
    suite: str,
    case: str,
    root_dir: pathlib.Path | None = None,
) -> list[pathlib.Path]:
    """Locate the un-thinned MESA ``26.4.1`` history file in ``runs/``.

    Only consults the host ``mesa_histories`` cache when ``root_dir`` is
    ``None`` or matches the repository root so hermetic tests under temporary
    directories remain isolated.

    Args:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case: Upstream test-case directory name.
        root_dir: Optional root directory override.

    Returns:
        Paths of the full MESA history files of the final stage in model
        order (``history.data`` then ``map_history.data`` where MESA switched
        files, ``#143``), or ``binary_history.data``; ``[]`` if none
        is available.
    """
    repo = case_manifest.repo_root()
    if root_dir is not None and root_dir.resolve() != repo.resolve():
        # The fetched bundle holds the binary references: keep it as the
        # fallback for an overridden root, as `resolve_reference_history_path`
        # does (#409).
        search_roots = [root_dir, fetch.resolve_mesa_histories_dir()]
    else:
        search_roots = [repo, fetch.resolve_mesa_histories_dir()]

    for sroot in search_roots:
        case_root = sroot / "runs" / suite / case
        if not case_root.is_dir():
            continue
        if suite == "binary":
            cand = case_root / "binary_history.data"
            if cand.is_file():
                return [cand]
            continue
        result_json = case_root / "case_result.json"
        if result_json.is_file():
            try:
                raw = json.loads(result_json.read_text(encoding="utf-8"))
                hfiles = raw.get("history_files", [])
                if isinstance(hfiles, list) and hfiles:
                    cand = case_root / str(hfiles[-1])
                    if cand.is_file():
                        paths = [cand]
                        if suite == "star":
                            extra = cand.parent / "map_history.data"
                            if extra.is_file():
                                paths.append(extra)
                        return paths
            except (OSError, ValueError):
                pass
        cand = case_root / "LOGS" / "history.data"
        if cand.is_file():
            paths = [cand]
            extra = cand.parent / "map_history.data"
            if suite == "star" and extra.is_file():
                paths.append(extra)
            return paths
    return []


def resolve_full_reference_history_path(
    suite: str,
    case: str,
    *,
    root_dir: pathlib.Path | None = None,
) -> pathlib.Path | None:
    """Return the first full MESA history file of a case, if available.

    Args:
        suite: Suite name.
        case: Upstream test-case directory name.
        root_dir: Optional root directory override.

    Returns:
        The first path of `resolve_full_reference_history_paths`, else
        ``None``. Use that function for a run whose history spans files.
    """
    paths = resolve_full_reference_history_paths(suite, case, root_dir=root_dir)
    return paths[0] if paths else None


def load_full_reference_history(
    paths: list[pathlib.Path],
) -> history_types.HistoryTable:
    """Load and concatenate the history files of one MESA run in order.

    Args:
        paths: Non-empty ordered paths from
            `resolve_full_reference_history_paths`.

    Returns:
        One table with ``float64`` columns of shape ``(n_models,)``.

    Raises:
        ValueError: If the files do not share one column set.
    """
    tables = [history_types.load_history_file(p) for p in paths]
    return history_types.join_history_tables(tables)


TRACK_REFERENCE_RE = re.compile(r"^track_(\d{4})\.data$")


TRACK_PREFIX_SUFFIX = "_prefix"


def track_key(index: int, *, prefix: bool = False) -> str:
    """Return the comparison key of search track ``index`` (``#430``).

    Args:
        index: 1-based track number in the order the search evolved them.
        prefix: True when the ``SPYRES`` track was cut short and is
            compared with the matching prefix of the MESA track.

    Returns:
        ``"track_NNNN"``, with ``"_prefix"`` appended for a prefix comparison.
    """
    return f"track_{index:04d}" + (TRACK_PREFIX_SUFFIX if prefix else "")


numbered_track_files = _trace_types.numbered_track_files


def resolve_track_reference_paths(
    track_reference_dir: str,
    root_dir: pathlib.Path | None = None,
) -> tuple[pathlib.Path, ...]:
    """Resolve the per-track MESA references of an ``astero`` search case.

    Manifest ``runs/astero/<case>/tracks`` entries resolve against the full
    ``mesa-histories-v4`` bundle (``spyres data fetch --include-test-inputs``,
    ``#430``, ``#143``) so all 53 history columns are compared. A
    missing bundle is an error: the caller fails the case loudly instead of
    skipping the comparison or falling back to thinned tracks.

    Args:
        track_reference_dir: Manifest ``track_reference_dir`` value (typically
            ``"runs/astero/<case>/tracks"``).
        root_dir: Optional root directory tried before the bundle when it is
            not the repository root (hermetic tests).

    Returns:
        ``track_0001.data`` ... ``track_NNNN.data`` in track order.

    Raises:
        FileNotFoundError: If no candidate directory holds track files.
        ValueError: If the track numbers are not exactly ``1..N``.
    """
    candidates: list[pathlib.Path] = []
    repo = case_manifest.repo_root()
    norm = track_reference_dir.replace("\\", "/")
    if root_dir is not None and root_dir.resolve() != repo.resolve():
        candidates.append(root_dir / track_reference_dir)
    candidates.append(repo / track_reference_dir)
    if norm.startswith("runs/"):
        candidates.append(
            fetch.resolve_mesa_histories_dir() / track_reference_dir
        )
    for cand in candidates:
        if cand.is_dir():
            paths = numbered_track_files(cand, TRACK_REFERENCE_RE)
            if paths:
                return paths
    raise FileNotFoundError(
        f"missing per-track references {track_reference_dir!r} "
        "(run 'spyres data fetch --include-test-inputs')"
    )


def _history_prefix(
    tbl: history_types.HistoryTable,
    xcol: str,
    x_end: float,
) -> history_types.HistoryTable:
    """Keep the rows of ``tbl`` with ``xcol <= x_end`` (at least one row)."""
    keep = np.asarray(tbl.columns[xcol] <= x_end)
    if not keep.any():
        keep = np.zeros(tbl.num_rows, dtype=bool)
        keep[0] = True
    return dataclasses.replace(
        tbl,
        columns={k: v[keep] for k, v in tbl.columns.items()},
        num_rows=int(keep.sum()),
    )


def compare_search_tracks(
    spec: case_manifest.CaseManifestEntry,
    ref_paths: tuple[pathlib.Path, ...],
    run_paths: tuple[pathlib.Path, ...],
    *,
    run_complete: bool,
    expected_version: str,
) -> tuple[dict[str, history_types.HistoryComparison], list[str]]:
    """Compare ``SPYRES`` search track ``i`` with MESA search track ``i``.

    MESA's ``astero`` search evolves one track per objective evaluation and
    rewrites ``LOGS/history.data`` each time, so a history comparison is like
    for like only between tracks with the same number (``#430``). A finished
    run is compared track by track and must have run as many tracks as MESA.
    In an unfinished run (cut by a step cap, time or memory budget, or an
    error) every track before the last is complete and the last one is
    compared with the matching prefix of the MESA track, ending at the last
    ``independent_var`` value the run reached.

    Args:
        spec: Manifest entry supplying ``independent_var`` and tolerances.
        ref_paths: MESA per-track references in track order.
        run_paths: ``SPYRES`` per-track histories in track order.
        run_complete: True when the run finished uncapped with status
            ``"ok"``, so its last track is complete.
        expected_version: MESA ``version_number`` every reference must carry.

    Returns:
        ``(comparisons, errors)``: comparisons keyed by :func:`track_key`,
        and messages for track-count mismatches and unreadable complete
        tracks.

    Raises:
        ValueError: If a reference lacks the expected MESA version header.
        KeyError: If a reference lacks ``spec.independent_var``.
    """
    comps: dict[str, history_types.HistoryComparison] = {}
    errors: list[str] = []
    n_ref, n_run = len(ref_paths), len(run_paths)
    if n_run > n_ref or (run_complete and n_run != n_ref):
        errors.append(f"SPYRES ran {n_run} search tracks, MESA {n_ref}")
    xcol = spec.independent_var
    for idx in range(1, min(n_ref, n_run) + 1):
        is_prefix = not run_complete and idx == n_run
        ref_tbl = history_types.load_history_file(ref_paths[idx - 1])
        if (
            not ref_tbl.provenance_comment
            and ref_tbl.mesa_version_number != expected_version
        ):
            raise ValueError(
                f"{spec.case} track {idx}: expected MESA version_number "
                f"{expected_version!r}, got {ref_tbl.mesa_version_number!r}"
            )
        if xcol not in ref_tbl.columns:
            raise KeyError(
                f"{spec.case} track {idx}: missing independent_var {xcol!r}"
            )
        try:
            run_tbl = history_types.load_history_file(run_paths[idx - 1])
            if is_prefix:
                if run_tbl.num_rows == 0 or xcol not in run_tbl.columns:
                    continue
                ref_tbl = _history_prefix(
                    ref_tbl, xcol, float(run_tbl.columns[xcol][-1])
                )
            comps[track_key(idx, prefix=is_prefix)] = (
                history_compare.compare_histories(ref_tbl, run_tbl, spec)
            )
        except (OSError, ValueError, KeyError) as err:
            if is_prefix:
                # A track cut off while its first rows were being written
                # holds nothing to compare yet.
                continue
            err_s = _step_gate._sanitize_error_message(str(err))
            errors.append(f"track {idx} compare error: {err_s}")
    return comps, errors


def _augment_ref_columns(
    ref_tbl: history_types.HistoryTable,
    spec: case_manifest.CaseManifestEntry,
    expected_ver: str,
    root_dir: pathlib.Path | None,
) -> history_types.HistoryTable:
    """Merge mass-loss and energy columns from cached MESA ``26.4.1`` runs."""
    if spec.reference_status != "mesa_26_4_1":
        return ref_tbl
    if all(
        col in ref_tbl.columns
        for col in _verdict_types.AUGMENT_REFERENCE_COLUMNS
    ):
        return ref_tbl
    full_paths = resolve_full_reference_history_paths(
        spec.suite, spec.case, root_dir=root_dir
    )
    if not full_paths:
        return ref_tbl
    try:
        full_tbl = load_full_reference_history(full_paths)
    except (OSError, ValueError):
        return ref_tbl
    if (
        not full_tbl.provenance_comment
        and full_tbl.mesa_version_number != expected_ver
    ):
        return ref_tbl
    if full_tbl.num_rows != ref_tbl.num_rows:
        return ref_tbl
    if (
        "model_number" in ref_tbl.columns
        and "model_number" in full_tbl.columns
        and not np.array_equal(
            ref_tbl.columns["model_number"], full_tbl.columns["model_number"]
        )
    ):
        return ref_tbl
    extra = {
        col: full_tbl.columns[col]
        for col in _verdict_types.AUGMENT_REFERENCE_COLUMNS
        if col in full_tbl.columns and col not in ref_tbl.columns
    }
    if not extra:
        return ref_tbl
    merged_cols = dict(ref_tbl.columns)
    merged_cols.update(extra)
    return dataclasses.replace(ref_tbl, columns=merged_cols)


def extract_reference_run_stats(
    spec: case_manifest.CaseManifestEntry,
    *,
    root_dir: pathlib.Path | None = None,
    ref_tbl: history_types.HistoryTable | None = None,
) -> history_types.HistoryRunStats:
    """Extract MESA ``26.4.1`` step, retry, and iteration counts for ``spec``.

    For ``binary`` cases whose ``binary_history.data`` omits ``num_retries``
    or ``num_iters``, supplements missing fields from ``LOGS1/history.data``
    when available.
    """
    if not _step_gate.has_history_reference(spec):
        return history_types.HistoryRunStats()
    tbl = ref_tbl
    if tbl is None:
        try:
            ref_file = resolve_reference_history_path(
                spec.reference_path, root_dir=root_dir
            )
            tbl = history_types.load_history_file(ref_file)
        except (FileNotFoundError, OSError, ValueError):
            return history_types.HistoryRunStats()

    stats = history_types.extract_history_run_stats(tbl, spec.suite)
    if spec.suite == "binary" and (
        stats.retries is None or stats.iters_sum is None
    ):
        comp_refs = resolve_binary_component_reference_paths(
            spec.case, root_dir=root_dir
        )
        logs1 = comp_refs.get("LOGS1")
        if logs1 is not None:
            try:
                c_tbl = history_types.load_history_file(logs1)
                c_stats = history_types.extract_history_run_stats(c_tbl, "star")
                stats = history_types.HistoryRunStats(
                    steps=stats.steps,
                    retries=(
                        stats.retries
                        if stats.retries is not None
                        else c_stats.retries
                    ),
                    iters_sum=(
                        stats.iters_sum
                        if stats.iters_sum is not None
                        else c_stats.iters_sum
                    ),
                    mean_iters=(
                        stats.mean_iters
                        if stats.mean_iters is not None
                        else c_stats.mean_iters
                    ),
                    iters_rows=(
                        stats.iters_rows
                        if stats.iters_sum is not None
                        else c_stats.iters_rows
                    ),
                )
            except (OSError, ValueError):
                pass
    return stats


def _opt_nonneg_int(val: object) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int) and val >= 0:
        return val
    return None


def extract_reference_total_counts(
    spec: case_manifest.CaseManifestEntry,
    *,
    root_dir: pathlib.Path | None = None,
    ref_file: pathlib.Path | None = None,
    mesa_stats: history_types.HistoryRunStats | None = None,
    mesa_stages: tuple[int, ...] | None = None,
) -> tuple[int | None, int | None]:
    """Return ``(mesa_total_steps, mesa_total_retries)`` across all stages.

    For multi-stage cases, MESA's ``LOGS/history.data`` spans only the final
    stage, whereas ``case_result.json`` records ``total_steps_all_stages`` and
    ``total_retries_all_stages``. When ``case_result.json`` is unavailable, a
    multi-stage case never substitutes final-stage steps for total steps.
    """
    if not _step_gate.has_history_reference(spec):
        return None, None
    repo = case_manifest.repo_root()
    base = repo if root_dir is None else root_dir
    stages = (
        _step_gate._mesa_stage_steps(spec.key)
        if mesa_stages is None
        else mesa_stages
    )

    cand_case_dir: pathlib.Path | None = None
    if ref_file is not None:
        inferred = _infer_ref_case_dir(ref_file, spec.suite, spec.case)
        if (inferred / "case_result.json").is_file():
            cand_case_dir = inferred
    elif (
        base / "runs" / spec.suite / spec.case / "case_result.json"
    ).is_file():
        cand_case_dir = base / "runs" / spec.suite / spec.case
    elif base.resolve() == repo.resolve():
        cand_case_dir = resolve_full_reference_case_dir(
            spec.suite, spec.case, root_dir=base
        )

    cr_steps: int | None = None
    cr_retries: int | None = None
    if cand_case_dir is not None:
        cr_path = cand_case_dir / "case_result.json"
        if cr_path.is_file():
            try:
                raw_cr = json.loads(cr_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw_cr = None
            if isinstance(raw_cr, dict):
                cr_steps = _opt_nonneg_int(raw_cr.get("total_steps_all_stages"))
                cr_retries = _opt_nonneg_int(
                    raw_cr.get("total_retries_all_stages")
                )

    stats = mesa_stats
    if cr_steps is None and len(stages) <= 1:
        if stats is None:
            stats = extract_reference_run_stats(spec, root_dir=base)
        cr_steps = stats.steps

    if cr_retries is None:
        if len(stages) > 1 and base.resolve() == repo.resolve():
            per_stage = stage_steps_mod.load_mesa_stage_retries().get(spec.key)
            if per_stage is not None:
                cr_retries = sum(per_stage)
        elif len(stages) <= 1:
            if stats is None:
                stats = extract_reference_run_stats(spec, root_dir=base)
            cr_retries = stats.retries

    return cr_steps, cr_retries


def _infer_ref_case_dir(
    ref_file: pathlib.Path, suite: str, case: str
) -> pathlib.Path:
    for parent in (ref_file.parent, *ref_file.parents):
        if parent.name == case and parent.parent.name == suite:
            return parent
    if ref_file.parent.name.startswith("LOGS"):
        return ref_file.parent.parent
    return ref_file.parent
