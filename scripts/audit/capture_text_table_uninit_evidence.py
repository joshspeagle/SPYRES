#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture MALLOC_PERTURB_ evidence for MESA text-table artifact masks.

Compiles pristine MESA ``26.4.1`` ``star/ccsn_IIp`` (stages 1-4) and
``star/ppisn`` (models 1590-2100) inside disposable work directories under
``--work-dir`` without mutating ``--mesa-dir`` or held caches, runs three
allocator states (unperturbed, ``MALLOC_PERTURB_=90``, and
``MALLOC_PERTURB_=170``) with ``OMP_NUM_THREADS=4``, ``OPENBLAS_NUM_THREADS=4``,
and ``MESA_SKIP_OPTIONAL=t``, verifies whole-file raw and masked-normalized
SHA-256 parity across runs, and writes the structured JSON evidence report.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import stat
import subprocess
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal

SCHEMA_VERSION = 2
GENERATOR_RELPATH = "scripts/audit/capture_text_table_uninit_evidence.py"
DEFAULT_REL_OUT = pathlib.Path(
    "benchmarks/history_harness/evidence/"
    "mesa_text_table_heap_uninit_26_4_1.json"
)
RUN_LABELS: tuple[tuple[str, str | None], ...] = (
    ("unperturbed", None),
    ("MALLOC_PERTURB_=90", "90"),
    ("MALLOC_PERTURB_=170", "170"),
)
_TEXT_TOKEN_RE = re.compile(r'"[^"]*"|\'[^\']*\'|\S+')
_FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "".join(("/", "tmp", "/")),
    "".join(("/", "home", "/")),
    "".join(("/", "mnt", "/")),
    "/Users/",
    "".join((".", "coordination")),
)


@dataclasses.dataclass(frozen=True)
class MaskSpec:
    """Target text-table mask specification for perturbation evidence.

    Attributes:
        mask_id: Declared mask identifier in ``artifact_masks.toml``.
        issue: Tracking issue identifier (``#NNN``).
        case: MESA suite/case string (e.g. ``star/ccsn_IIp``).
        column: MESA profile column name covered by this mask.
        zone_lo: Inclusive 1-based starting zone index.
        zone_hi: Inclusive 1-based ending zone index or ``"nz"``.
        relpaths: Case-relative paths covered by the evidence run.
        upstream_citations: Upstream MESA source ``file:line`` citations.
        upstream_mechanism: Explanation of why MESA leaves the cells unset.
        downstream_non_read: Summary confirming upstream never reads them.
    """

    mask_id: str
    issue: str
    case: str
    column: str
    zone_lo: int
    zone_hi: int | Literal["nz"]
    relpaths: tuple[str, ...]
    upstream_citations: tuple[str, ...] = ()
    upstream_mechanism: str = ""
    downstream_non_read: str = ""


@dataclasses.dataclass(frozen=True)
class ParsedTextTable:
    """Parsed 6-line-header MESA text table structure.

    Attributes:
        header_scalars: Mapping of line-2 scalar names to raw line-3 tokens.
        columns: Body column names from line 6 in table order.
        col_index: Mapping from column name to 0-based column index.
        zone_col: 0-based index of the ``zone`` column.
        row_zones: 1-based zone numbers parsed from rows ``7..``.
        nz: Maximum zone number in the table.
        parts: Sequence of ``(body, eol)`` tuples for every line in the file.
    """

    header_scalars: dict[str, str]
    columns: tuple[str, ...]
    col_index: dict[str, int]
    zone_col: int
    row_zones: tuple[int, ...]
    nz: int
    parts: tuple[tuple[str, str], ...]


CCSN_MASK = MaskSpec(
    mask_id="ccsn_iip_dudt_rti_zone1",
    issue="#1770",
    case="star/ccsn_IIp",
    column="dudt_RTI",
    zone_lo=1,
    zone_hi=1,
    relpaths=("LOGS_part1/profile1.data", "LOGS_part1/profile2.data"),
    upstream_citations=(
        "star/defaults/controls.defaults:11584",
        "star/private/alloc.f90:607-608",
        "star/private/alloc.f90:1458-1469",
        "star/private/alloc.f90:1753-1759",
        "star/test_suite/ccsn_IIp/inlist_shock_common:3-4",
        "star/test_suite/ccsn_IIp/inlist_shock_part1:45",
        "star/private/hydro_eqns.f90:176-184",
        "star/private/hydro_eqns.f90:766-767",
        "star/private/hydro_eqns.f90:791-796",
        "star/private/hydro_eqns.f90:1103-1121",
        "star/private/hydro_riemann.f90:52-58",
        "star/private/hydro_riemann.f90:283",
        "star/private/profile_getval.f90:1332-1333",
        "star/private/profile.f90:885-892",
    ),
    upstream_mechanism=(
        "inlist_shock_common sets RTI_flag = .true. and inlist_shock_part1 "
        "sets use_fixed_vsurf_outer_BC = .true.. alloc.f90 allocates "
        "s% dudt_RTI unzeroed (zero_when_allocate = .false. and "
        "fill_arrays_with_NaNs = .false.). hydro_eqns.f90 runs "
        "do1_Riemann_momentum_eqn only for k > 1 and routes fixed-vsurf BCs "
        "to set_fixed_vsurf_outer_BC instead of set_momentum_BC / "
        "do_surf_Riemann_dudt_eqn, leaving s% dudt_RTI(1) unset when "
        "profile_getval.f90 writes it."
    ),
    downstream_non_read=(
        "Recursive search over star/, binary/, and astero/ (.f90/.inc) "
        "confirms s% dudt_RTI appears only in alloc.f90:607-608, "
        "hydro_riemann.f90:283 (write-only for k > 1 or momentum BC), and "
        "profile_getval.f90:1333 (profile output only)."
    ),
)

PPISN_MASK_R = MaskSpec(
    mask_id="ppisn_prehydro_flux_limit_r",
    issue="#1771",
    case="star/ppisn",
    column="flux_limit_R",
    zone_lo=2,
    zone_hi="nz",
    relpaths=("LOGS/prehydro_prof001.data",),
    upstream_citations=(
        "star/defaults/controls.defaults:11584",
        "star/test_suite/ppisn/inlist_ppisn:68",
        "star/private/alloc.f90:764-767",
        "star/private/alloc.f90:1458-1469",
        "star/private/alloc.f90:1753-1795",
        "star/private/read_model.f90:146-147",
        "star/private/adjust_mesh.f90:319",
        "star/private/adjust_mesh_split_merge.f90:1008",
        "star/test_suite/ppisn/src/run_star_extras.f90:1138-1153",
        "star/test_suite/ppisn/inlist_hydro_on:11",
        "star/private/profile_getval.f90:776-784",
        "star/private/profile.f90:885-892",
        "star/private/hydro_eqns.f90:258-259",
        "star/private/hydro_temperature.f90:111-123",
    ),
    upstream_mechanism=(
        "read_model.f90 zeroes s% flux_limit_R on initial load, but "
        "pre-hydro remeshing reallocates unzeroed arrays via alloc.f90 while "
        "use_dPrad_dm_form_of_T_gradient_eqn is false. At model 2099, ppisn "
        "extras_start_step reads inlist_hydro_on and writes "
        "LOGS/prehydro_prof001.data before any solver step runs. "
        "profile_getval.f90 prints 0d0 at k = 1 and reads unset heap slots "
        "for k = 2..nz."
    ),
    downstream_non_read=(
        "Recursive search over star/, binary/, and astero/ (.f90/.inc) "
        "confirms s% flux_limit_R appears only in alloc.f90:764, "
        "read_model.f90:146, profile_getval.f90:778, and "
        "hydro_temperature.f90:111-123 where the next step overwrites "
        "s% flux_limit_R(k) = 0._dp before optional flux limiting."
    ),
)

PPISN_MASK_LAMBDA = MaskSpec(
    mask_id="ppisn_prehydro_flux_limit_lambda",
    issue="#1771",
    case="star/ppisn",
    column="flux_limit_lambda",
    zone_lo=2,
    zone_hi="nz",
    relpaths=("LOGS/prehydro_prof001.data",),
    upstream_citations=PPISN_MASK_R.upstream_citations,
    upstream_mechanism=(
        "Paired with flux_limit_R: alloc.f90 reallocates s% flux_limit_lambda "
        "unzeroed during pre-hydro remeshing, and ppisn extras_start_step "
        "writes LOGS/prehydro_prof001.data immediately after reading "
        "inlist_hydro_on and before any solver step runs. profile_getval.f90 "
        "prints 1d0 at k = 1 and reads unset heap slots for k = 2..nz."
    ),
    downstream_non_read=(
        "Recursive search over star/, binary/, and astero/ (.f90/.inc) "
        "confirms s% flux_limit_lambda appears only in alloc.f90:766, "
        "read_model.f90:147, profile_getval.f90:781, and "
        "hydro_temperature.f90:112-123 where the next step overwrites "
        "s% flux_limit_lambda(k) = 0._dp before optional flux limiting."
    ),
)

ALL_MASKS: tuple[MaskSpec, ...] = (
    CCSN_MASK,
    PPISN_MASK_R,
    PPISN_MASK_LAMBDA,
)


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_masked_cells(values_by_zone: Mapping[int, str]) -> str:
    """Return deterministic SHA-256 digest over ``zone:value`` pairs."""
    lines = [
        f"{zone}:{values_by_zone[zone]}" for zone in sorted(values_by_zone)
    ]
    return sha256_bytes("\n".join(lines).encode("utf-8"))


def _split_eol(line: str) -> tuple[str, str]:
    """Return ``(body, line_ending)`` preserving LF, CRLF, or EOF."""
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith("\n"):
        return line[:-1], "\n"
    return line, ""


def _resolve_zone_hi(mask: MaskSpec, nz: int) -> int:
    """Resolve ``mask.zone_hi`` (int or ``'nz'``) against table ``nz``."""
    return nz if mask.zone_hi == "nz" else int(mask.zone_hi)


def _validate_preamble(
    parts: tuple[tuple[str, str], ...],
) -> tuple[dict[str, str], tuple[str, ...], dict[str, int], int]:
    """Validate the 6-line MESA text-table preamble."""
    hdr_ids = parts[0][0].split()
    hdr_names = parts[1][0].split()
    hdr_vals = [m.group() for m in _TEXT_TOKEN_RE.finditer(parts[2][0])]
    if not hdr_ids or hdr_ids != [str(i) for i in range(1, len(hdr_ids) + 1)]:
        raise ValueError("Invalid MESA header column indices on line 1")
    if len(hdr_names) != len(hdr_ids) or len(hdr_vals) != len(hdr_ids):
        raise ValueError("Header name/value count mismatch on lines 2-3")
    if parts[3][0].strip():
        raise ValueError("Expected blank line 4 in MESA text table")
    body_ids = parts[4][0].split()
    body_names = parts[5][0].split()
    ncols = len(body_ids)
    if not body_ids or body_ids != [str(i) for i in range(1, ncols + 1)]:
        raise ValueError("Invalid MESA body column indices on line 5")
    if len(body_names) != ncols or "zone" not in body_names:
        raise ValueError("Invalid MESA body column names on line 6")
    zone_col = body_names.index("zone")
    col_index = {name: idx for idx, name in enumerate(body_names)}
    scalars = dict(zip(hdr_names, hdr_vals, strict=True))
    return scalars, tuple(body_names), col_index, zone_col


def parse_text_table(raw_bytes: bytes) -> ParsedTextTable:
    """Parse and validate a 6-line-header MESA text table.

    Args:
        raw_bytes: Raw UTF-8 bytes of a MESA profile or text-table artifact.

    Returns:
        Parsed table structure with header scalars, column map, and row zones.

    Raises:
        ValueError: If the file cannot be decoded or violates the 6-line MESA
            text table structure.
    """
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Non-UTF-8 text table: {exc}") from exc
    raw_lines = text.splitlines(keepends=True)
    if len(raw_lines) < 7:
        raise ValueError(
            f"Expected >= 7 lines in MESA text table, got {len(raw_lines)}"
        )
    parts = tuple(_split_eol(ln) for ln in raw_lines)
    scalars, body_names, col_index, zone_col = _validate_preamble(parts)
    ncols = len(body_names)
    row_zones: list[int] = []
    for row_idx, (body, _) in enumerate(parts[6:], start=7):
        toks = list(_TEXT_TOKEN_RE.finditer(body))
        if len(toks) != ncols:
            raise ValueError(
                f"Line {row_idx}: expected {ncols} columns, got {len(toks)}"
            )
        try:
            zone = int(toks[zone_col].group())
        except ValueError as exc:
            raise ValueError(f"Line {row_idx}: non-integer zone token") from exc
        if zone < 1:
            raise ValueError(f"Line {row_idx}: zone {zone} < 1")
        row_zones.append(zone)
    return ParsedTextTable(
        header_scalars=scalars,
        columns=body_names,
        col_index=col_index,
        zone_col=zone_col,
        row_zones=tuple(row_zones),
        nz=max(row_zones),
        parts=parts,
    )


def extract_masked_cell_values(
    raw_bytes: bytes,
    mask: MaskSpec,
) -> dict[int, str]:
    """Extract raw string tokens for every cell targeted by ``mask``.

    Args:
        raw_bytes: Raw UTF-8 bytes of the MESA text table.
        mask: Target column and zone bounds.

    Returns:
        Mapping ``zone -> raw_token`` sorted in file row order.

    Raises:
        ValueError: If ``mask.column`` is absent or zero rows match.
    """
    table = parse_text_table(raw_bytes)
    if mask.column not in table.col_index:
        raise ValueError(
            f"Column {mask.column!r} missing from table for {mask.mask_id}"
        )
    col_i = table.col_index[mask.column]
    hi = _resolve_zone_hi(mask, table.nz)
    out: dict[int, str] = {}
    for row_offset, zone in enumerate(table.row_zones):
        if mask.zone_lo <= zone <= hi:
            body = table.parts[6 + row_offset][0]
            toks = list(_TEXT_TOKEN_RE.finditer(body))
            out[zone] = toks[col_i].group()
    if not out:
        raise ValueError(
            f"Zero zones matched {mask.zone_lo}..{hi} for {mask.mask_id}"
        )
    return out


def normalize_masked_cells_bytes(
    raw_bytes: bytes,
    masks: Sequence[MaskSpec],
    *,
    sentinel_char: str = "*",
) -> bytes:
    """Replace ONLY masked fixed-width cell spans with ``sentinel_char``.

    Preserves line count, line endings, line width, header metadata, every
    unmasked column, and every unmasked zone byte-for-byte so equal normalized
    digests prove bit-exact equality everywhere outside the masked cells.

    Args:
        raw_bytes: Raw UTF-8 bytes of the MESA text table.
        masks: Masks covering columns/zones in this file.
        sentinel_char: Single ASCII character used to overwrite masked fields.

    Returns:
        Normalized UTF-8 bytes of the exact same byte length as ``raw_bytes``.

    Raises:
        ValueError: If ``sentinel_char`` is not a single character, any mask's
            column is missing, or a masked field span is empty.
    """
    if len(sentinel_char) != 1:
        raise ValueError("sentinel_char must be a single character")
    table = parse_text_table(raw_bytes)
    targets: list[tuple[int, int, int]] = []
    for mask in masks:
        if mask.column not in table.col_index:
            raise ValueError(
                f"Column {mask.column!r} missing from table for {mask.mask_id}"
            )
        targets.append(
            (
                table.col_index[mask.column],
                mask.zone_lo,
                _resolve_zone_hi(mask, table.nz),
            )
        )

    out_lines = [body + eol for body, eol in table.parts]
    for row_offset, zone in enumerate(table.row_zones):
        row_cols = [
            col_i for col_i, z_lo, z_hi in targets if z_lo <= zone <= z_hi
        ]
        if not row_cols:
            continue
        body, eol = table.parts[6 + row_offset]
        toks = list(_TEXT_TOKEN_RE.finditer(body))
        chars = list(body)
        for col_i in row_cols:
            span_lo = 0 if col_i == 0 else toks[col_i - 1].end()
            span_hi = toks[col_i].end()
            if span_lo >= span_hi:
                raise ValueError(
                    f"Empty fixed-width span for zone {zone}, col {col_i}"
                )
            chars[span_lo:span_hi] = [sentinel_char] * (span_hi - span_lo)
        out_lines[6 + row_offset] = "".join(chars) + eol
    return "".join(out_lines).encode("utf-8")


def _extract_adjacent_zones(
    raw_bytes: bytes,
    column: str,
    zone_lo: int,
    zone_hi: int,
) -> dict[str, str]:
    """Extract adjacent unmasked boundary zone values if present."""
    table = parse_text_table(raw_bytes)
    col_i = table.col_index[column]
    by_zone: dict[int, str] = {}
    for row_offset, zone in enumerate(table.row_zones):
        toks = list(_TEXT_TOKEN_RE.finditer(table.parts[6 + row_offset][0]))
        by_zone[zone] = toks[col_i].group()
    out: dict[str, str] = {}
    for cand in (zone_lo - 1, zone_hi + 1):
        if cand >= 1 and cand in by_zone and not (zone_lo <= cand <= zone_hi):
            out[f"zone_{cand}"] = by_zone[cand]
    return out


def _summarize_mask_runs(
    relpath: str,
    run_bytes: Mapping[str, bytes],
    labels: Sequence[str],
    ref_tbl: ParsedTextTable,
    mask: MaskSpec,
) -> dict[str, Any]:
    """Compute per-run masked-cell digests and raw values for one mask."""
    col_idx_1based = ref_tbl.col_index[mask.column] + 1
    hi_resolved = _resolve_zone_hi(mask, ref_tbl.nz)
    cells_by_run: dict[str, dict[int, str]] = {}
    mask_run_entries: dict[str, dict[str, Any]] = {}
    adj_by_run: list[dict[str, str]] = []
    for label in labels:
        raw = run_bytes[label]
        cell_map = extract_masked_cell_values(raw, mask)
        cells_by_run[label] = cell_map
        ordered_vals = [cell_map[z] for z in sorted(cell_map)]
        unique_vals = list(dict.fromkeys(ordered_vals))
        mask_run_entries[label] = {
            "masked_cells_sha256": sha256_masked_cells(cell_map),
            "masked_cell_count": len(ordered_vals),
            "distinct_values_count": len(unique_vals),
            "unique_raw_values": unique_vals[:16],
            "masked_cell_raw_values": ordered_vals,
        }
        adj_by_run.append(
            _extract_adjacent_zones(raw, mask.column, mask.zone_lo, hi_resolved)
        )
    if any(adj != adj_by_run[0] for adj in adj_by_run[1:]):
        raise ValueError(
            f"{relpath} ({mask.mask_id}): adjacent boundary zone differs"
        )
    zones_sorted = sorted(cells_by_run[labels[0]])
    differing_cells = sum(
        1
        for z in zones_sorted
        if len({cells_by_run[lbl][z] for lbl in labels}) > 1
    )
    if differing_cells == 0:
        raise ValueError(
            f"{relpath} ({mask.mask_id}): zero masked cells differed"
        )
    return {
        "mask_id": mask.mask_id,
        "column": mask.column,
        "column_index_1based": col_idx_1based,
        "zones_evaluated": {
            "lo": mask.zone_lo,
            "hi": hi_resolved,
            "count": len(zones_sorted),
        },
        "cells_differing_across_runs": differing_cells,
        "adjacent_unmasked_zones_all_runs": adj_by_run[0],
        "runs": mask_run_entries,
    }


def _verify_matching_tables(
    relpath: str,
    run_bytes: Mapping[str, bytes],
) -> tuple[list[str], ParsedTextTable]:
    """Parse all runs and confirm shared table layout and model_number."""
    parsed_by_run = {
        label: parse_text_table(raw) for label, raw in run_bytes.items()
    }
    labels = list(run_bytes.keys())
    ref_tbl = parsed_by_run[labels[0]]
    for label in labels[1:]:
        tbl = parsed_by_run[label]
        if tbl.columns != ref_tbl.columns or tbl.row_zones != ref_tbl.row_zones:
            raise ValueError(
                f"{relpath}: structure differs between {labels[0]} and {label}"
            )
        if tbl.header_scalars.get("model_number") != (
            ref_tbl.header_scalars.get("model_number")
        ):
            raise ValueError(f"{relpath}: model_number differs across runs")
    return labels, ref_tbl


def analyze_file_runs(
    relpath: str,
    run_bytes: Mapping[str, bytes],
    file_masks: Sequence[MaskSpec],
) -> dict[str, Any]:
    """Compare one text-table file across allocator perturbation runs.

    Args:
        relpath: Case-relative path (e.g. ``LOGS_part1/profile1.data``).
        run_bytes: Mapping from run label (e.g. ``unperturbed``) to file bytes.
        file_masks: Masks covering columns within ``relpath``.

    Returns:
        Structured dictionary with whole-file raw and masked-normalized
        SHA-256 digests plus per-mask, per-run cell values and SHA-256 digests.

    Raises:
        ValueError: If fewer than two runs are supplied, files differ outside
            the masked cells, or raw files fail to show allocator variation.
    """
    if len(run_bytes) < 2:
        raise ValueError("Need at least two runs to compare")
    if not file_masks:
        raise ValueError(f"No masks supplied for {relpath}")

    labels, ref_tbl = _verify_matching_tables(relpath, run_bytes)
    file_runs: dict[str, dict[str, Any]] = {}
    raw_digests: set[str] = set()
    norm_digests: set[str] = set()
    for label, raw in run_bytes.items():
        raw_sha = sha256_bytes(raw)
        norm_bytes = normalize_masked_cells_bytes(raw, file_masks)
        norm_sha = sha256_bytes(norm_bytes)
        raw_digests.add(raw_sha)
        norm_digests.add(norm_sha)
        file_runs[label] = {
            "whole_file_bytes": len(raw),
            "whole_file_sha256": raw_sha,
            "masked_normalized_whole_file_sha256": norm_sha,
        }

    if len(norm_digests) != 1:
        raise ValueError(
            f"{relpath}: unmasked bytes differ across runs: {file_runs!r}"
        )
    if len(raw_digests) < 2:
        raise ValueError(
            f"{relpath}: raw bytes identical across runs (no uninit evidence)"
        )

    per_mask = {
        mask.mask_id: _summarize_mask_runs(
            relpath, run_bytes, labels, ref_tbl, mask
        )
        for mask in file_masks
    }
    model_num_raw = ref_tbl.header_scalars.get("model_number", "0")
    return {
        "relpath": relpath,
        "model_number": int(model_num_raw),
        "num_zones": ref_tbl.nz,
        "total_columns": len(ref_tbl.columns),
        "masked_columns": [m.column for m in file_masks],
        "raw_whole_files_differ": True,
        "masked_normalized_whole_files_identical": True,
        "masked_normalized_shared_sha256": next(iter(norm_digests)),
        "all_other_bytes_identical": True,
        "runs": file_runs,
        "masks": per_mask,
    }


def compare_directory_files(
    dirs_by_run: Mapping[str, pathlib.Path],
) -> dict[str, Any]:
    """Verify every file inside a stage directory matches byte-for-byte.

    Args:
        dirs_by_run: Mapping from run label to directory path.

    Returns:
        Summary with per-file byte sizes and shared SHA-256 digests.

    Raises:
        ValueError: If any directory is missing, file sets differ, or any file
            differs in bytes across runs.
    """
    labels = list(dirs_by_run.keys())
    if len(labels) < 2:
        raise ValueError("Need at least two run directories")
    file_maps: dict[str, dict[str, bytes]] = {}
    for label, root in dirs_by_run.items():
        if not root.is_dir():
            raise ValueError(f"Missing directory for {label}: {root}")
        file_maps[label] = {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(root.rglob("*"))
            if path.is_file()
        }
    ref_keys = sorted(file_maps[labels[0]])
    for label in labels[1:]:
        if sorted(file_maps[label]) != ref_keys:
            raise ValueError(
                f"Directory file list mismatch between {labels[0]} and {label}"
            )
    files_out: dict[str, dict[str, Any]] = {}
    for rel in ref_keys:
        shas = {sha256_bytes(file_maps[lbl][rel]) for lbl in labels}
        if len(shas) != 1:
            raise ValueError(
                f"Prerequisite file {rel} differs across perturbation runs"
            )
        files_out[rel] = {
            "bytes": len(file_maps[labels[0]][rel]),
            "sha256": next(iter(shas)),
        }
    return {
        "identical": True,
        "file_count": len(ref_keys),
        "files": files_out,
    }


def validate_isolated_work_dir(
    work_dir: pathlib.Path,
    forbidden_roots: Sequence[tuple[str, pathlib.Path]],
) -> pathlib.Path:
    """Reject ``work_dir`` if equal to or nested with any forbidden root."""
    resolved = work_dir.resolve()
    for label, root in forbidden_roots:
        root_res = root.resolve()
        if (
            resolved == root_res
            or resolved.is_relative_to(root_res)
            or root_res.is_relative_to(resolved)
        ):
            raise ValueError(
                f"--work-dir ({resolved}) must not equal or nest with "
                f"{label} ({root_res})"
            )
    return resolved


def _snapshot_tree(root: pathlib.Path) -> dict[str, tuple[int, int, int]]:
    """Snapshot file types, sizes, and mtimes under ``root``."""
    root_real = os.path.realpath(root)
    snap: dict[str, tuple[int, int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(
        root_real, topdown=True, followlinks=False
    ):
        for name in (*dirnames, *filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root_real)
            st = os.lstat(full)
            snap[rel] = (
                stat.S_IFMT(st.st_mode),
                st.st_size,
                st.st_mtime_ns,
            )
    return snap


def _verify_tree_unchanged(
    root: pathlib.Path,
    before: Mapping[str, tuple[int, int, int]],
    context: str,
) -> None:
    """Raise ``RuntimeError`` if any entry under ``root`` changed."""
    after = _snapshot_tree(root)
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    modified = sorted(
        k for k in (set(after) & set(before)) if after[k] != before[k]
    )
    if added or removed or modified:
        raise RuntimeError(
            f"Pristine MESA_DIR modified during {context}: "
            f"added={added[:5]} removed={removed[:5]} modified={modified[:5]}"
        )


def _clean_build_artifacts(work_case: pathlib.Path) -> None:
    """Remove any copied executable or object files before compiling."""
    for exe in ("star", "binary", "star_astero"):
        p = work_case / exe
        if p.is_file():
            p.unlink()
    mk_dir = work_case / "make"
    if mk_dir.is_dir():
        for item in mk_dir.iterdir():
            if item.is_file() and (
                item.suffix in (".o", ".mod", ".smod") or item.name == ".depend"
            ):
                item.unlink()


def _apply_sysdeps_env(
    env: dict[str, str], mesasdk_root: pathlib.Path, path_parts: list[str]
) -> None:
    """Populate optional ``mesasdk-sysdeps`` search paths into ``env``."""
    sysdeps_raw = env.get("MESA_SYSDEPS_DIR", "").strip()
    sysdeps = (
        pathlib.Path(sysdeps_raw)
        if sysdeps_raw
        else mesasdk_root.parent / "mesasdk-sysdeps"
    )
    if not sysdeps.is_dir():
        return
    multiarch = (
        env.get("MESA_MULTIARCH", "").strip()
        or f"{platform.machine()}-linux-gnu"
    )
    path_parts.extend([str(sysdeps / "bin"), str(sysdeps / "usr" / "bin")])
    lib_dir = str(sysdeps / "usr" / "lib" / multiarch)
    env["LIBRARY_PATH"] = (
        f"{lib_dir}:{env['LIBRARY_PATH']}"
        if env.get("LIBRARY_PATH")
        else lib_dir
    )
    inc_dir = sysdeps / "usr" / "include"
    cpath = f"{inc_dir}:{inc_dir / multiarch}"
    env["CPATH"] = f"{cpath}:{env['CPATH']}" if env.get("CPATH") else cpath


def _build_mesa_env(
    mesa_dir: pathlib.Path,
    mesasdk_root: pathlib.Path,
    caches_dir: pathlib.Path,
    threads: int,
    perturb_value: str | None,
) -> dict[str, str]:
    """Construct isolated MESA environment with private ``MESA_CACHES_DIR``."""
    env = os.environ.copy()
    sdk_bin = mesasdk_root / "bin"
    ver_cmd = sdk_bin / "mesasdk_version"
    if not ver_cmd.is_file():
        raise FileNotFoundError(f"Missing mesasdk_version in {sdk_bin}")
    sdk_version = subprocess.check_output(
        [str(ver_cmd)], text=True, encoding="utf-8"
    ).strip()
    path_parts = [str(sdk_bin)]
    _apply_sysdeps_env(env, mesasdk_root, path_parts)
    if env.get("PATH"):
        path_parts.append(env["PATH"])
    env["PATH"] = os.pathsep.join(path_parts)
    env["MESA_DIR"] = str(mesa_dir)
    env["MESASDK_ROOT"] = str(mesasdk_root)
    env["MESASDK_VERSION"] = sdk_version
    env["MESASDK_MATH_SLOT"] = "crmath"
    env["PGPLOT_DIR"] = str(mesasdk_root / "lib" / "pgplot")
    env["MESA_CACHES_DIR"] = str(caches_dir)
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["MESA_SKIP_OPTIONAL"] = "t"
    env.pop("DISPLAY", None)
    if perturb_value is None:
        env.pop("MALLOC_PERTURB_", None)
    else:
        env["MALLOC_PERTURB_"] = perturb_value
    return env


def _run_logged(
    cmd: list[str],
    cwd: pathlib.Path,
    env: Mapping[str, str],
    log_path: pathlib.Path,
    timeout_sec: int,
) -> float:
    """Run ``cmd`` in ``cwd`` capturing stdout/stderr to ``log_path``."""
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=dict(env),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            timeout=timeout_sec,
            check=False,
        )
    if proc.returncode != 0:
        tail = "\n".join(
            log_path.read_text(encoding="utf-8", errors="replace").splitlines()[
                -30:
            ]
        )
        raise RuntimeError(
            f"Command {cmd!r} failed in {cwd} (rc={proc.returncode}):\n{tail}"
        )
    return round(time.monotonic() - t0, 3)


def _prepare_ppisn_cap(work_case: pathlib.Path) -> None:
    """Append a ``max_model_number = 2100`` inlist to disposable ``ppisn``."""
    cap_inlist = work_case / "inlist_model_cap"
    cap_inlist.write_text(
        "&star_job\n"
        "   required_termination_code_string = 'max_model_number'\n"
        "/\n"
        "&controls\n"
        "   max_model_number = 2100\n"
        "/\n",
        encoding="utf-8",
    )
    header_path = work_case / "inlist_pulses_header"
    text = header_path.read_text(encoding="utf-8")
    sj_target = "   extra_star_job_inlist_name(1) = 'inlist_pulses'"
    sj_replacement = (
        f"{sj_target}\n"
        "   read_extra_star_job_inlist(2) = .true.\n"
        "   extra_star_job_inlist_name(2) = 'inlist_model_cap'"
    )
    if sj_target not in text:
        raise RuntimeError(f"Could not locate star_job anchor in {header_path}")
    text = text.replace(sj_target, sj_replacement, 1)
    ctrl_target = "   extra_controls_inlist_name(1) = 'inlist_pulses'"
    ctrl_replacement = (
        f"{ctrl_target}\n"
        "   read_extra_controls_inlist(2) = .true.\n"
        "   extra_controls_inlist_name(2) = 'inlist_model_cap'"
    )
    if ctrl_target not in text:
        raise RuntimeError(f"Could not locate controls anchor in {header_path}")
    header_path.write_text(
        text.replace(ctrl_target, ctrl_replacement, 1), encoding="utf-8"
    )


def _probe_toolchain(
    mesa_dir: pathlib.Path,
    mesasdk_root: pathlib.Path,
    env: Mapping[str, str],
) -> dict[str, str]:
    """Query MESA version, SDK version, compiler, and glibc cleanly."""
    ver_file = (
        (mesa_dir / "data" / "version_number")
        .read_text(encoding="utf-8")
        .strip()
    )
    release = ver_file.lstrip("r")
    sdk_ver = env["MESASDK_VERSION"]
    gfortran_out = (
        subprocess.check_output(
            [str(mesasdk_root / "bin" / "gfortran"), "--version"],
            text=True,
            encoding="utf-8",
            env=dict(env),
        )
        .splitlines()[0]
        .strip()
    )
    ldd_out = (
        subprocess.check_output(
            ["ldd", "--version"], text=True, encoding="utf-8"
        )
        .splitlines()[0]
        .strip()
    )
    return {
        "mesa_release": release,
        "mesa_version_file": ver_file,
        "mesa_sdk_version": sdk_ver,
        "compiler": gfortran_out,
        "libc": ldd_out,
    }


def _compile_template(
    case_name: str,
    mesa_dir: pathlib.Path,
    mesasdk_root: pathlib.Path,
    caches_dir: pathlib.Path,
    work_dir: pathlib.Path,
    threads: int,
    timeout_sec: int,
    *,
    reuse_existing: bool = False,
) -> pathlib.Path:
    """Copy a pristine MESA test_suite case into ``work_dir`` and compile."""
    src_case = mesa_dir / "star" / "test_suite" / case_name
    if not src_case.is_dir():
        raise FileNotFoundError(f"Missing MESA case directory: {src_case}")
    tpl = work_dir / f"build_{case_name}"
    if reuse_existing and (tpl / "star").is_file():
        return tpl
    if tpl.exists():
        shutil.rmtree(tpl)
    shutil.copytree(src_case, tpl, symlinks=False)
    _clean_build_artifacts(tpl)
    if case_name == "ppisn":
        _prepare_ppisn_cap(tpl)
    env = _build_mesa_env(mesa_dir, mesasdk_root, caches_dir, threads, None)
    _run_logged(
        ["make", "-C", "make", f"MESA_DIR={mesa_dir}"],
        tpl,
        env,
        tpl / "mk.log",
        timeout_sec,
    )
    if not (tpl / "star").is_file():
        raise RuntimeError(f"Compiled binary missing in {tpl}")
    return tpl


def _case_run_script(case_name: str) -> tuple[str, tuple[str, ...]]:
    """Return bash script body and required outputs for a case slice."""
    # MESA's test_suite_helpers reads optional $3 directly without default
    # expansion (`[ -n "$3" ]`), so omit `set -u` when sourcing it.
    if case_name == "ccsn_IIp":
        body = (
            "#!/usr/bin/env bash\n"
            "set -eo pipefail\n"
            'source "${MESA_DIR}/star/test_suite/test_suite_helpers"\n'
            "do_one inlist_infall_header finished_infall.mod LOGS_part_infall\n"
            "do_one inlist_end_infall_header ready_for_edep.mod "
            "LOGS_part_end_infall\n"
            "do_one inlist_edep_header done_with_edep.mod LOGS_part_edep\n"
            "do_one inlist_shock_part1_header shock_part1.mod LOGS_part1\n"
        )
        req = (
            "shock_part1.mod",
            "LOGS_part1/profile1.data",
            "LOGS_part1/profile2.data",
        )
        return body, req
    if case_name == "ppisn":
        body = (
            "#!/usr/bin/env bash\n"
            "set -eo pipefail\n"
            'source "${MESA_DIR}/star/test_suite/test_suite_helpers"\n'
            "cp standard_he_dep.mod he_dep.mod\n"
            "do_one inlist_pulses_header final.mod\n"
        )
        return body, ("LOGS/prehydro_prof001.data", "final.mod")
    raise ValueError(f"Unsupported case {case_name!r}")


def _can_reuse_run(
    run_dir: pathlib.Path,
    required: Sequence[str],
) -> float | None:
    """Return elapsed seconds if ``run_dir`` holds a completed run."""
    rn_script = run_dir / ".rn_evidence.sh"
    out_txt = run_dir / "out.txt"
    if not (rn_script.is_file() and out_txt.is_file()):
        return None
    if not all((run_dir / rel).is_file() for rel in required):
        return None
    tail = out_txt.read_text(encoding="utf-8", errors="replace")
    if "termination code:" not in tail:
        return None
    elapsed = out_txt.stat().st_mtime - rn_script.stat().st_mtime
    return round(max(0.0, elapsed), 2)


def _run_case_perturbation(
    case_name: str,
    template_dir: pathlib.Path,
    perturb_val: str | None,
    mesa_dir: pathlib.Path,
    mesasdk_root: pathlib.Path,
    caches_dir: pathlib.Path,
    work_dir: pathlib.Path,
    threads: int,
    timeout_sec: int,
    *,
    reuse_existing: bool = False,
) -> tuple[pathlib.Path, float]:
    """Execute one compiled case slice under a specific ``MALLOC_PERTURB_``."""
    slug = "unperturbed" if perturb_val is None else f"perturb_{perturb_val}"
    run_dir = work_dir / f"{case_name}__{slug}"
    rn_body, required = _case_run_script(case_name)
    if reuse_existing:
        reused_wall = _can_reuse_run(run_dir, required)
        if reused_wall is not None:
            return run_dir, reused_wall
    if run_dir.exists():
        shutil.rmtree(run_dir)
    shutil.copytree(template_dir, run_dir, symlinks=False)
    rn_script = run_dir / ".rn_evidence.sh"
    rn_script.write_text(rn_body, encoding="utf-8")
    rn_script.chmod(0o755)
    env = _build_mesa_env(
        mesa_dir, mesasdk_root, caches_dir, threads, perturb_val
    )
    wall = _run_logged(
        ["bash", str(rn_script)],
        run_dir,
        env,
        run_dir / "out.txt",
        timeout_sec,
    )
    for rel in required:
        if not (run_dir / rel).is_file():
            raise RuntimeError(f"{run_dir} missing expected output {rel}")
    return run_dir, wall


def _build_finding_entry(
    mask: MaskSpec,
    file_reports: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Build one top-level ``findings`` item from per-file run reports."""
    finding_files: list[dict[str, Any]] = []
    for report in file_reports:
        mask_detail = report["masks"][mask.mask_id]
        finding_files.append(
            {
                "relpath": report["relpath"],
                "model_number": report["model_number"],
                "num_zones": report["num_zones"],
                "total_columns": report["total_columns"],
                "column_index_1based": mask_detail["column_index_1based"],
                "zones_evaluated": mask_detail["zones_evaluated"],
                "cells_differing_across_runs": mask_detail[
                    "cells_differing_across_runs"
                ],
                "all_other_bytes_identical": report[
                    "all_other_bytes_identical"
                ],
                "raw_whole_files_differ": report["raw_whole_files_differ"],
                "masked_normalized_whole_files_identical": report[
                    "masked_normalized_whole_files_identical"
                ],
                "masked_normalized_shared_sha256": report[
                    "masked_normalized_shared_sha256"
                ],
                "adjacent_unmasked_zones_all_runs": mask_detail[
                    "adjacent_unmasked_zones_all_runs"
                ],
                "whole_file_runs": report["runs"],
                "masked_cell_runs": mask_detail["runs"],
            }
        )
    return {
        "mask_id": mask.mask_id,
        "issue": mask.issue,
        "case": mask.case,
        "column": mask.column,
        "zones": {"lo": mask.zone_lo, "hi": mask.zone_hi},
        "files": finding_files,
        "upstream_citations": list(mask.upstream_citations),
        "upstream_mechanism": mask.upstream_mechanism,
        "downstream_non_read_confirmed": mask.downstream_non_read,
    }


def _build_method_block(threads: int) -> dict[str, Any]:
    """Build the ``method`` provenance section of the evidence payload."""
    return {
        "description": (
            "Pristine MESA 26.4.1 test_suite cases compiled in isolated "
            "workdirs and run with MESA_SKIP_OPTIONAL=t, "
            f"OMP_NUM_THREADS={threads}, OPENBLAS_NUM_THREADS={threads} "
            "under three allocator states: unperturbed glibc heap, "
            "MALLOC_PERTURB_=90, and MALLOC_PERTURB_=170."
        ),
        "threads": threads,
        "mesa_skip_optional": True,
        "perturb_encodings": [
            {
                "env_var": "MALLOC_PERTURB_=90",
                "env_decimal": 90,
                "env_hex": "0x5A",
                "heap_fill_byte_hex": "0xA5",
                "bit_rule": "~90 & 0xFF",
                "ieee754_float64_hex": "0xA5A5A5A5A5A5A5A5",
                "formatted_value": "-2.4983353906949635E-127",
            },
            {
                "env_var": "MALLOC_PERTURB_=170",
                "env_decimal": 170,
                "env_hex": "0xAA",
                "heap_fill_byte_hex": "0x55",
                "bit_rule": "~170 & 0xFF",
                "ieee754_float64_hex": "0x5555555555555555",
                "formatted_value": "1.1945305291614955E+103",
            },
        ],
        "note": (
            "In MESA star/private/profile.f90:890, unperturbed heap "
            "patterns matching is_bad(val) (NaN/Inf) are clamped to 1d99 "
            "(9.9999999999999997E+098), whereas finite bit patterns "
            "(0xA5..., 0x55..., subnormal pointers) print verbatim."
        ),
    }


def build_evidence_payload(
    *,
    toolchain: Mapping[str, str],
    threads: int,
    ccsn_dirs: Mapping[str, pathlib.Path],
    ppisn_dirs: Mapping[str, pathlib.Path],
    ccsn_walls: Mapping[str, float],
    ppisn_walls: Mapping[str, float],
) -> dict[str, Any]:
    """Assemble the complete JSON evidence payload from MESA run directories."""
    ccsn_prereqs = {
        stage_dir: compare_directory_files(
            {lbl: root / stage_dir for lbl, root in ccsn_dirs.items()}
        )
        for stage_dir in (
            "LOGS_part_infall",
            "LOGS_part_end_infall",
            "LOGS_part_edep",
        )
    }
    ccsn_files = [
        analyze_file_runs(
            rel,
            {lbl: (root / rel).read_bytes() for lbl, root in ccsn_dirs.items()},
            (CCSN_MASK,),
        )
        for rel in CCSN_MASK.relpaths
    ]
    ppisn_files = [
        analyze_file_runs(
            rel,
            {
                lbl: (root / rel).read_bytes()
                for lbl, root in ppisn_dirs.items()
            },
            (PPISN_MASK_R, PPISN_MASK_LAMBDA),
        )
        for rel in PPISN_MASK_R.relpaths
    ]
    findings = [
        _build_finding_entry(mask, reports)
        for mask, reports in (
            (CCSN_MASK, ccsn_files),
            (PPISN_MASK_R, ppisn_files),
            (PPISN_MASK_LAMBDA, ppisn_files),
        )
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "title": (
            "Two-byte MALLOC_PERTURB_ evidence for heap-uninitialized "
            "MESA 26.4.1 text table entries"
        ),
        "generator": GENERATOR_RELPATH,
        "mesa_release": toolchain["mesa_release"],
        "mesa_version_file": toolchain["mesa_version_file"],
        "mesa_sdk_version": toolchain["mesa_sdk_version"],
        "compiler": toolchain["compiler"],
        "libc": toolchain["libc"],
        "method": _build_method_block(threads),
        "case_runs": {
            "star/ccsn_IIp": {
                "scope": "stages 1-4 (infall through shock_part1)",
                "stages_executed": [
                    "inlist_infall_header",
                    "inlist_end_infall_header",
                    "inlist_edep_header",
                    "inlist_shock_part1_header",
                ],
                "wall_time_sec_by_run": dict(ccsn_walls),
                "prerequisite_stages_identical_all_runs": ccsn_prereqs,
                "files": ccsn_files,
            },
            "star/ppisn": {
                "scope": "models 1590-2100 (from standard_he_dep.mod)",
                "stage_executed": "inlist_pulses_header (capped at model 2100)",
                "wall_time_sec_by_run": dict(ppisn_walls),
                "files": ppisn_files,
            },
        },
        "findings": findings,
    }


def _assert_public_safe_json(payload_text: str) -> None:
    """Fail if serialized JSON contains host-specific path tokens."""
    for token in _FORBIDDEN_PATH_TOKENS:
        if token in payload_text:
            raise ValueError(
                f"Evidence JSON contains forbidden path token {token!r}"
            )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compile and run MESA 26.4.1 ccsn_IIp (stages 1-4) and ppisn "
            "(models 1590-2100) under unperturbed / MALLOC_PERTURB_={90,170} "
            "and write text-table mask evidence JSON."
        )
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        required=True,
        help="Path to pristine read-only MESA 26.4.1 checkout.",
    )
    parser.add_argument(
        "--mesasdk-root",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("MESASDK_ROOT", "")),
        help="Path to MESA SDK root (defaults to $MESASDK_ROOT).",
    )
    parser.add_argument(
        "--work-dir",
        type=pathlib.Path,
        required=True,
        help="Disposable work directory for builds, runs, and MESA caches.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[2] / DEFAULT_REL_OUT,
        help="Destination JSON path.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="OMP_NUM_THREADS and OPENBLAS_NUM_THREADS value (default: 4).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=1800,
        help="Per-command wall timeout in seconds (default: 1800).",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="Preserve disposable build/run directories under --work-dir.",
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help=(
            "Reuse compiled build_* and completed run directories in "
            "--work-dir when present."
        ),
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def _validate_cli_paths(
    ns: argparse.Namespace,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Validate CLI directory inputs and return resolved paths."""
    if ns.threads < 1:
        raise ValueError(f"--threads must be >= 1, got {ns.threads}")
    mesa_dir = ns.mesa_dir.resolve()
    if not (mesa_dir / "data" / "version_number").is_file():
        raise FileNotFoundError(
            f"--mesa-dir does not look like a MESA tree: {mesa_dir}"
        )
    if not str(ns.mesasdk_root):
        raise ValueError(
            "Provide --mesasdk-root or set MESASDK_ROOT in the environment"
        )
    mesasdk_root = ns.mesasdk_root.resolve()
    if not (mesasdk_root / "bin" / "mesasdk_version").is_file():
        raise FileNotFoundError(
            f"--mesasdk-root missing bin/mesasdk_version: {mesasdk_root}"
        )
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    work_dir = validate_isolated_work_dir(
        ns.work_dir,
        (
            ("mesa-dir", mesa_dir),
            ("mesasdk-root", mesasdk_root),
            ("repo-root", repo_root),
        ),
    )
    return mesa_dir, mesasdk_root, work_dir


def _run_all_perturbations(
    case_name: str,
    template_dir: pathlib.Path,
    mesa_dir: pathlib.Path,
    mesasdk_root: pathlib.Path,
    caches_dir: pathlib.Path,
    work_dir: pathlib.Path,
    threads: int,
    timeout_sec: int,
    *,
    reuse_existing: bool = False,
) -> tuple[dict[str, pathlib.Path], dict[str, float]]:
    """Run all three allocator states for one compiled case."""
    dirs: dict[str, pathlib.Path] = {}
    walls: dict[str, float] = {}
    for label, perturb in RUN_LABELS:
        run_dir, wall = _run_case_perturbation(
            case_name,
            template_dir,
            perturb,
            mesa_dir,
            mesasdk_root,
            caches_dir,
            work_dir,
            threads,
            timeout_sec,
            reuse_existing=reuse_existing,
        )
        dirs[label] = run_dir
        walls[label] = wall
    return dirs, walls


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for capturing MESA text-table perturbation evidence."""
    ns = _parse_args(argv)
    mesa_dir, mesasdk_root, work_dir = _validate_cli_paths(ns)
    work_dir.mkdir(parents=True, exist_ok=True)
    caches_dir = work_dir / "mesa_caches"
    caches_dir.mkdir(parents=True, exist_ok=True)

    mesa_data_before = _snapshot_tree(mesa_dir / "data")
    mesa_cases_before = {
        name: _snapshot_tree(mesa_dir / "star" / "test_suite" / name)
        for name in ("ccsn_IIp", "ppisn")
    }
    base_env = _build_mesa_env(
        mesa_dir, mesasdk_root, caches_dir, ns.threads, None
    )
    toolchain = _probe_toolchain(mesa_dir, mesasdk_root, base_env)

    ccsn_tpl = _compile_template(
        "ccsn_IIp",
        mesa_dir,
        mesasdk_root,
        caches_dir,
        work_dir,
        ns.threads,
        ns.timeout_sec,
        reuse_existing=ns.reuse_existing,
    )
    ppisn_tpl = _compile_template(
        "ppisn",
        mesa_dir,
        mesasdk_root,
        caches_dir,
        work_dir,
        ns.threads,
        ns.timeout_sec,
        reuse_existing=ns.reuse_existing,
    )
    ccsn_dirs, ccsn_walls = _run_all_perturbations(
        "ccsn_IIp",
        ccsn_tpl,
        mesa_dir,
        mesasdk_root,
        caches_dir,
        work_dir,
        ns.threads,
        ns.timeout_sec,
        reuse_existing=ns.reuse_existing,
    )
    ppisn_dirs, ppisn_walls = _run_all_perturbations(
        "ppisn",
        ppisn_tpl,
        mesa_dir,
        mesasdk_root,
        caches_dir,
        work_dir,
        ns.threads,
        ns.timeout_sec,
        reuse_existing=ns.reuse_existing,
    )

    _verify_tree_unchanged(mesa_dir / "data", mesa_data_before, "evidence run")
    for case_name, before_snap in mesa_cases_before.items():
        _verify_tree_unchanged(
            mesa_dir / "star" / "test_suite" / case_name,
            before_snap,
            f"evidence run ({case_name})",
        )

    payload = build_evidence_payload(
        toolchain=toolchain,
        threads=ns.threads,
        ccsn_dirs=ccsn_dirs,
        ppisn_dirs=ppisn_dirs,
        ccsn_walls=ccsn_walls,
        ppisn_walls=ppisn_walls,
    )
    rendered = json.dumps(payload, indent=2) + "\n"
    _assert_public_safe_json(rendered)
    out_path = ns.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")

    if not ns.keep_work:
        shutil.rmtree(work_dir)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
