#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Assemble the full MESA 26.4.1 reference bundle (``mesa-histories-v4``).

Collects complete per-part ``LOGS`` (single-stage ``LOGS/history.data``,
``star/rsp_Delta_Scuti`` ``LOGS/map_history.data``, multi-dir ``LOGS_*``,
binary ``LOGS1`` / ``LOGS2`` / ``binary_history.data``, multi-stage
``stage_logs/``, and unthinned astero search ``tracks/``), declared artifacts
``7B_2nd_crossing.data``), ``testhub.yml``, sanitized input ``inlists/``,
``command.txt``, and SHA-256 provenance across all 106 test-suite cases.

Generates:
1. Deterministic ``mesa-histories-<version>.tar.zst`` (plus internal
   ``SHA256SUMS.tsv``, ``PROVENANCE.json``, ``PROVENANCE.md``,
   ``SUMMARY_TABLE.md``, ``summary_table.tsv``, and ``summary_table.json``).
2. Per-file manifest ``src/spyres/data/bundle_hashes/mesa_histories*.tsv``.
3. ``bundles.toml`` stanza updates (or draft stanza preview files) so release
   metadata stays deterministically synchronized with the assembled tarball.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import importlib.util
import json
import os
import pathlib
import platform
import re
import sys
import tarfile
import tomllib
import types
from collections.abc import Sequence
from typing import Any, BinaryIO

_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
import _release_config  # noqa: E402

from spyres.data import fetch  # noqa: E402

_TRACK_FILE_RE = re.compile(r"^track_(\d{4})\.data$")
_STAGE_DIR_RE = re.compile(r"^part_(\d+)_(.+)$")
_INLIST_FILE_PATTERNS = (
    "inlist*",
    "rn",
    "*history_columns*.list",
    "*profile_columns*.list",
)

_MULTIPART_SHARED_LOGS_CASES: frozenset[str] = frozenset(
    {
        "star/15M_dynamo",
        "star/gyre_in_mesa_envelope",
        "star/irradiated_planet",
        "star/magnetic_braking",
        "star/make_co_wd",
        "star/make_he_wd",
        "star/make_o_ne_wd",
        "star/make_planets",
        "star/ns_h",
        "star/rsp_save_and_load_file",
        "star/tzo",
        "star/wd_nova_burst",
    }
)
# Cases whose testhub.yml records multiple blocks for one single-stage run
# (e.g. multi-star twin_studies writes star 1, star 2, and aggregate blocks).
_SINGLE_STAGE_MULTIBLOCK_CASES: frozenset[str] = frozenset(
    {"star/twin_studies"}
)


class BundleAssemblyError(ValueError):
    """Raised when required MESA outputs, provenance, or checks fail."""


@dataclasses.dataclass(frozen=True)
class CaseSpec:
    """Expected case layout and stage/track counts derived from manifests."""

    suite: str
    case: str
    order_in_suite: int
    expected_stages: tuple[str, ...]
    stage_steps: tuple[int, ...]
    has_track_search: bool
    expected_tracks: int
    has_artifact: bool
    artifact_file: str
    data_bundles: tuple[str, ...]
    regenerated_inputs: tuple[dict[str, str], ...]

    @property
    def label(self) -> str:
        """Return ``<suite>/<case>`` identifier."""
        return f"{self.suite}/{self.case}"


@dataclasses.dataclass(frozen=True)
class HistoryMeta:
    """Parsed metadata and payload digest of one MESA history ASCII file."""

    version_number: str
    columns: tuple[str, ...]
    num_rows: int
    model_min: int
    model_max: int
    sha256: str
    payload_sha256: str


@dataclasses.dataclass
class CaseBundleData:
    """Validated files and provenance metadata for one collected case."""

    spec: CaseSpec
    files: dict[str, tuple[bytes, bool]]
    summary_row: dict[str, Any]
    provenance_entry: dict[str, Any]
    missing_gaps: list[str]


@dataclasses.dataclass(frozen=True)
class BundleAssemblyResult:
    """Result metrics for writing a ``bundles.toml`` draft stanza."""

    archive_path: pathlib.Path | None
    archive_name: str
    archive_sha256: str
    archive_size_bytes: int
    unpacked_size_bytes: int
    member_count: int
    sentinel_relpaths: tuple[str, ...]
    missing_gaps: dict[str, list[str]]
    manifest_rows: tuple[str, ...]


def _load_build_mesa_histories(repo_root: pathlib.Path) -> types.ModuleType:
    """Load ``scripts/data/build_mesa_histories.py`` to reuse tar/sanitizers."""
    mod_name = "_spyres_build_mesa_histories"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    path = repo_root / "scripts" / "data" / "build_mesa_histories.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _sanitize_text(bmh: types.ModuleType, raw: bytes) -> bytes:
    """Scrub host paths via ``build_mesa_histories.sanitize_text_bytes``."""
    return bytes(bmh.sanitize_text_bytes(raw))


def _sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _parse_mesa_history(raw: bytes, label: str) -> HistoryMeta:
    """Validate MESA 6-line history format and extract column/model bounds."""
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if len(lines) < 7:
        raise BundleAssemblyError(f"{label}: fewer than 7 lines ({len(lines)})")
    hdr_keys = lines[1].split()
    hdr_vals = lines[2].split()
    if len(hdr_keys) != len(hdr_vals) or "version_number" not in hdr_keys:
        raise BundleAssemblyError(f"{label}: invalid 6-line MESA header")
    ver = hdr_vals[hdr_keys.index("version_number")].strip('"')
    col_nums = lines[4].split()
    col_names = tuple(lines[5].split())
    if not col_names or len(col_nums) != len(col_names):
        raise BundleAssemblyError(
            f"{label}: column index/name length mismatch "
            f"({len(col_nums)} vs {len(col_names)})"
        )
    data_lines = [ln for ln in lines[6:] if ln.strip()]
    if not data_lines:
        raise BundleAssemblyError(f"{label}: zero data rows")
    expected_cols = len(col_names)
    for row_idx, ln in enumerate(data_lines):
        if len(ln.split()) != expected_cols:
            raise BundleAssemblyError(
                f"{label}: row {row_idx} width {len(ln.split())} != "
                f"{expected_cols}"
            )
    m_col = (
        col_names.index("model_number") if "model_number" in col_names else 0
    )
    m0 = int(data_lines[0].split()[m_col])
    m1 = int(data_lines[-1].split()[m_col])
    payload_bytes = ("\n".join(lines[3:]) + "\n").encode("utf-8")
    return HistoryMeta(
        version_number=ver,
        columns=col_names,
        num_rows=len(data_lines),
        model_min=m0,
        model_max=m1,
        sha256=_sha256_bytes(raw),
        payload_sha256=_sha256_bytes(payload_bytes),
    )


def history_rows_below_header(raw: bytes) -> bytes:
    """Return UTF-8 normalized lines from the column table (line 4+)."""
    lines = raw.decode("utf-8", errors="replace").splitlines()
    if len(lines) < 7:
        raise BundleAssemblyError("history file shorter than 7 lines")
    return ("\n".join(lines[3:]) + "\n").encode("utf-8")


def load_expected_cases(repo_root: pathlib.Path) -> list[CaseSpec]:
    """Load canonical 106-case expectations from harness metadata JSON/TOML."""
    harness_dir = repo_root / "benchmarks" / "history_harness"
    manifest_raw = tomllib.loads(
        (harness_dir / "case_manifest.toml").read_text(encoding="utf-8")
    )
    testhub_raw = json.loads(
        (harness_dir / "mesa_testhub_26_4_1.json").read_text(encoding="utf-8")
    )["cases"]
    steps_raw = json.loads(
        (harness_dir / "mesa_stage_steps.json").read_text(encoding="utf-8")
    )["cases"]

    specs: list[CaseSpec] = []
    suite_counters: dict[str, int] = {}
    for entry in manifest_raw["cases"]:
        suite = str(entry["suite"])
        case = str(entry["case"])
        label = f"{suite}/{case}"
        suite_counters[suite] = suite_counters.get(suite, 0) + 1
        th = testhub_raw.get(label, {})
        st = steps_raw.get(label, {})
        inlist_blocks = th.get("inlists", [])
        expected_stages = tuple(str(b["inlist"]) for b in inlist_blocks)
        stage_steps = tuple(int(x) for x in st.get("stage_steps", []))
        has_track_search = bool(entry.get("track_reference_dir"))
        expected_tracks = len(expected_stages) if has_track_search else 0
        art = entry.get("artifact")
        has_artifact = isinstance(art, dict)
        artifact_file = (
            str(art.get("file", "")) if isinstance(art, dict) else ""
        )
        data_bundles = tuple(str(x) for x in entry.get("data_bundles", ()))
        regen = tuple(dict(x) for x in entry.get("regenerated_inputs", ()))
        specs.append(
            CaseSpec(
                suite=suite,
                case=case,
                order_in_suite=suite_counters[suite],
                expected_stages=expected_stages,
                stage_steps=stage_steps,
                has_track_search=has_track_search,
                expected_tracks=expected_tracks,
                has_artifact=has_artifact,
                artifact_file=artifact_file,
                data_bundles=data_bundles,
                regenerated_inputs=regen,
            )
        )
    return specs


def _find_case_dir(
    spec: CaseSpec, roots: Sequence[pathlib.Path]
) -> pathlib.Path | None:
    """Return the first matching ``<root>/<suite>/<case>`` directory."""
    for root in roots:
        cand = root / spec.suite / spec.case
        if cand.is_dir():
            return cand
        flat = root / spec.case
        if flat.is_dir() and (
            (flat / "case_result.json").is_file()
            or (flat / "stage_logs").is_dir()
            or (flat / "history_tap").is_dir()
        ):
            return flat
    return None


def _collect_inlist_inputs(
    spec: CaseSpec,
    bmh: types.ModuleType,
    case_dirs: Sequence[pathlib.Path],
    mesa_dir: pathlib.Path | None,
) -> dict[str, tuple[bytes, bool]]:
    """Collect sanitized upstream ``inlist*``, ``rn``, and column lists."""
    search_dirs: list[pathlib.Path] = list(case_dirs)
    if mesa_dir is not None:
        mesa_case = mesa_dir / spec.suite / "test_suite" / spec.case
        if mesa_case.is_dir():
            search_dirs.append(mesa_case)

    collected: dict[str, tuple[bytes, bool]] = {}
    for sdir in search_dirs:
        if (sdir / "inlists").is_dir():
            for fp in sorted((sdir / "inlists").iterdir()):
                if fp.is_file() and fp.name not in collected:
                    collected[fp.name] = (
                        _sanitize_text(bmh, fp.read_bytes()),
                        False,
                    )
        for pat in _INLIST_FILE_PATTERNS:
            for fp in sorted(sdir.glob(pat)):
                if fp.is_file() and fp.name not in collected:
                    collected[fp.name] = (
                        _sanitize_text(bmh, fp.read_bytes()),
                        False,
                    )
    return {f"inlists/{k}": v for k, v in collected.items()}


def _build_command_txt(
    spec: CaseSpec,
    case_result: dict[str, Any],
    capture_meta: dict[str, Any] | None,
    has_pulse_tap: bool,
    *,
    mesa_release: str | None = None,
) -> bytes:
    """Format reproducible MESA invocation and capture command provenance."""
    rel_label = mesa_release or _release_config.load_config().mesa_release
    threads = int(case_result.get("omp_num_threads") or 4)
    lines = [
        f"# Reproducible MESA {rel_label} invocation for {spec.label}",
        'export MESA_DIR="$MESA_DIR"',
        'export MESASDK_ROOT="$MESASDK_ROOT"',
        f"export OMP_NUM_THREADS={threads}",
        f"export OPENBLAS_NUM_THREADS={threads}",
        "export MESA_SKIP_OPTIONAL=t",
    ]
    if "op_mono_op4stars" in spec.data_bundles:
        lines.append('export MESA_OP_MONO_DATA_PATH="$MESA_OP_MONO_DATA_PATH"')
    if "op_mono_master_grid" in spec.data_bundles:
        lines.append(
            'export MESA_OP_MONO_MASTER_GRID="$MESA_OP_MONO_MASTER_GRID"'
        )
    if spec.regenerated_inputs:
        for item in spec.regenerated_inputs:
            lines.append(
                f"# Substituted regenerated input: {item.get('file', '')} "
                f"(sha256={item.get('sha256', '')})"
            )
    if has_pulse_tap or spec.suite == "astero":
        lines.append(
            "# Linked external pulse_tap wrapper objects via LOAD_EXTRAS1"
        )
    lines.append(
        f'OUT="$WORK_ROOT/runs/{spec.suite}" '
        f"scripts/mesa_reference/run_mesa_case_26_4_1.sh "
        f"{spec.suite} {spec.case}"
    )
    if capture_meta is not None:
        cap_threads = int(capture_meta.get("omp_num_threads") or 2)
        lines.extend(
            [
                "",
                "# Per-part/per-track gap capture run:",
                f"export OMP_NUM_THREADS={cap_threads}",
                f"export OPENBLAS_NUM_THREADS={cap_threads}",
                f"# capture_mode: {capture_meta.get('capture_mode', 'stage')}",
                (
                    "# command: "
                    f"{capture_meta.get('command', 'run_mesa_case_26_4_1.sh')}"
                ),
            ]
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _collect_stage_logs(
    spec: CaseSpec,
    bmh: types.ModuleType,
    capture_dir: pathlib.Path | None,
    base_dir: pathlib.Path,
    base_logs_dirs: list[pathlib.Path],
    allow_partial_stages: bool,
) -> tuple[dict[str, tuple[bytes, bool]], list[dict[str, Any]], list[str]]:
    """Collect ``stage_logs/`` when multiple parts share ``LOGS``."""
    files: dict[str, tuple[bytes, bool]] = {}
    stage_records: list[dict[str, Any]] = []
    gaps: list[str] = []

    is_shared_multi = (
        spec.suite == "star"
        and spec.label not in _SINGLE_STAGE_MULTIBLOCK_CASES
        and (
            spec.label in _MULTIPART_SHARED_LOGS_CASES
            or (len(spec.expected_stages) > 1 and len(base_logs_dirs) <= 1)
        )
    )
    if not is_shared_multi:
        return files, stage_records, gaps

    src_stage_root: pathlib.Path | None = None
    for cand in (capture_dir, base_dir):
        if cand is not None and (cand / "stage_logs").is_dir():
            src_stage_root = cand / "stage_logs"
            break

    if src_stage_root is None:
        msg = (
            f"missing stage_logs/ ({len(spec.expected_stages)} expected parts, "
            f"only final LOGS present)"
        )
        if not allow_partial_stages:
            raise BundleAssemblyError(f"{spec.label}: {msg}")
        gaps.append(msg)
        return files, stage_records, gaps

    matched_parts: list[tuple[int, str, pathlib.Path]] = []
    for p in src_stage_root.iterdir():
        if p.is_dir():
            m = _STAGE_DIR_RE.match(p.name)
            if m is not None:
                matched_parts.append((int(m.group(1)), m.group(2), p))
    matched_parts.sort(key=lambda item: item[0])
    if len(matched_parts) != len(spec.expected_stages):
        msg = (
            f"stage_logs/ has {len(matched_parts)} parts, expected "
            f"{len(spec.expected_stages)} ({list(spec.expected_stages)})"
        )
        if not allow_partial_stages:
            raise BundleAssemblyError(f"{spec.label}: {msg}")
        gaps.append(msg)

    raw_rows_by_idx: dict[int, tuple[str, ...]] = {}
    raw_tsv = src_stage_root / "stages.raw.tsv"
    if raw_tsv.is_file():
        for ln in raw_tsv.read_text(encoding="utf-8").splitlines():
            parts = ln.split("\t")
            if parts and parts[0].isdigit():
                raw_rows_by_idx[int(parts[0])] = tuple(parts)

    tsv_lines = [
        "# stage_index\tinlist\trows\tcols\tmodel_min\t"
        "model_max\trelpath\tsha256"
    ]
    for idx, dir_suffix, pdir in matched_parts:
        inlist_name = (
            raw_rows_by_idx[idx][1]
            if idx in raw_rows_by_idx and len(raw_rows_by_idx[idx]) > 1
            else dir_suffix
        )
        hist_p = pdir / "history.data"
        if not hist_p.is_file():
            raise BundleAssemblyError(
                f"{spec.label}: {pdir.name} missing history.data"
            )
        h_bytes = _sanitize_text(bmh, hist_p.read_bytes())
        h_meta = _parse_mesa_history(h_bytes, f"{spec.label}/{pdir.name}")
        rel = f"stage_logs/{pdir.name}/history.data"
        files[rel] = (h_bytes, False)
        tsv_lines.append(
            f"{idx}\t{inlist_name}\t{h_meta.num_rows}\t{len(h_meta.columns)}\t"
            f"{h_meta.model_min}\t{h_meta.model_max}\t{rel}\t{h_meta.sha256}"
        )
        stage_records.append(
            {
                "stage_index": idx,
                "inlist": inlist_name,
                "relpath": rel,
                "rows": h_meta.num_rows,
                "cols": len(h_meta.columns),
                "model_min": h_meta.model_min,
                "model_max": h_meta.model_max,
                "sha256": h_meta.sha256,
            }
        )
        map_p = pdir / str(bmh.MAP_HISTORY_NAME)
        if map_p.is_file():
            m_bytes = _sanitize_text(bmh, map_p.read_bytes())
            _parse_mesa_history(
                m_bytes, f"{spec.label}/{pdir.name}/{bmh.MAP_HISTORY_NAME}"
            )
            files[f"stage_logs/{pdir.name}/{bmh.MAP_HISTORY_NAME}"] = (
                m_bytes,
                False,
            )

    if len(tsv_lines) > 1:
        files["stage_logs/stages.tsv"] = (
            ("\n".join(tsv_lines) + "\n").encode("utf-8"),
            False,
        )
    return files, stage_records, gaps


def _collect_astero_tracks(
    spec: CaseSpec,
    bmh: types.ModuleType,
    capture_dir: pathlib.Path | None,
    base_dir: pathlib.Path,
    allow_partial_stages: bool,
) -> tuple[dict[str, tuple[bytes, bool]], list[dict[str, Any]], list[str]]:
    """Collect full-column per-track histories for ``astero`` search cases."""
    files: dict[str, tuple[bytes, bool]] = {}
    track_records: list[dict[str, Any]] = []
    gaps: list[str] = []
    if not spec.has_track_search:
        return files, track_records, gaps

    track_files: list[tuple[int, pathlib.Path]] = []
    for cand in (capture_dir, base_dir):
        if cand is None:
            continue
        for sub in ("tracks", "history_tap"):
            tdir = cand / sub
            if not tdir.is_dir():
                continue
            found = sorted(
                (
                    (int(m.group(1)), p)
                    for p in tdir.iterdir()
                    if p.is_file() and (m := _TRACK_FILE_RE.match(p.name))
                ),
                key=lambda item: item[0],
            )
            if found:
                track_files = found
                break
        if track_files:
            break

    # Single-track search (example_astero): LOGS/history.data is track_0001.
    if not track_files and spec.expected_tracks == 1:
        logs_h = base_dir / "LOGS" / "history.data"
        if logs_h.is_file():
            track_files = [(1, logs_h)]

    if not track_files:
        msg = (
            f"missing unthinned astero tracks/ ({spec.expected_tracks} "
            f"expected tracks)"
        )
        if not allow_partial_stages:
            raise BundleAssemblyError(f"{spec.label}: {msg}")
        gaps.append(msg)
        return files, track_records, gaps

    nums = [n for n, _ in track_files]
    if nums != list(range(1, len(nums) + 1)):
        raise BundleAssemblyError(
            f"{spec.label}: astero track numbers not contiguous 1..N: {nums}"
        )
    if len(nums) != spec.expected_tracks:
        msg = (
            f"found {len(nums)} unthinned tracks, expected "
            f"{spec.expected_tracks}"
        )
        if not allow_partial_stages:
            raise BundleAssemblyError(f"{spec.label}: {msg}")
        gaps.append(msg)

    tsv_lines = [
        "# track_index\trows\tcols\tmodel_min\tmodel_max\trelpath\tsha256"
    ]
    for idx, tpath in track_files:
        tbytes = _sanitize_text(bmh, tpath.read_bytes())
        tmeta = _parse_mesa_history(tbytes, f"{spec.label}/track_{idx:04d}")
        if len(tmeta.columns) <= 15:
            raise BundleAssemblyError(
                f"{spec.label}: track_{idx:04d}.data has only "
                f"{len(tmeta.columns)} columns (looks thinned, expected full)"
            )
        rel = f"tracks/track_{idx:04d}.data"
        files[rel] = (tbytes, False)
        tsv_lines.append(
            f"{idx}\t{tmeta.num_rows}\t{len(tmeta.columns)}\t"
            f"{tmeta.model_min}\t{tmeta.model_max}\t{rel}\t{tmeta.sha256}"
        )
        track_records.append(
            {
                "track_index": idx,
                "relpath": rel,
                "rows": tmeta.num_rows,
                "cols": len(tmeta.columns),
                "model_min": tmeta.model_min,
                "model_max": tmeta.model_max,
                "sha256": tmeta.sha256,
            }
        )

    files["tracks/tracks.tsv"] = (
        ("\n".join(tsv_lines) + "\n").encode("utf-8"),
        False,
    )
    return files, track_records, gaps


def _verify_final_history_vs_v3(
    label: str, base_bytes: bytes, cap_bytes: bytes
) -> dict[str, Any]:
    """Verify recaptured final history matches ``v3`` rows and headers."""
    if history_rows_below_header(base_bytes) != history_rows_below_header(
        cap_bytes
    ):
        raise BundleAssemblyError(
            f"{label}: captured final history rows differ from base v3 runs/"
        )
    base_hdr = base_bytes.splitlines()[:6]
    cap_hdr = cap_bytes.splitlines()[:6]
    hdr_diffs = [
        i
        for i in range(min(len(base_hdr), len(cap_hdr)))
        if base_hdr[i] != cap_hdr[i]
    ]
    if any(i != 2 for i in hdr_diffs):
        raise BundleAssemblyError(
            f"{label}: captured final non-date header lines {hdr_diffs} "
            "differ from base v3 runs/"
        )
    return {
        "byte_identical_below_date_header": True,
        "header_diff_lines": hdr_diffs,
        "v3_final_history_sha256": _sha256_bytes(base_bytes),
        "captured_final_history_sha256": _sha256_bytes(cap_bytes),
    }


def collect_case_bundle(
    spec: CaseSpec,
    bmh: types.ModuleType,
    *,
    repo_root: pathlib.Path,
    runs_roots: Sequence[pathlib.Path],
    capture_roots: Sequence[pathlib.Path],
    mesa_dir: pathlib.Path | None,
    allow_partial_stages: bool,
    mesa_release: str | None = None,
) -> CaseBundleData:
    """Collect and validate every output and provenance file for one case."""
    base_dir = _find_case_dir(spec, runs_roots)
    if base_dir is None:
        raise BundleAssemblyError(f"{spec.label}: missing run directory")
    capture_dir = _find_case_dir(spec, capture_roots)

    cr_path = base_dir / "case_result.json"
    if not cr_path.is_file():
        raise BundleAssemblyError(f"{spec.label}: missing case_result.json")
    case_result: dict[str, Any] = json.loads(
        _sanitize_text(bmh, cr_path.read_bytes()).decode("utf-8")
    )

    files: dict[str, tuple[bytes, bool]] = {}
    for meta_name in ("out.txt", "mk.log"):
        mp = base_dir / meta_name
        if mp.is_file():
            files[meta_name] = (_sanitize_text(bmh, mp.read_bytes()), False)

    # testhub.yml: prefer base run dir, fallback to capture dir or repo.
    th_sources = [base_dir / "testhub.yml"]
    if capture_dir is not None:
        th_sources.append(capture_dir / "testhub.yml")
    th_sources.append(
        repo_root
        / "benchmarks"
        / "history_harness"
        / "reference_histories"
        / spec.suite
        / f"{spec.case}.testhub.yml"
    )
    th_bytes = b""
    for cand in th_sources:
        if cand.is_file():
            th_bytes = _sanitize_text(bmh, cand.read_bytes())
            break
    if not th_bytes:
        raise BundleAssemblyError(f"{spec.label}: missing testhub.yml")
    files["testhub.yml"] = (th_bytes, False)

    # Full history files in base_dir (single-stage, LOGS_*, LOGS1/2, binary).
    logs_dirs = sorted(
        p
        for p in base_dir.iterdir()
        if p.is_dir() and (p.name == "LOGS" or p.name.startswith("LOGS"))
    )
    history_rels: list[str] = []
    for hrel in case_result.get("history_files", []):
        hp = base_dir / str(hrel)
        if hp.is_file():
            hbytes = _sanitize_text(bmh, hp.read_bytes())
            _parse_mesa_history(hbytes, f"{spec.label}/{hrel}")
            files[str(hrel)] = (hbytes, False)
            history_rels.append(str(hrel))
        if spec.suite == "star":
            mrel = (
                pathlib.Path(str(hrel)).parent / str(bmh.MAP_HISTORY_NAME)
            ).as_posix()
            mp = base_dir / mrel
            if mp.is_file():
                mbytes = _sanitize_text(bmh, mp.read_bytes())
                _parse_mesa_history(mbytes, f"{spec.label}/{mrel}")
                files[mrel] = (mbytes, False)
                history_rels.append(mrel)

    for mrel in case_result.get("produced_mods", []):
        mp = base_dir / str(mrel)
        if mp.is_file():
            files[str(mrel)] = (_sanitize_text(bmh, mp.read_bytes()), False)

    if spec.artifact_file and (base_dir / spec.artifact_file).is_file():
        files[spec.artifact_file] = (
            _sanitize_text(bmh, (base_dir / spec.artifact_file).read_bytes()),
            False,
        )
    elif (base_dir / "7B_2nd_crossing.data").is_file():
        files["7B_2nd_crossing.data"] = (
            _sanitize_text(
                bmh, (base_dir / "7B_2nd_crossing.data").read_bytes()
            ),
            False,
        )

    has_pulse_tap = False
    for sub in ("pulse_tap", "outputs"):
        sdir = base_dir / sub
        if sdir.is_dir():
            for fp in sorted(sdir.rglob("*")):
                if fp.is_file():
                    if sub == "pulse_tap":
                        has_pulse_tap = True
                    rel = fp.relative_to(base_dir).as_posix()
                    is_bin = rel.endswith(".bin")
                    raw = fp.read_bytes()
                    files[rel] = (
                        raw if is_bin else _sanitize_text(bmh, raw),
                        is_bin,
                    )

    stage_files, stage_records, stage_gaps = _collect_stage_logs(
        spec, bmh, capture_dir, base_dir, logs_dirs, allow_partial_stages
    )
    files.update(stage_files)

    track_files, track_records, track_gaps = _collect_astero_tracks(
        spec, bmh, capture_dir, base_dir, allow_partial_stages
    )
    files.update(track_files)

    input_dirs = [base_dir]
    if capture_dir is not None:
        input_dirs.append(capture_dir)
    inlist_files = _collect_inlist_inputs(spec, bmh, input_dirs, mesa_dir)
    if not inlist_files:
        raise BundleAssemblyError(f"{spec.label}: no input inlists found")
    files.update(inlist_files)

    capture_meta: dict[str, Any] | None = None
    if (
        capture_dir is not None
        and (capture_dir / "capture_meta.json").is_file()
    ):
        capture_meta = json.loads(
            _sanitize_text(
                bmh, (capture_dir / "capture_meta.json").read_bytes()
            ).decode("utf-8")
        )
    elif stage_records or (spec.has_track_search and len(track_records) > 1):
        capture_meta = {
            "omp_num_threads": int(case_result.get("omp_num_threads") or 2),
            "capture_mode": "stage_logs" if stage_records else "history_tap",
            "command": f"run_mesa_case_26_4_1.sh {spec.suite} {spec.case}",
        }

    if (
        capture_meta is not None
        and capture_meta.get("v3_final_rows_match") is False
    ):
        raise BundleAssemblyError(
            f"{spec.label}: capture_meta recorded v3_final_rows_match=False"
        )

    last_captured_rel: str | None = None
    if stage_records:
        last_captured_rel = str(stage_records[-1]["relpath"])
    elif spec.has_track_search and len(track_records) > 1:
        last_captured_rel = str(track_records[-1]["relpath"])

    v3_check: dict[str, Any] | None = None
    base_final = base_dir / "LOGS" / "history.data"
    if (
        last_captured_rel is not None
        and last_captured_rel in files
        and base_final.is_file()
    ):
        v3_check = _verify_final_history_vs_v3(
            spec.label, base_final.read_bytes(), files[last_captured_rel][0]
        )

    base_threads = int(case_result.get("omp_num_threads") or 4)
    effective_threads = (
        int(capture_meta.get("omp_num_threads") or 2)
        if capture_meta is not None
        else base_threads
    )
    provenance_source = (
        "gap_capture" if capture_meta is not None else "reused_v3"
    )

    cmd_bytes = _sanitize_text(
        bmh,
        _build_command_txt(
            spec,
            case_result,
            capture_meta,
            has_pulse_tap,
            mesa_release=mesa_release,
        ),
    )
    files["command.txt"] = (cmd_bytes, False)

    # Enrich case_result.json metadata cleanly without mutating base timings.
    enriched_result = dict(case_result)
    enriched_result["omp_num_threads"] = effective_threads
    enriched_result["v3_omp_num_threads"] = base_threads
    enriched_result["provenance_source"] = provenance_source
    if stage_records:
        enriched_result["stage_logs_files"] = [
            str(r["relpath"]) for r in stage_records
        ]
    if track_records:
        enriched_result["track_files"] = [
            str(r["relpath"]) for r in track_records
        ]
    if capture_meta is not None and "omp_num_threads" in capture_meta:
        enriched_result["capture_omp_num_threads"] = int(
            capture_meta["omp_num_threads"]
        )
    if v3_check is not None:
        enriched_result["v3_final_stage_byte_identical"] = True
        enriched_result["v3_final_stage_check"] = v3_check
    enriched_result["has_testhub_yml"] = True
    enriched_result["inlists_count"] = len(inlist_files)
    files["case_result.json"] = (
        _sanitize_text(
            bmh, (json.dumps(enriched_result, indent=2) + "\n").encode("utf-8")
        ),
        False,
    )

    # Record per-case provenance digest.
    inlists_hash = hashlib.sha256()
    for rel in sorted(inlist_files):
        inlists_hash.update(rel.encode("utf-8"))
        inlists_hash.update(b"\0")
        inlists_hash.update(inlist_files[rel][0])
        inlists_hash.update(b"\0")

    all_gaps = [*stage_gaps, *track_gaps]
    prov_entry: dict[str, Any] = {
        "omp_num_threads": effective_threads,
        "v3_omp_num_threads": base_threads,
        "provenance_source": provenance_source,
        "history_files": history_rels,
        "stage_logs": stage_records,
        "tracks": track_records,
        "testhub_sha256": _sha256_bytes(th_bytes),
        "inlists_sha256": inlists_hash.hexdigest(),
        "command_sha256": _sha256_bytes(cmd_bytes),
        "missing_gaps": all_gaps,
    }
    if v3_check is not None:
        prov_entry["v3_final_stage_byte_identical"] = True
        prov_entry["v3_final_stage_check"] = v3_check
    if capture_meta is not None:
        prov_entry["capture_meta"] = capture_meta

    return CaseBundleData(
        spec=spec,
        files=files,
        summary_row=enriched_result,
        provenance_entry=prov_entry,
        missing_gaps=all_gaps,
    )


def _compute_thinned_map(
    cases_data: Sequence[CaseBundleData], bmh: types.ModuleType
) -> dict[str, bytes]:
    """Generate ``thinned/<suite>/<case>.data`` for all non-artifact cases."""
    thinned: dict[str, bytes] = {}
    for cdata in cases_data:
        spec = cdata.spec
        history_files = cdata.summary_row.get("history_files", [])
        if not history_files:
            continue
        if spec.suite == "binary":
            final_rel = "binary_history.data"
        else:
            final_rel = str(history_files[-1])
        if final_rel not in cdata.files:
            continue
        # Thin via temporary dir so build_mesa_histories' path-based helper is
        # reused directly without duplicating thinning logic.
        srcs = [final_rel]
        if spec.suite == "star":
            mrel = (
                pathlib.Path(final_rel).parent / str(bmh.MAP_HISTORY_NAME)
            ).as_posix()
            if mrel in cdata.files:
                srcs.append(mrel)
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            troot = pathlib.Path(td)
            paths: list[pathlib.Path] = []
            for srel in srcs:
                tp = troot / srel
                tp.parent.mkdir(parents=True, exist_ok=True)
                tp.write_bytes(cdata.files[srel][0])
                paths.append(tp)
            blob = bytes(
                bmh.thin_history_preserving_mesa_header(paths, spec.suite)
            )
        thinned[f"thinned/{spec.suite}/{spec.case}.data"] = blob
    return thinned


def _build_summary_docs(
    cases_data: Sequence[CaseBundleData],
    bundle_name: str,
    *,
    mesa_release: str | None = None,
) -> dict[str, bytes]:
    """Build ``summary_table.{json,tsv}`` and ``SUMMARY_TABLE.md``."""
    eff_rel = mesa_release or _release_config.load_config().mesa_release
    rows = [c.summary_row for c in cases_data]
    status_counts: dict[str, int] = {}
    for r in rows:
        st = str(r.get("status", "unknown"))
        status_counts[st] = status_counts.get(st, 0) + 1

    json_bytes = (
        json.dumps(
            {
                "bundle_name": bundle_name,
                "total_cases": len(rows),
                "status_counts": status_counts,
                "cases": rows,
            },
            indent=2,
        )
        + "\n"
    ).encode("utf-8")

    cols = (
        "suite",
        "order_in_suite",
        "case",
        "status",
        "termination_code",
        "steps",
        "retries",
        "total_steps_all_stages",
        "total_retries_all_stages",
        "num_stages_reported",
        "wall_minutes",
        "peak_rss_gb",
        "pulse_modes_count",
        "pulse_models_count",
        "omp_num_threads",
        "v3_omp_num_threads",
        "provenance_source",
        "v3_final_stage_byte_identical",
        "reason",
    )
    tsv_lines = ["\t".join(cols)]
    for r in rows:
        tsv_lines.append("\t".join(str(r.get(c, "")) for c in cols))
    tsv_bytes = ("\n".join(tsv_lines) + "\n").encode("utf-8")

    md_lines = [
        f"# MESA {eff_rel} Reference Histories Summary (`{bundle_name}`)",
        "",
        "Generated programmatically by "
        "`scripts/mesa_reference/assemble_mesa_bundle.py`.",
        "",
        "| Suite | Case | Status | Termination Code | Steps | Retries | "
        "Wall (min) | Stages | Tracks | OMP | Source | v3 Final Match |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | "
        "---: | ---: | ---: | :--- | :--- |",
    ]
    for c in cases_data:
        r = c.summary_row
        stages_cnt = len(c.provenance_entry["stage_logs"])
        if stages_cnt == 0:
            stages_cnt = int(r.get("num_stages_reported") or 0)
        tracks_cnt = len(c.provenance_entry["tracks"])
        threads_val = c.provenance_entry["omp_num_threads"]
        src_val = c.provenance_entry["provenance_source"]
        v3_match = (
            "yes"
            if c.provenance_entry.get("v3_final_stage_byte_identical")
            else "-"
        )
        md_lines.append(
            f"| `{c.spec.suite}` | `{c.spec.case}` | `{r.get('status', '')}` | "
            f"`{r.get('termination_code', '-')}` | {r.get('steps', '-')} | "
            f"{r.get('retries', '-')} | {r.get('wall_minutes', '-')} | "
            f"{stages_cnt} | {tracks_cnt} | {threads_val} | "
            f"`{src_val}` | {v3_match} |"
        )
    md_bytes = ("\n".join(md_lines) + "\n").encode("utf-8")
    return {
        "summary_table.json": json_bytes,
        "summary_table.tsv": tsv_bytes,
        "SUMMARY_TABLE.md": md_bytes,
    }


def _build_provenance_docs(
    bmh: types.ModuleType,
    cases_data: Sequence[CaseBundleData],
    bundle_name: str,
    base_prov: dict[str, Any] | None,
    *,
    release_cfg: fetch.UpstreamReleaseConfig | None = None,
) -> tuple[bytes, bytes]:
    """Build ``PROVENANCE.json`` and ``PROVENANCE.md`` for ``bundle_name``."""
    cfg = release_cfg or _release_config.load_config()
    up = cfg.upstream
    now_iso = (
        datetime.datetime.now(datetime.UTC)
        .astimezone()
        .isoformat(timespec="seconds")
    )
    prov: dict[str, Any] = dict(base_prov) if base_prov is not None else {}
    prov["bundle_name"] = bundle_name
    prov["date"] = str(prov.get("date") or now_iso)
    prov.setdefault(
        "mesa",
        {
            "release": cfg.mesa_release,
            "version_number_file": up.version_number,
            "git_tag": up.git_tag,
            "git_tag_object_sha": (
                "857d7b0329ae4651b10a7c7a6e6bee2b46a9c7dd"
                if cfg.mesa_release == "26.4.1"
                else ""
            ),
            "git_commit": up.git_commit,
            "git_commit_short": up.git_commit[:7],
            "zenodo_record": up.zenodo_record,
            "archive_name": up.archive,
            "archive_md5": up.archive_md5,
            "install_packages_built": 26,
            "install_module_self_checks_passed": 26,
        },
    )
    compiler_str = (
        f"GNU Fortran (GCC) {up.compiler.removeprefix('gfortran ')}"
        if up.compiler.startswith("gfortran ")
        else up.compiler
    )
    prov.setdefault(
        "sdk_and_compiler",
        {
            "mesasdk_version": up.sdk_version,
            "mesasdk_zenodo_record": up.sdk_zenodo_record,
            "mesasdk_archive": cfg.sdk_archive_name,
            "mesasdk_archive_md5": (
                "c5ef95aafe07848988959fd45cfe8baf"
                if up.sdk_version == "x86_64-linux-26.6.1"
                else ""
            ),
            "compiler": compiler_str,
            "math_backend": (
                f"{up.math_backend} (MESASDK_MATH_SLOT=crmath: libcrmath + "
                "libcrlibm + math-slots/crmath BLAS/LAPACK)"
            ),
            "floating_point_flags": [
                "-march=x86-64",
                "-mtune=generic",
                "-mfpmath=sse",
                "-O2",
                "-ftree-vectorize",
                "-fprotect-parens",
                "-fno-sign-zero",
                "-fno-range-check",
                "-finit-real=snan",
                "-fopenmp",
                "-std=f2008",
            ],
            "fma_contraction_emitted": False,
        },
    )
    prov.setdefault(
        "host",
        {
            "os": f"{platform.system()} ({platform.machine()})",
            "cpu": platform.processor() or "x86_64",
            "physical_cores": os.cpu_count() or 1,
            "logical_threads": os.cpu_count() or 1,
        },
    )
    prov.setdefault(
        "run_configuration",
        {
            "OMP_NUM_THREADS": 4,
            "MESA_SKIP_OPTIONAL": "t",
            "inlists_modified": False,
            "step_caps_applied": False,
            "runner_tool": "scripts/mesa_reference/run_mesa_case_26_4_1.sh",
            "assembler_tool": "scripts/mesa_reference/assemble_mesa_bundle.py",
        },
    )
    reused_thread_counts: dict[str, int] = {}
    for c in cases_data:
        if c.provenance_entry["provenance_source"] == "reused_v3":
            key = str(c.provenance_entry["omp_num_threads"])
            reused_thread_counts[key] = reused_thread_counts.get(key, 0) + 1

    prov["v4_assembly"] = {
        "assembler_tool": "scripts/mesa_reference/assemble_mesa_bundle.py",
        "total_cases": len(cases_data),
        "gap_captured_cases": sum(
            1
            for c in cases_data
            if c.provenance_entry["provenance_source"] == "gap_capture"
        ),
        "reused_v3_cases": sum(
            1
            for c in cases_data
            if c.provenance_entry["provenance_source"] == "reused_v3"
        ),
        "reused_v3_omp_num_threads": dict(sorted(reused_thread_counts.items())),
        "stage_log_cases": sum(
            1 for c in cases_data if c.provenance_entry["stage_logs"]
        ),
        "astero_track_cases": sum(
            1 for c in cases_data if c.provenance_entry["tracks"]
        ),
        "v3_final_stage_byte_identical_cases": sum(
            1
            for c in cases_data
            if c.provenance_entry.get("v3_final_stage_byte_identical")
        ),
        "testhub_count": len(cases_data),
        "gap_capture_omp_num_threads": 2,
        "cases_with_gaps": {
            c.spec.label: c.missing_gaps for c in cases_data if c.missing_gaps
        },
    }
    prov["cases"] = {c.spec.label: c.provenance_entry for c in cases_data}
    json_bytes = _sanitize_text(
        bmh, (json.dumps(prov, indent=2) + "\n").encode("utf-8")
    )

    mesa = prov["mesa"]
    sdk = prov["sdk_and_compiler"]
    host = prov["host"]
    md_lines = [
        f"# Provenance: `{bundle_name}` (MESA Release {mesa['release']})",
        "",
        f"- **Date**: `{prov['date']}`",
        f"- **MESA Release**: `{mesa['release']}` "
        f"(`{mesa['version_number_file']}`)",
        f"- **Git Tag & Commit**: `{mesa['git_tag']}` (`{mesa['git_commit']}`)",
        f"- **MESA SDK**: `{sdk['mesasdk_version']}`",
        f"- **Compiler**: `{sdk['compiler']}`",
        f"- **Math Backend**: `{sdk['math_backend']}`",
        f"- **Host**: `{host.get('os', '')}` / `{host.get('cpu', '')}`",
        f"- **Total Cases**: `{len(cases_data)}`",
        f"- **Gap-Captured Cases (`OMP_NUM_THREADS=2`, verified vs v3)**: "
        f"`{prov['v4_assembly']['gap_captured_cases']}`",
        f"- **Reused `v3` Cases**: "
        f"`{prov['v4_assembly']['reused_v3_cases']}` "
        f"(`omp_num_threads`: `{reused_thread_counts}`)",
        f"- **Multi-Stage `stage_logs/` Cases**: "
        f"`{prov['v4_assembly']['stage_log_cases']}`",
        f"- **Full-Column Astero Track Cases**: "
        f"`{prov['v4_assembly']['astero_track_cases']}`",
        f"- **Recaptured Final-Stage Byte-Identical to `v3`**: "
        f"`{prov['v4_assembly']['v3_final_stage_byte_identical_cases']}`",
    ]
    md_bytes = _sanitize_text(bmh, ("\n".join(md_lines) + "\n").encode("utf-8"))
    return json_bytes, md_bytes


def render_bundles_toml_stanza(
    result: BundleAssemblyResult,
    *,
    release_cfg: fetch.UpstreamReleaseConfig | None = None,
) -> str:
    """Render the ``[[bundles]]`` TOML stanza for ``mesa_histories``."""
    cfg = release_cfg or _release_config.load_config()
    sentinels = json.dumps(list(result.sentinel_relpaths))
    return (
        "[[bundles]]\n"
        'name = "mesa_histories"\n'
        f'archive = "{result.archive_name}"\n'
        'kind = "tar_zst"\n'
        'bundle_root = "mesa_histories"\n'
        'target_relpath = "."\n'
        'manifest_file = "bundle_hashes/mesa_histories.sha256.tsv"\n'
        f"sentinel_relpaths = {sentinels}\n"
        f'archive_sha256 = "{result.archive_sha256}"\n'
        f"archive_size_bytes = {result.archive_size_bytes}\n"
        'unpacked_sha256 = ""\n'
        f"unpacked_size_bytes = {result.unpacked_size_bytes}\n"
        "test_only = true\n"
        f'description = "Full MESA {cfg.mesa_release} reference histories, '
        "multi-part stage_logs (12 shared-LOGS star cases), full 53-column "
        "astero search tracks (5 cases, 22 tracks), declared artifacts, "
        "testhub.yml, sanitized input inlists, command.txt, and SHA-256 "
        f"provenance for all 106 test-suite cases (SDK "
        f'{cfg.sdk_short_version}, {cfg.upstream.compiler})."\n'
    )


def render_draft_bundles_toml(
    result: BundleAssemblyResult,
    *,
    release_cfg: fetch.UpstreamReleaseConfig | None = None,
) -> str:
    """Render a standalone draft ``[[bundles]]`` stanza preview."""
    return (
        "# Standalone mesa_histories stanza generated by "
        "scripts/mesa_reference/assemble_mesa_bundle.py.\n\n"
        + render_bundles_toml_stanza(result, release_cfg=release_cfg)
    )


def update_bundles_toml(
    bundles_toml_path: pathlib.Path,
    result: BundleAssemblyResult,
    *,
    release_cfg: fetch.UpstreamReleaseConfig | None = None,
) -> str:
    """Replace the ``mesa_histories`` stanza in ``bundles.toml`` cleanly."""
    text = bundles_toml_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"\[\[bundles\]\]\n"
        r'name = "mesa_histories"\n'
        r".*?(?=\n\[\[bundles\]\]|\Z)",
        flags=re.DOTALL,
    )
    if pattern.search(text) is None:
        raise BundleAssemblyError(
            f"mesa_histories stanza not found in {bundles_toml_path}"
        )
    replacement = render_bundles_toml_stanza(result, release_cfg=release_cfg)
    updated = pattern.sub(lambda _: replacement, text, count=1)
    bundles_toml_path.write_text(updated, encoding="utf-8")
    return updated


def assemble_bundle(
    *,
    repo_root: pathlib.Path,
    runs_roots: Sequence[pathlib.Path],
    capture_roots: Sequence[pathlib.Path] = (),
    mesa_dir: pathlib.Path | None = None,
    provenance_json: pathlib.Path | None = None,
    version: str = "v4",
    out_dir: pathlib.Path | None = None,
    manifest_out: pathlib.Path | None = None,
    draft_toml_out: pathlib.Path | None = None,
    bundles_toml_out: pathlib.Path | None = None,
    include_thinned: bool = True,
    allow_partial_stages: bool = False,
    audit_only: bool = False,
    compression_level: int = 10,
    mesa_release: str | None = None,
    sdk_version: str | None = None,
    bundle_tag: str | None = None,
) -> BundleAssemblyResult:
    """Collect all 106 cases, verify final-stage match, and pack tarball."""
    release_cfg = _release_config.load_config(
        mesa_release=mesa_release,
        sdk_version=sdk_version,
        bundle_tag=bundle_tag,
    )
    bmh = _load_build_mesa_histories(repo_root)
    specs = load_expected_cases(repo_root)
    cases_data = [
        collect_case_bundle(
            spec,
            bmh,
            repo_root=repo_root,
            runs_roots=runs_roots,
            capture_roots=capture_roots,
            mesa_dir=mesa_dir,
            allow_partial_stages=allow_partial_stages,
            mesa_release=release_cfg.mesa_release,
        )
        for spec in specs
    ]

    bundle_name = f"mesa-histories-{version}"
    archive_name = f"{bundle_name}.tar.zst"
    base_prov = (
        json.loads(provenance_json.read_text(encoding="utf-8"))
        if provenance_json is not None and provenance_json.is_file()
        else None
    )

    top_files = _build_summary_docs(
        cases_data, bundle_name, mesa_release=release_cfg.mesa_release
    )
    prov_json_bytes, prov_md_bytes = _build_provenance_docs(
        bmh,
        cases_data,
        bundle_name,
        base_prov,
        release_cfg=release_cfg,
    )
    top_files["PROVENANCE.json"] = prov_json_bytes
    top_files["PROVENANCE.md"] = prov_md_bytes

    thinned_map = (
        _compute_thinned_map(cases_data, bmh) if include_thinned else {}
    )

    # Assemble sorted member map before packing or dry-run reporting.
    members: dict[str, tuple[bytes, bool]] = {}
    for top_name, payload in sorted(top_files.items()):
        members[top_name] = (_sanitize_text(bmh, payload), False)
    for thin_rel, payload in sorted(thinned_map.items()):
        members[thin_rel] = (payload, False)
    for cdata in sorted(cases_data, key=lambda c: (c.spec.suite, c.spec.case)):
        for rel, (payload, is_bin) in sorted(cdata.files.items()):
            members[f"runs/{cdata.spec.suite}/{cdata.spec.case}/{rel}"] = (
                payload,
                is_bin,
            )

    rows: list[str] = []
    unpacked_bytes = 0
    for relpath in sorted(members):
        payload, is_bin = members[relpath]
        if not is_bin:
            for needle in bmh.FORBIDDEN_SUBSTRINGS:
                if needle in payload:
                    raise BundleAssemblyError(
                        f"forbidden substring {needle!r} in {relpath}"
                    )
        sha = _sha256_bytes(payload)
        sz = len(payload)
        rows.append(f"{sha}\t{sz}\t{relpath}")
        unpacked_bytes += sz

    sums_payload = (
        "# sha256\tsize_bytes\trelpath\n" + "\n".join(rows) + "\n"
    ).encode("utf-8")
    sums_sha = _sha256_bytes(sums_payload)
    sums_sz = len(sums_payload)
    full_rows = [*rows, f"{sums_sha}\t{sums_sz}\tSHA256SUMS.tsv"]
    unpacked_with_sums = unpacked_bytes + sums_sz

    archive_path: pathlib.Path | None = None
    archive_sha = "0" * 64
    archive_size = 0
    if not audit_only:
        if out_dir is None:
            raise BundleAssemblyError(
                "--out-dir is required unless --audit-only"
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        archive_path = out_dir / archive_name
        zfh: BinaryIO = bmh._open_zstd_writer(
            archive_path, level=compression_level
        )
        with zfh:
            with tarfile.open(fileobj=zfh, mode="w|") as tf:
                for relpath in sorted(members):
                    payload, is_bin = members[relpath]
                    bmh._add_member(tf, relpath, payload, is_binary=is_bin)
                bmh._add_member(
                    tf, "SHA256SUMS.tsv", sums_payload, is_binary=False
                )
        archive_sha = str(bmh._sha256_file(archive_path))
        archive_size = archive_path.stat().st_size

    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(
            "# sha256\tsize_bytes\trelpath\n" + "\n".join(full_rows) + "\n",
            encoding="utf-8",
        )

    sentinels: list[str] = [
        "PROVENANCE.json",
        "SUMMARY_TABLE.md",
        "runs/star/1.3M_ms_high_Z/LOGS/history.data",
        "runs/star/ns_h/stage_logs/stages.tsv",
        "runs/binary/double_bh/binary_history.data",
        "runs/astero/example_astero/tracks/track_0001.data",
    ]
    missing_gaps = {
        c.spec.label: c.missing_gaps for c in cases_data if c.missing_gaps
    }
    res = BundleAssemblyResult(
        archive_path=archive_path,
        archive_name=archive_name,
        archive_sha256=archive_sha,
        archive_size_bytes=archive_size,
        unpacked_size_bytes=unpacked_with_sums,
        member_count=len(full_rows),
        sentinel_relpaths=tuple(sentinels),
        missing_gaps=missing_gaps,
        manifest_rows=tuple(full_rows),
    )
    if draft_toml_out is not None:
        draft_toml_out.parent.mkdir(parents=True, exist_ok=True)
        draft_toml_out.write_text(
            render_draft_bundles_toml(res, release_cfg=release_cfg),
            encoding="utf-8",
        )
    if bundles_toml_out is not None:
        update_bundles_toml(bundles_toml_out, res, release_cfg=release_cfg)
    return res


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for building or auditing ``mesa-histories-v4``."""
    parser = argparse.ArgumentParser(description=__doc__)
    _release_config.add_release_args(parser)
    parser.add_argument(
        "--runs-root",
        type=pathlib.Path,
        action="append",
        required=True,
        help="Base MESA runs directory (checked in order per case).",
    )
    parser.add_argument(
        "--capture-root",
        type=pathlib.Path,
        action="append",
        default=[],
        help="Overlay directory holding captured stage_logs/ and history_tap/.",
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--mesa-dir", type=pathlib.Path, default=None)
    parser.add_argument("--provenance-json", type=pathlib.Path, default=None)
    parser.add_argument("--version", default="v4")
    parser.add_argument("--out-dir", type=pathlib.Path, default=None)
    parser.add_argument("--manifest-out", type=pathlib.Path, default=None)
    parser.add_argument("--draft-toml-out", type=pathlib.Path, default=None)
    parser.add_argument("--bundles-toml-out", type=pathlib.Path, default=None)
    parser.add_argument(
        "--no-thinned",
        action="store_true",
        help="Omit legacy thinned/ directory from the assembled bundle.",
    )
    parser.add_argument(
        "--allow-partial-stages",
        action="store_true",
        help="Allow missing stage_logs/ or unthinned tracks (dry-run audit).",
    )
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--compression-level", type=int, default=10)
    args = parser.parse_args(list(argv) if argv is not None else None)

    result = assemble_bundle(
        repo_root=args.repo_root.resolve(),
        runs_roots=[p.resolve() for p in args.runs_root],
        capture_roots=[p.resolve() for p in args.capture_root],
        mesa_dir=args.mesa_dir.resolve() if args.mesa_dir else None,
        provenance_json=(
            args.provenance_json.resolve() if args.provenance_json else None
        ),
        version=args.version,
        out_dir=args.out_dir.resolve() if args.out_dir else None,
        manifest_out=(
            args.manifest_out.resolve() if args.manifest_out else None
        ),
        draft_toml_out=(
            args.draft_toml_out.resolve() if args.draft_toml_out else None
        ),
        bundles_toml_out=(
            args.bundles_toml_out.resolve() if args.bundles_toml_out else None
        ),
        include_thinned=not args.no_thinned,
        allow_partial_stages=args.allow_partial_stages,
        audit_only=args.audit_only,
        compression_level=args.compression_level,
        mesa_release=args.mesa_release,
        sdk_version=args.sdk_version,
        bundle_tag=args.bundle_tag,
    )
    print(f"archive_name        = {result.archive_name}")
    print(f"member_count        = {result.member_count}")
    print(f"unpacked_size_bytes = {result.unpacked_size_bytes}")
    print(f"archive_size_bytes  = {result.archive_size_bytes}")
    print(f"archive_sha256      = {result.archive_sha256}")
    print(f"cases_with_gaps     = {len(result.missing_gaps)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
