#!/usr/bin/env python3
"""Unified 4-part speed attribution and version-comparison reporter.

Splits each star's (or stage's) speedup relative to a stored MESA reference
run into::

    speedup = steps_ratio * rounds_ratio * layers_ratio * per_layer_round_ratio

where:
- ``steps_ratio = mesa_steps / ours_steps``
- ``rounds_ratio = mesa_iters_per_step / ours_iters_per_step``
- ``layers_ratio = mesa_zones / ours_zones``
- ``per_layer_round_ratio =``
  ``speedup / (steps_ratio * rounds_ratio * layers_ratio)``

Also reports retries, end-age gap, top-3 stage and operator shares, multi-stage
splits, stretch-mismatch flags, summary statistics (including the
transport-heavy split), and optional version-over-version deltas.

Stdlib-only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics as st
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

STAGE_COLS: tuple[str, ...] = (
    "s_prepare_ms",
    "s_transport_ms",
    "s_structure_ms",
    "s_remesh_ms",
    "s_tryend_ms",
)
OP_COLS: tuple[str, ...] = (
    "eos_ms",
    "kap_ms",
    "net_ms",
    "jacobian_ms",
    "neu_ms",
    "predictive_ms",
    "c_linear_ms",
)
ALL_PART_COLS: tuple[str, ...] = STAGE_COLS + OP_COLS
TOP_OP_COLS: tuple[str, ...] = (
    "eos_ms",
    "kap_ms",
    "net_ms",
    "jacobian_ms",
    "neu_ms",
    "predictive_ms",
)
DEFAULT_MESA_REF_DIR = (
    Path.home() / "mesa-references" / "mesa-histories-v4" / "runs" / "star"
)


@dataclass(frozen=True)
class HistoryStats:
    """Summary of a MESA-layout ``history.data`` file."""

    zones: list[float]
    iters: list[float]
    end_age: float | None


@dataclass(frozen=True)
class OursRun:
    """Aggregated measurements from one ``steps.tsv`` and its histories."""

    steps: int
    iters: int
    wall_s: float
    tries: int
    parts_s: dict[str, float]
    zones: float | None
    end_age: float | None


@dataclass(frozen=True)
class AttribRecord:
    """Attribution record for one star or one stage of a chained run."""

    run_name: str
    case: str
    stage_index: int
    stage_count: int
    mesa_stage_count: int
    stage_label: str
    mesa_steps: int
    ours_steps: int
    mesa_iters_per_step: float
    ours_iters_per_step: float
    mesa_zones: float
    ours_zones: float
    mesa_wall_s: float
    ours_wall_s: float
    speedup: float
    steps_ratio: float
    rounds_ratio: float
    layers_ratio: float
    per_layer_round_ratio: float
    mesa_retries: int
    ours_retries: int
    mesa_end_age: float | None
    ours_end_age: float | None
    end_age_gap: float | None
    top_stages: list[tuple[str, float]]
    top_ops: list[tuple[str, float]]
    transport_share: float
    eos_share: float
    stretch_mismatch: bool
    mismatch_reasons: list[str]


@dataclass(frozen=True)
class GroupSummary:
    """Geometric-mean summary over a group of matched attribution records."""

    count: int
    speedup_geomean: float | None
    steps_geomean: float | None
    rounds_geomean: float | None
    layers_geomean: float | None
    per_layer_round_geomean: float | None
    total_ours_s: float


@dataclass(frozen=True)
class SummaryStats:
    """Aggregate summary statistics over matched (non-mismatched) records."""

    matched_count: int
    total_count: int
    mismatched_count: int
    total_mesa_s: float
    total_ours_s: float
    speedup_geomean: float | None
    steps_geomean: float | None
    rounds_geomean: float | None
    layers_geomean: float | None
    per_layer_round_geomean: float | None
    speedup_median: float | None
    speedup_min: float | None
    speedup_max: float | None
    total_mesa_retries: int
    total_ours_retries: int
    retry_cases: list[dict[str, Any]]
    transport_heavy_cases: list[str]
    transport_heavy: GroupSummary
    others: GroupSummary
    others_eos_share_median: float | None
    below_3x: list[str]


@dataclass(frozen=True)
class DeltaRecord:
    """Version-over-version comparison for one matched ``(case, stage)``."""

    case: str
    stage_label: str
    prev_wall_s: float
    curr_wall_s: float
    wall_delta_s: float
    wall_speed_ratio: float
    prev_speedup: float
    curr_speedup: float
    speedup_ratio: float
    prev_steps: int
    curr_steps: int
    prev_iters_per_step: float
    curr_iters_per_step: float
    prev_retries: int
    curr_retries: int


def parse_history_file(path: Path) -> HistoryStats:
    """Parse ``num_zones``, ``num_iters``, and final ``star_age``.

    Args:
        path: Path to a MESA-layout ``history.data`` file.

    Returns:
        Parsed zone counts, iteration counts, and final age (if present).
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 7:
        return HistoryStats(zones=[], iters=[], end_age=None)
    names = lines[5].split()
    idx_z = names.index("num_zones") if "num_zones" in names else None
    idx_it = names.index("num_iters") if "num_iters" in names else None
    idx_age = names.index("star_age") if "star_age" in names else None

    zones: list[float] = []
    iters: list[float] = []
    end_age: float | None = None
    for line in lines[6:]:
        parts = line.split()
        if not parts:
            continue
        if idx_z is not None and idx_z < len(parts):
            try:
                zones.append(float(parts[idx_z]))
            except ValueError:
                pass
        if idx_it is not None and idx_it < len(parts):
            try:
                iters.append(float(parts[idx_it]))
            except ValueError:
                pass
        if idx_age is not None and idx_age < len(parts):
            try:
                val = float(parts[idx_age].replace("D", "E").replace("d", "e"))
            except ValueError:
                continue
            if math.isfinite(val):
                end_age = val
    return HistoryStats(zones=zones, iters=iters, end_age=end_age)


def infer_case_name(run_dir: Path) -> str:
    """Infer the test-suite case name from ``run.txt`` or the directory name.

    Args:
        run_dir: Directory holding ``steps.tsv`` and optionally ``run.txt``.

    Returns:
        Inferred case identifier string.
    """
    run_txt = run_dir / "run.txt"
    if run_txt.is_file():
        head = run_txt.read_text(encoding="utf-8", errors="replace")[:4000]
        match = re.search(r"test_suite/([^/\s]+)/", head) or re.search(
            r"cases/([^/\s]+)_dir/", head
        )
        if match:
            return match.group(1)
    if re.match(r"^(part_?\d+|stage\d+)", run_dir.name):
        return run_dir.parent.name
    return run_dir.name


def load_ours_run(run_dir: Path) -> OursRun | None:
    """Load one run directory containing ``steps.tsv``.

    Args:
        run_dir: Directory containing ``steps.tsv`` and optionally
            ``history.data`` files beneath it.

    Returns:
        Aggregated :class:`OursRun`, or ``None`` if ``steps.tsv`` is absent or
        empty.
    """
    steps_path = run_dir / "steps.tsv"
    if not steps_path.is_file():
        return None
    with steps_path.open(encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    if not rows:
        return None

    iters = 0
    wall_s = 0.0
    tries = 0
    parts_s: dict[str, float] = {k: 0.0 for k in ALL_PART_COLS}
    for row in rows:
        raw_it = row.get("iterations")
        raw_wall = row.get("wall_s")
        raw_tries = row.get("tries")
        if raw_it is not None:
            try:
                iters += int(raw_it)
            except ValueError:
                pass
        if raw_wall is not None:
            try:
                wall_s += float(raw_wall)
            except ValueError:
                pass
        if raw_tries is not None:
            try:
                tries += int(raw_tries)
            except ValueError:
                pass
        for col in ALL_PART_COLS:
            raw_part = row.get(col)
            if raw_part is not None:
                try:
                    parts_s[col] += float(raw_part) / 1.0e3
                except ValueError:
                    pass

    zones: list[float] = []
    end_age: float | None = None
    for hist_path in sorted(run_dir.rglob("history.data")):
        stats = parse_history_file(hist_path)
        zones.extend(stats.zones)
        if stats.end_age is not None:
            end_age = stats.end_age

    mean_zones = (sum(zones) / len(zones)) if zones else None
    return OursRun(
        steps=len(rows),
        iters=iters,
        wall_s=wall_s,
        tries=tries,
        parts_s=parts_s,
        zones=mean_zones,
        end_age=end_age,
    )


def _is_stage_name(name: str) -> bool:
    """Return ``True`` when a directory name identifies a numbered stage."""
    return bool(re.match(r"^(part_?\d+|stage\d+)", name))


def _record_run_dir(
    groups: dict[str, list[tuple[Path, str]]],
    run_dir: Path,
) -> None:
    """Assign a single ``steps.tsv`` directory strictly by its own name."""
    case = infer_case_name(run_dir)
    label = run_dir.name if _is_stage_name(run_dir.name) else "single"
    groups.setdefault(case, []).append((run_dir, label))


def group_runs_by_case(
    run_dirs: Sequence[Path],
) -> list[tuple[str, list[tuple[Path, str]]]]:
    """Discover run directories and group chained stages by their own case.

    Each directory containing ``steps.tsv`` is named strictly from its own
    ``run.txt`` (falling back to its own directory name, or its parent name
    only for numbered ``part_*``/``stage*`` directories). Folders are joined
    as stages only when they name the same case; a sibling with a different or
    unknown case name is never merged into another case.

    Args:
        run_dirs: Paths supplied via ``--run-dir`` or ``--prev-run-dir``.

    Returns:
        Ordered ``(case_name, [(stage_dir, stage_label), ...])`` groups.
    """
    seen: set[Path] = set()
    groups: dict[str, list[tuple[Path, str]]] = {}

    def _add_if_new(path: Path) -> None:
        resolved = path.resolve()
        if resolved in seen:
            return
        seen.add(resolved)
        _record_run_dir(groups, path)

    for root in run_dirs:
        if (root / "steps.tsv").is_file():
            _add_if_new(root)
            continue
        if not root.is_dir():
            continue
        for child in sorted(p for p in root.iterdir() if p.is_dir()):
            if (child / "steps.tsv").is_file():
                _add_if_new(child)
                continue
            for sub in sorted(p for p in child.iterdir() if p.is_dir()):
                if (sub / "steps.tsv").is_file():
                    _add_if_new(sub)
    return list(groups.items())


def _load_mesa_stage(
    case_dir: Path,
    case_json: dict[str, Any],
    stage_idx: int,
    stage_count: int,
    stage_label: str,
) -> tuple[int, float, float, float, int, float | None] | None:
    """Return ``(steps, iters_per_step, zones, wall_s, retries, end_age)``."""
    stage_runs = case_json.get("stage_runs") or []
    hist_files = list(case_json.get("history_files") or [])

    stage_logs = sorted(
        (case_dir / "stage_logs").glob("part_*/history.data")
    ) if (case_dir / "stage_logs").is_dir() else []

    is_named_stage = bool(re.match(r"^(part_?\d+|stage\d+)", stage_label))
    if (stage_count > 1 or is_named_stage) and stage_idx < len(stage_runs):
        st_entry = stage_runs[stage_idx]
        mesa_steps = int(st_entry["steps"])
        mesa_wall_s = float(st_entry["mesa_runtime_min"]) * 60.0
        mesa_retries = int(st_entry.get("retries", 0))
        if stage_idx < len(stage_logs):
            hs_paths = [stage_logs[stage_idx]]
        elif stage_idx < len(hist_files):
            hs_paths = [case_dir / hist_files[stage_idx]]
        else:
            hs_paths = [case_dir / h for h in hist_files]
    elif len(stage_runs) == 1:
        st_entry = stage_runs[0]
        mesa_steps = int(case_json["steps"])
        mesa_wall_s = float(st_entry["mesa_runtime_min"]) * 60.0
        mesa_retries = int(case_json.get("retries", st_entry.get("retries", 0)))
        hs_paths = [case_dir / h for h in hist_files]
    elif stage_runs:
        st_entry = stage_runs[-1]
        mesa_steps = int(case_json["steps"])
        mesa_wall_s = float(st_entry["mesa_runtime_min"]) * 60.0
        mesa_retries = int(case_json.get("retries", 0))
        hs_paths = [case_dir / h for h in hist_files]
    else:
        return None

    zones: list[float] = []
    iters: list[float] = []
    end_age: float | None = None
    for hp in hs_paths:
        if not hp.is_file():
            continue
        parsed = parse_history_file(hp)
        zones.extend(parsed.zones)
        iters.extend(parsed.iters)
        if parsed.end_age is not None:
            end_age = parsed.end_age

    if not zones or not iters or mesa_steps <= 0:
        return None
    return (
        mesa_steps,
        sum(iters) / len(iters),
        sum(zones) / len(zones),
        mesa_wall_s,
        mesa_retries,
        end_age,
    )


def _top_shares(
    parts_s: dict[str, float],
    wall_s: float,
    keys: Sequence[str],
    strip_prefix: str = "",
) -> list[tuple[str, float]]:
    """Return top-3 ``(label, fraction_of_wall)`` sorted descending."""
    if wall_s <= 0.0:
        return []
    ranked = []
    for key in keys:
        if key not in parts_s:
            continue
        label = key
        if strip_prefix and label.startswith(strip_prefix):
            label = label[len(strip_prefix) :]
        if label.endswith("_ms"):
            label = label[:-3]
        ranked.append((label, parts_s[key] / wall_s))
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked[:3]


def _geomean(values: Sequence[float]) -> float | None:
    """Return geometric mean of strictly positive finite values."""
    pos = [v for v in values if v > 0.0 and math.isfinite(v)]
    if not pos:
        return None
    return math.exp(st.mean(math.log(v) for v in pos))


def compute_records(
    run_dirs: Sequence[Path],
    mesa_ref_dir: Path,
    steps_ratio_min: float = 0.7,
    steps_ratio_max: float = 1.45,
) -> list[AttribRecord]:
    """Compute attribution records for every discovered run or stage.

    Args:
        run_dirs: One or more run/batch/multi-stage directories.
        mesa_ref_dir: Root directory containing ``<case>/case_result.json``.
        steps_ratio_min: Lower bound for matched ``mesa_steps / ours_steps``.
        steps_ratio_max: Upper bound for matched ``mesa_steps / ours_steps``.

    Returns:
        Sorted list of :class:`AttribRecord` entries.
    """
    records: list[AttribRecord] = []
    for case, stages in group_runs_by_case(run_dirs):
        case_dir = mesa_ref_dir / case
        case_json_path = case_dir / "case_result.json"
        if not case_json_path.is_file():
            continue
        case_json = json.loads(case_json_path.read_text(encoding="utf-8"))
        mesa_stage_runs = case_json.get("stage_runs") or []
        mesa_stage_count = len(mesa_stage_runs)
        ours_stage_count = len(stages)

        for idx, (stage_dir, stage_label) in enumerate(stages):
            ours = load_ours_run(stage_dir)
            if (
                ours is None
                or ours.steps <= 0
                or ours.iters <= 0
                or ours.wall_s <= 0.0
                or ours.zones is None
                or ours.zones <= 0.0
            ):
                continue
            mesa = _load_mesa_stage(
                case_dir, case_json, idx, ours_stage_count, stage_label
            )
            if mesa is None:
                continue
            (
                mesa_steps,
                mesa_ips,
                mesa_zones,
                mesa_wall_s,
                mesa_retries,
                mesa_end_age,
            ) = mesa

            ours_ips = ours.iters / ours.steps
            steps_ratio = mesa_steps / ours.steps
            rounds_ratio = mesa_ips / ours_ips
            layers_ratio = mesa_zones / ours.zones
            speedup = mesa_wall_s / ours.wall_s
            per_layer_round = speedup / (
                steps_ratio * rounds_ratio * layers_ratio
            )
            ours_retries = ours.tries - ours.steps
            end_age_gap: float | None = None
            if (
                mesa_end_age is not None
                and ours.end_age is not None
                and mesa_end_age != 0.0
            ):
                end_age_gap = (ours.end_age - mesa_end_age) / mesa_end_age

            reasons: list[str] = []
            if ours_stage_count != mesa_stage_count:
                reasons.append(
                    f"stage_count_{ours_stage_count}_vs_{mesa_stage_count}"
                )
            if not (steps_ratio_min < steps_ratio < steps_ratio_max):
                reasons.append(
                    f"steps_ratio_{steps_ratio:.2f}_outside_"
                    f"[{steps_ratio_min:.2f},{steps_ratio_max:.2f}]"
                )

            label = stage_label if ours_stage_count > 1 else "single"
            records.append(
                AttribRecord(
                    run_name=stage_dir.name,
                    case=case,
                    stage_index=idx,
                    stage_count=ours_stage_count,
                    mesa_stage_count=mesa_stage_count,
                    stage_label=label,
                    mesa_steps=mesa_steps,
                    ours_steps=ours.steps,
                    mesa_iters_per_step=mesa_ips,
                    ours_iters_per_step=ours_ips,
                    mesa_zones=mesa_zones,
                    ours_zones=ours.zones,
                    mesa_wall_s=mesa_wall_s,
                    ours_wall_s=ours.wall_s,
                    speedup=speedup,
                    steps_ratio=steps_ratio,
                    rounds_ratio=rounds_ratio,
                    layers_ratio=layers_ratio,
                    per_layer_round_ratio=per_layer_round,
                    mesa_retries=mesa_retries,
                    ours_retries=ours_retries,
                    mesa_end_age=mesa_end_age,
                    ours_end_age=ours.end_age,
                    end_age_gap=end_age_gap,
                    top_stages=_top_shares(
                        ours.parts_s, ours.wall_s, STAGE_COLS, strip_prefix="s_"
                    ),
                    top_ops=_top_shares(
                        ours.parts_s, ours.wall_s, TOP_OP_COLS
                    ),
                    transport_share=ours.parts_s.get("s_transport_ms", 0.0)
                    / ours.wall_s,
                    eos_share=ours.parts_s.get("eos_ms", 0.0) / ours.wall_s,
                    stretch_mismatch=bool(reasons),
                    mismatch_reasons=reasons,
                )
            )
    records.sort(key=lambda r: (r.case, r.stage_index))
    return records


def _group_summary(records: Sequence[AttribRecord]) -> GroupSummary:
    return GroupSummary(
        count=len(records),
        speedup_geomean=_geomean([r.speedup for r in records]),
        steps_geomean=_geomean([r.steps_ratio for r in records]),
        rounds_geomean=_geomean([r.rounds_ratio for r in records]),
        layers_geomean=_geomean([r.layers_ratio for r in records]),
        per_layer_round_geomean=_geomean(
            [r.per_layer_round_ratio for r in records]
        ),
        total_ours_s=sum(r.ours_wall_s for r in records),
    )


def summarize(
    records: Sequence[AttribRecord],
    transport_share_threshold: float = 0.5,
) -> SummaryStats:
    """Compute aggregate summary statistics over matched records.

    Args:
        records: Full list of attribution records.
        transport_share_threshold: Fraction of wall time in ``s_transport_ms``
            above which a record is classified as transport-heavy.

    Returns:
        Aggregated :class:`SummaryStats`.
    """
    matched = [r for r in records if not r.stretch_mismatch]
    speedups = [r.speedup for r in matched]
    transport_heavy = [
        r for r in matched if r.transport_share > transport_share_threshold
    ]
    others = [
        r for r in matched if r.transport_share <= transport_share_threshold
    ]
    retry_cases = [
        {
            "case": r.case,
            "stage_label": r.stage_label,
            "mesa_retries": r.mesa_retries,
            "ours_retries": r.ours_retries,
        }
        for r in matched
        if r.mesa_retries or r.ours_retries
    ]
    return SummaryStats(
        matched_count=len(matched),
        total_count=len(records),
        mismatched_count=len(records) - len(matched),
        total_mesa_s=sum(r.mesa_wall_s for r in matched),
        total_ours_s=sum(r.ours_wall_s for r in matched),
        speedup_geomean=_geomean(speedups),
        steps_geomean=_geomean([r.steps_ratio for r in matched]),
        rounds_geomean=_geomean([r.rounds_ratio for r in matched]),
        layers_geomean=_geomean([r.layers_ratio for r in matched]),
        per_layer_round_geomean=_geomean(
            [r.per_layer_round_ratio for r in matched]
        ),
        speedup_median=st.median(speedups) if speedups else None,
        speedup_min=min(speedups) if speedups else None,
        speedup_max=max(speedups) if speedups else None,
        total_mesa_retries=sum(r.mesa_retries for r in matched),
        total_ours_retries=sum(r.ours_retries for r in matched),
        retry_cases=retry_cases,
        transport_heavy_cases=[r.case for r in transport_heavy],
        transport_heavy=_group_summary(transport_heavy),
        others=_group_summary(others),
        others_eos_share_median=(
            st.median([r.eos_share for r in others]) if others else None
        ),
        below_3x=[r.case for r in matched if r.speedup < 3.0],
    )


def compute_deltas(
    current: Sequence[AttribRecord],
    previous: Sequence[AttribRecord],
) -> list[DeltaRecord]:
    """Compare current records against previous records by ``(case, stage)``.

    Args:
        current: Records from ``--run-dir``.
        previous: Records from ``--prev-run-dir``.

    Returns:
        Sorted list of :class:`DeltaRecord` entries for overlapping keys.
    """
    prev_map = {(r.case, r.stage_label): r for r in previous}
    deltas: list[DeltaRecord] = []
    for cur in current:
        prev = prev_map.get((cur.case, cur.stage_label))
        if prev is None:
            continue
        deltas.append(
            DeltaRecord(
                case=cur.case,
                stage_label=cur.stage_label,
                prev_wall_s=prev.ours_wall_s,
                curr_wall_s=cur.ours_wall_s,
                wall_delta_s=cur.ours_wall_s - prev.ours_wall_s,
                wall_speed_ratio=prev.ours_wall_s / cur.ours_wall_s,
                prev_speedup=prev.speedup,
                curr_speedup=cur.speedup,
                speedup_ratio=cur.speedup / prev.speedup,
                prev_steps=prev.ours_steps,
                curr_steps=cur.ours_steps,
                prev_iters_per_step=prev.ours_iters_per_step,
                curr_iters_per_step=cur.ours_iters_per_step,
                prev_retries=prev.ours_retries,
                curr_retries=cur.ours_retries,
            )
        )
    deltas.sort(key=lambda d: (d.case, d.stage_label))
    return deltas


def _fmt_opt(val: float | None, fmt: str = ".2f") -> str:
    return "-" if val is None else format(val, fmt)


def _fmt_shares(items: Sequence[tuple[str, float]]) -> str:
    return " ".join(f"{name} {100.0 * frac:.0f}%" for name, frac in items)


def format_text(
    records: Sequence[AttribRecord],
    summary: SummaryStats,
    deltas: Sequence[DeltaRecord],
    label: str,
    prev_label: str,
) -> str:
    """Render human-readable attribution tables."""
    lines: list[str] = []
    lines.append(
        f"{'case':26s} {'stage':10s} {'Mstp':>5s} {'ostp':>5s} | "
        f"{'Mit':>4s} {'oit':>4s} | {'Mz':>5s} {'oz':>5s} | "
        f"{'Mwall':>7s} {'owall':>7s} | "
        f"{'speed':>6s} = {'stp':>4s} {'rnd':>4s} {'lay':>4s} {'rest':>6s} | "
        f"{'age_gap':>8s} | flag | top_stages | top_ops"
    )
    for r in sorted(
        records, key=lambda rec: (rec.stretch_mismatch, rec.speedup)
    ):
        flag = ",".join(r.mismatch_reasons) if r.stretch_mismatch else "ok"
        age_str = (
            "-" if r.end_age_gap is None else f"{100.0 * r.end_age_gap:+.2f}%"
        )
        lines.append(
            f"{r.case[:26]:26s} {r.stage_label[:10]:10s} "
            f"{r.mesa_steps:5d} {r.ours_steps:5d} | "
            f"{r.mesa_iters_per_step:4.1f} {r.ours_iters_per_step:4.1f} | "
            f"{r.mesa_zones:5.0f} {r.ours_zones:5.0f} | "
            f"{r.mesa_wall_s:7.1f} {r.ours_wall_s:7.2f} | "
            f"{r.speedup:6.1f} = {r.steps_ratio:4.2f} {r.rounds_ratio:4.2f} "
            f"{r.layers_ratio:4.2f} {r.per_layer_round_ratio:6.2f} | "
            f"{age_str:>8s} | {flag} | {_fmt_shares(r.top_stages)} | "
            f"{_fmt_shares(r.top_ops)}"
        )

    lines.append("")
    lines.append(
        f"[{label}] {summary.matched_count}/{summary.total_count} matched "
        f"({summary.mismatched_count} stretch/stage mismatch); "
        f"geomean speed {_fmt_opt(summary.speedup_geomean)} = "
        f"steps {_fmt_opt(summary.steps_geomean)} x "
        f"rounds {_fmt_opt(summary.rounds_geomean)} x "
        f"layers {_fmt_opt(summary.layers_geomean)} x "
        f"per_layer_round {_fmt_opt(summary.per_layer_round_geomean)}; "
        f"median {_fmt_opt(summary.speedup_median, '.1f')} "
        f"range {_fmt_opt(summary.speedup_min, '.1f')}-"
        f"{_fmt_opt(summary.speedup_max, '.1f')}"
    )
    lines.append(
        f"total MESA {summary.total_mesa_s:.1f}s vs ours "
        f"{summary.total_ours_s:.2f}s; retries MESA "
        f"{summary.total_mesa_retries} vs ours {summary.total_ours_retries}"
    )
    th = summary.transport_heavy
    ot = summary.others
    lines.append(
        f"transport-heavy ({th.count}): {summary.transport_heavy_cases} "
        f"geomean {_fmt_opt(th.speedup_geomean)} "
        f"({_fmt_opt(th.steps_geomean)} {_fmt_opt(th.rounds_geomean)} "
        f"{_fmt_opt(th.layers_geomean)} "
        f"{_fmt_opt(th.per_layer_round_geomean)}) wall {th.total_ours_s:.2f}s"
    )
    lines.append(
        f"others ({ot.count}): geomean {_fmt_opt(ot.speedup_geomean)} "
        f"({_fmt_opt(ot.steps_geomean)} {_fmt_opt(ot.rounds_geomean)} "
        f"{_fmt_opt(ot.layers_geomean)} "
        f"{_fmt_opt(ot.per_layer_round_geomean)}) "
        f"eos_share_median {_fmt_opt(summary.others_eos_share_median)}"
    )
    if summary.below_3x:
        lines.append(f"below 3x: {summary.below_3x}")

    if deltas:
        lines.append("")
        lines.append(
            f"delta ({prev_label} -> {label}): {len(deltas)} matched; "
            f"geomean wall_speed_ratio "
            f"{_fmt_opt(_geomean([d.wall_speed_ratio for d in deltas]))}, "
            f"total wall_delta {sum(d.wall_delta_s for d in deltas):+.2f}s"
        )
        lines.append(
            f"{'case':26s} {'stage':10s} {'prev_s':>7s} {'curr_s':>7s} "
            f"{'delta_s':>8s} {'x_fast':>6s} {'p_spd':>6s} {'c_spd':>6s} "
            f"{'p_stp':>5s} {'c_stp':>5s} {'p_ret':>5s} {'c_ret':>5s}"
        )
        for d in deltas:
            lines.append(
                f"{d.case[:26]:26s} {d.stage_label[:10]:10s} "
                f"{d.prev_wall_s:7.2f} {d.curr_wall_s:7.2f} "
                f"{d.wall_delta_s:+8.2f} {d.wall_speed_ratio:6.2f} "
                f"{d.prev_speedup:6.2f} {d.curr_speedup:6.2f} "
                f"{d.prev_steps:5d} {d.curr_steps:5d} "
                f"{d.prev_retries:5d} {d.curr_retries:5d}"
            )
    return "\n".join(lines) + "\n"


def format_tsv(
    records: Sequence[AttribRecord],
    deltas: Sequence[DeltaRecord],
) -> str:
    """Render tab-separated attribution rows (and optional delta rows)."""
    header = [
        "case",
        "stage_label",
        "mesa_steps",
        "ours_steps",
        "mesa_iters_per_step",
        "ours_iters_per_step",
        "mesa_zones",
        "ours_zones",
        "mesa_wall_s",
        "ours_wall_s",
        "speedup",
        "steps_ratio",
        "rounds_ratio",
        "layers_ratio",
        "per_layer_round_ratio",
        "mesa_retries",
        "ours_retries",
        "end_age_gap",
        "stretch_mismatch",
        "mismatch_reasons",
        "top_stages",
        "top_ops",
    ]
    lines = ["\t".join(header)]
    for r in records:
        age = "" if r.end_age_gap is None else f"{r.end_age_gap:.6g}"
        row = [
            r.case,
            r.stage_label,
            str(r.mesa_steps),
            str(r.ours_steps),
            f"{r.mesa_iters_per_step:.4f}",
            f"{r.ours_iters_per_step:.4f}",
            f"{r.mesa_zones:.2f}",
            f"{r.ours_zones:.2f}",
            f"{r.mesa_wall_s:.4f}",
            f"{r.ours_wall_s:.4f}",
            f"{r.speedup:.6f}",
            f"{r.steps_ratio:.6f}",
            f"{r.rounds_ratio:.6f}",
            f"{r.layers_ratio:.6f}",
            f"{r.per_layer_round_ratio:.6f}",
            str(r.mesa_retries),
            str(r.ours_retries),
            age,
            "1" if r.stretch_mismatch else "0",
            ",".join(r.mismatch_reasons),
            _fmt_shares(r.top_stages),
            _fmt_shares(r.top_ops),
        ]
        lines.append("\t".join(row))
    if deltas:
        lines.append("")
        lines.append(
            "\t".join(
                [
                    "delta_case",
                    "stage_label",
                    "prev_wall_s",
                    "curr_wall_s",
                    "wall_delta_s",
                    "wall_speed_ratio",
                    "prev_speedup",
                    "curr_speedup",
                    "speedup_ratio",
                    "prev_steps",
                    "curr_steps",
                    "prev_retries",
                    "curr_retries",
                ]
            )
        )
        for d in deltas:
            lines.append(
                "\t".join(
                    [
                        d.case,
                        d.stage_label,
                        f"{d.prev_wall_s:.4f}",
                        f"{d.curr_wall_s:.4f}",
                        f"{d.wall_delta_s:+.4f}",
                        f"{d.wall_speed_ratio:.6f}",
                        f"{d.prev_speedup:.6f}",
                        f"{d.curr_speedup:.6f}",
                        f"{d.speedup_ratio:.6f}",
                        str(d.prev_steps),
                        str(d.curr_steps),
                        str(d.prev_retries),
                        str(d.curr_retries),
                    ]
                )
            )
    return "\n".join(lines) + "\n"


def format_json(
    records: Sequence[AttribRecord],
    summary: SummaryStats,
    deltas: Sequence[DeltaRecord],
    label: str,
    prev_label: str,
) -> str:
    """Render full structured attribution report as JSON."""
    payload = {
        "label": label,
        "prev_label": prev_label if deltas else None,
        "records": [asdict(r) for r in records],
        "summary": asdict(summary),
        "deltas": [asdict(d) for d in deltas],
    }
    return json.dumps(payload, indent=2, sort_keys=False) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "4-part speed attribution and version-over-version comparison "
            "against MESA reference runs."
        )
    )
    parser.add_argument(
        "--mesa-ref-dir",
        type=Path,
        default=DEFAULT_MESA_REF_DIR,
        help="Root directory of MESA reference runs (<case>/case_result.json).",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        action="append",
        required=True,
        help="Current run directory, stage parent, or batch root (repeatable).",
    )
    parser.add_argument(
        "--prev-run-dir",
        type=Path,
        action="append",
        default=[],
        help="Previous run directory for delta comparison (repeatable).",
    )
    parser.add_argument(
        "--label",
        default="current",
        help="Label for the current run set.",
    )
    parser.add_argument(
        "--prev-label",
        default="previous",
        help="Label for the previous run set.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "tsv", "json"),
        default="text",
        help="Output format.",
    )
    parser.add_argument(
        "--steps-ratio-min",
        type=float,
        default=0.7,
        help="Lower stretch-match bound on mesa_steps / ours_steps.",
    )
    parser.add_argument(
        "--steps-ratio-max",
        type=float,
        default=1.45,
        help="Upper stretch-match bound on mesa_steps / ours_steps.",
    )
    parser.add_argument(
        "--transport-share-threshold",
        type=float,
        default=0.5,
        help="s_transport_ms / wall_s threshold for transport-heavy split.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    records = compute_records(
        run_dirs=args.run_dir,
        mesa_ref_dir=args.mesa_ref_dir,
        steps_ratio_min=args.steps_ratio_min,
        steps_ratio_max=args.steps_ratio_max,
    )
    summary = summarize(
        records,
        transport_share_threshold=args.transport_share_threshold,
    )
    deltas: list[DeltaRecord] = []
    if args.prev_run_dir:
        prev_records = compute_records(
            run_dirs=args.prev_run_dir,
            mesa_ref_dir=args.mesa_ref_dir,
            steps_ratio_min=args.steps_ratio_min,
            steps_ratio_max=args.steps_ratio_max,
        )
        deltas = compute_deltas(records, prev_records)

    if args.format == "json":
        sys.stdout.write(
            format_json(records, summary, deltas, args.label, args.prev_label)
        )
    elif args.format == "tsv":
        sys.stdout.write(format_tsv(records, deltas))
    else:
        sys.stdout.write(
            format_text(records, summary, deltas, args.label, args.prev_label)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
