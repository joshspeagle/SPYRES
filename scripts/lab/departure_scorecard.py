#!/usr/bin/env python3
"""Score engine departures against self-convergence, conservation, and cost.

Compares an ``off`` variant (baseline) and an ``on`` variant (departure) across
``base`` and ``fine`` resolutions using saved ``star_run`` output directories
(``LOGS/history.data``, and optional ``steps.tsv`` and ``energy.tsv``).

Unavailable files or all-NaN columns are reported as ``None`` / ``"n/a"`` and
never filled with synthetic values.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import pathlib
import sys
from typing import Any

DEFAULT_XC_TARGETS: tuple[float, ...] = (0.5, 0.3, 0.1, 0.01)
OBSERVABLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("log_L", ("log_L",)),
    ("log_Teff", ("log_Teff",)),
    ("log_Tc", ("log_cntr_T", "log_center_T")),
)


def _parse_float(raw: str) -> float:
    text = raw.strip().replace("D", "E").replace("d", "e")
    return float(text)


def _finite_max_abs(values: list[float]) -> float | None:
    finite = [abs(v) for v in values if math.isfinite(v)]
    return max(finite) if finite else None


def _pick_column(
    table: dict[str, list[float]], aliases: tuple[str, ...]
) -> list[float] | None:
    for name in aliases:
        if name in table:
            return table[name]
    return None


def read_history(path: pathlib.Path) -> dict[str, list[float]]:
    """Read a MESA-format ``LOGS/history.data`` into column lists.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file lacks the expected 6-line MESA header.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 7:
        raise ValueError(f"{path}: expected MESA history header + data rows")
    cols = lines[5].split()
    if not cols:
        raise ValueError(f"{path}: empty column header on line 6")
    data: list[list[float]] = [[] for _ in cols]
    for lineno, line in enumerate(lines[6:], start=7):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != len(cols):
            raise ValueError(
                f"{path}:{lineno}: expected {len(cols)} columns, "
                f"got {len(parts)}"
            )
        for idx, tok in enumerate(parts):
            data[idx].append(_parse_float(tok))
    return dict(zip(cols, data, strict=True))


def read_tsv(path: pathlib.Path) -> dict[str, list[str]]:
    """Read a tab-separated file, skipping ``#`` comment lines."""
    rows: list[list[str]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for line in handle:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            rows.append(next(csv.reader([line], delimiter="\t")))
    if not rows:
        return {}
    header = rows[0]
    out: dict[str, list[str]] = {col: [] for col in header}
    for row in rows[1:]:
        if len(row) != len(header):
            continue
        for col, val in zip(header, row, strict=True):
            out[col].append(val)
    return out


def _float_col(tsv: dict[str, list[str]], name: str) -> list[float]:
    if name not in tsv:
        return []
    out: list[float] = []
    for raw in tsv[name]:
        try:
            out.append(_parse_float(raw))
        except ValueError:
            out.append(math.nan)
    return out


def _int_col(tsv: dict[str, list[str]], name: str) -> list[int]:
    if name not in tsv:
        return []
    out: list[int] = []
    for raw in tsv[name]:
        try:
            out.append(int(raw.strip()))
        except ValueError:
            continue
    return out


def _interp_at_xc(
    hist: dict[str, list[float]], xc: float
) -> dict[str, float] | None:
    xh = hist.get("center_h1")
    age = hist.get("star_age")
    if not xh or not age or len(xh) != len(age):
        return None
    idx: int | None = None
    for i, val in enumerate(xh):
        if math.isfinite(val) and val <= xc:
            idx = i
            break
    if idx is None:
        return None
    if idx == 0:
        w = 0.0
        i0 = i1 = 0
    else:
        i0, i1 = idx - 1, idx
        dx = xh[i0] - xh[i1]
        if dx == 0.0:
            w = 0.0
        else:
            w = (xh[i0] - xc) / dx
    point: dict[str, float] = {
        "star_age": age[i0] + w * (age[i1] - age[i0]),
    }
    for key, aliases in OBSERVABLES:
        col = _pick_column(hist, aliases)
        if col is not None and len(col) > i1:
            point[key] = col[i0] + w * (col[i1] - col[i0])
    return point


@dataclasses.dataclass(frozen=True)
class RunSummary:
    """Summary statistics extracted from one ``star_run`` output directory."""

    path: str
    rows: int
    mean_zones: float | None
    end_zones: int | None
    end_age: float | None
    end_xc: float | None
    end_log_l: float | None
    end_log_teff: float | None
    end_log_tc: float | None
    steps: int | None
    retries_total: int | None
    max_retries_per_step: int | None
    retry_rate: float | None
    iterations_total: int | None
    residuals_total: int | None
    jacobians_total: int | None
    wall_s: float | None
    energy_conservative_max_abs: float | None
    energy_error_max_abs: float | None
    energy_remap_max_abs: float | None
    energy_unmeasured_total: int | None
    step_energy_err_max_abs: float | None
    species_remap_dm_max_abs: float | None
    species_remap_dx_max_abs: float | None
    xc_points: dict[str, dict[str, float]]


@dataclasses.dataclass(frozen=True)
class DiffAtXc:
    """Difference ``lhs - rhs`` at one target ``Xc``."""

    xc: float
    dage_pct: float | None
    dlog_l: float | None
    dlog_teff: float | None
    dlog_tc: float | None


@dataclasses.dataclass(frozen=True)
class VariantScore:
    """Self-convergence and cost metrics for one variant (``off``/``on``)."""

    base: RunSummary
    fine: RunSummary | None
    self_conv: list[DiffAtXc]
    max_abs_self_dage_pct: float | None
    max_abs_self_dlog_l: float | None
    max_abs_self_dlog_teff: float | None
    max_abs_self_dlog_tc: float | None


@dataclasses.dataclass(frozen=True)
class CaseScorecard:
    """Complete departure scorecard for one stellar case."""

    case: str
    off_label: str
    on_label: str
    base_label: str
    fine_label: str
    off: VariantScore
    on: VariantScore
    shift_fine: list[DiffAtXc]
    shift_base: list[DiffAtXc]
    cost_ratio_wall_base: float | None
    cost_ratio_iters_base: float | None
    cost_ratio_wall_fine: float | None
    cost_ratio_iters_fine: float | None
    equal_error_note: str


def summarize_run(
    run_dir: pathlib.Path,
    xc_targets: tuple[float, ...] = DEFAULT_XC_TARGETS,
) -> RunSummary:
    """Parse one saved ``star_run`` directory into a :class:`RunSummary`."""
    hist_path = run_dir / "LOGS" / "history.data"
    if not hist_path.is_file():
        hist_path = run_dir / "history.data"
    hist = read_history(hist_path)

    age_col = hist.get("star_age", [])
    nz_col = hist.get("num_zones", [])
    xc_col = hist.get("center_h1", [])
    ll_col = _pick_column(hist, ("log_L",))
    lt_col = _pick_column(hist, ("log_Teff",))
    tc_col = _pick_column(hist, ("log_cntr_T", "log_center_T"))

    rows = len(age_col)
    mean_zones = (sum(nz_col) / len(nz_col)) if nz_col else None
    end_zones = round(nz_col[-1]) if nz_col else None

    steps_path = run_dir / "steps.tsv"
    steps: int | None = None
    retries_total: int | None = None
    max_retries_per_step: int | None = None
    retry_rate: float | None = None
    iterations_total: int | None = None
    residuals_total: int | None = None
    jacobians_total: int | None = None
    wall_s: float | None = None
    step_energy_err_max_abs: float | None = None
    species_remap_dm_max_abs: float | None = None
    species_remap_dx_max_abs: float | None = None

    if steps_path.is_file():
        st = read_tsv(steps_path)
        tries = _int_col(st, "tries")
        if tries:
            retries_list = [max(t - 1, 0) for t in tries]
            steps = len(tries)
            retries_total = sum(retries_list)
            max_retries_per_step = max(retries_list)
            retry_rate = retries_total / steps
        iters = _int_col(st, "iterations")
        if iters:
            iterations_total = sum(iters)
            if steps is None:
                steps = len(iters)
        res = _int_col(st, "residuals")
        if res:
            residuals_total = sum(res)
        jac = _int_col(st, "jacobians")
        if jac:
            jacobians_total = sum(jac)
        walls = _float_col(st, "wall_s")
        finite_walls = [w for w in walls if math.isfinite(w)]
        if finite_walls:
            wall_s = sum(finite_walls)
        step_energy_err_max_abs = _finite_max_abs(
            _float_col(st, "step_energy_err")
        )
        species_remap_dm_max_abs = _finite_max_abs(_float_col(st, "remap_dm"))
        species_remap_dx_max_abs = _finite_max_abs(_float_col(st, "remap_dX"))
    elif hist.get("num_retries"):
        nr = [max(round(v), 0) for v in hist["num_retries"]]
        retries_total = max(nr)
        if rows > 0:
            steps = rows
            retry_rate = retries_total / steps

    energy_path = run_dir / "energy.tsv"
    energy_conservative_max_abs: float | None = None
    energy_error_max_abs: float | None = None
    energy_remap_max_abs: float | None = None
    energy_unmeasured_total: int | None = None
    if energy_path.is_file():
        en = read_tsv(energy_path)
        energy_conservative_max_abs = _finite_max_abs(
            _float_col(en, "conservative_abs")
        )
        energy_error_max_abs = _finite_max_abs(_float_col(en, "error_abs"))
        energy_remap_max_abs = _finite_max_abs(_float_col(en, "remap_abs"))
        unmeas = _int_col(en, "unmeasured")
        if unmeas:
            energy_unmeasured_total = sum(unmeas)

    xc_points: dict[str, dict[str, float]] = {}
    for xc in xc_targets:
        pt = _interp_at_xc(hist, xc)
        if pt is not None:
            xc_points[f"{xc:g}"] = pt

    return RunSummary(
        path=str(run_dir),
        rows=rows,
        mean_zones=mean_zones,
        end_zones=end_zones,
        end_age=age_col[-1] if age_col else None,
        end_xc=xc_col[-1] if xc_col else None,
        end_log_l=ll_col[-1] if ll_col else None,
        end_log_teff=lt_col[-1] if lt_col else None,
        end_log_tc=tc_col[-1] if tc_col else None,
        steps=steps,
        retries_total=retries_total,
        max_retries_per_step=max_retries_per_step,
        retry_rate=retry_rate,
        iterations_total=iterations_total,
        residuals_total=residuals_total,
        jacobians_total=jacobians_total,
        wall_s=wall_s,
        energy_conservative_max_abs=energy_conservative_max_abs,
        energy_error_max_abs=energy_error_max_abs,
        energy_remap_max_abs=energy_remap_max_abs,
        energy_unmeasured_total=energy_unmeasured_total,
        step_energy_err_max_abs=step_energy_err_max_abs,
        species_remap_dm_max_abs=species_remap_dm_max_abs,
        species_remap_dx_max_abs=species_remap_dx_max_abs,
        xc_points=xc_points,
    )


def _diff_runs(
    lhs: RunSummary, rhs: RunSummary, xc_targets: tuple[float, ...]
) -> list[DiffAtXc]:
    out: list[DiffAtXc] = []
    for xc in xc_targets:
        key = f"{xc:g}"
        lp = lhs.xc_points.get(key)
        rp = rhs.xc_points.get(key)
        if lp is None or rp is None:
            continue
        la = lp.get("star_age")
        ra = rp.get("star_age")
        dage_pct = (
            100.0 * (la - ra) / ra
            if la is not None and ra is not None and ra != 0.0
            else None
        )

        def _delta(
            field: str, _lp: dict[str, float] = lp, _rp: dict[str, float] = rp
        ) -> float | None:
            lv = _lp.get(field)
            rv = _rp.get(field)
            return (lv - rv) if lv is not None and rv is not None else None

        out.append(
            DiffAtXc(
                xc=xc,
                dage_pct=dage_pct,
                dlog_l=_delta("log_L"),
                dlog_teff=_delta("log_Teff"),
                dlog_tc=_delta("log_Tc"),
            )
        )
    return out


def _max_abs_attr(diffs: list[DiffAtXc], attr: str) -> float | None:
    vals = [
        abs(v)
        for d in diffs
        if (v := getattr(d, attr)) is not None and math.isfinite(v)
    ]
    return max(vals) if vals else None


def _score_variant(
    base: RunSummary,
    fine: RunSummary | None,
    xc_targets: tuple[float, ...],
) -> VariantScore:
    self_conv = _diff_runs(base, fine, xc_targets) if fine is not None else []
    return VariantScore(
        base=base,
        fine=fine,
        self_conv=self_conv,
        max_abs_self_dage_pct=_max_abs_attr(self_conv, "dage_pct"),
        max_abs_self_dlog_l=_max_abs_attr(self_conv, "dlog_l"),
        max_abs_self_dlog_teff=_max_abs_attr(self_conv, "dlog_teff"),
        max_abs_self_dlog_tc=_max_abs_attr(self_conv, "dlog_tc"),
    )


def _ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0.0 or not math.isfinite(num):
        return None
    return num / den


def _equal_error_note(off: VariantScore, on: VariantScore) -> str:
    oe = off.max_abs_self_dage_pct
    ne = on.max_abs_self_dage_pct
    if oe is None or ne is None:
        return "n/a (missing matched Xc points)"
    hi = max(oe, ne)
    lo = min(oe, ne)
    if lo == 0.0:
        return "not_matched (zero self-error on one side)"
    if hi / lo <= 2.0:
        return f"matched_band (max |dage| ratio {hi / lo:.2f}x <= 2.0x)"
    better = "on" if ne < oe else "off"
    return (
        f"not_matched ({better} has lower self-err: "
        f"off={oe:.4f}% vs on={ne:.4f}%)"
    )


def score_case(
    case: str,
    off_base_dir: pathlib.Path,
    off_fine_dir: pathlib.Path | None,
    on_base_dir: pathlib.Path,
    on_fine_dir: pathlib.Path | None,
    *,
    off_label: str = "off",
    on_label: str = "on",
    base_label: str = "base",
    fine_label: str = "fine",
    xc_targets: tuple[float, ...] = DEFAULT_XC_TARGETS,
) -> CaseScorecard:
    """Build a :class:`CaseScorecard` from saved run directories.

    ``off_fine_dir`` and ``on_fine_dir`` may be ``None`` when a fine-resolution
    run is absent; affected self-convergence fields are reported as ``None``.
    """
    off = _score_variant(
        summarize_run(off_base_dir, xc_targets),
        summarize_run(off_fine_dir, xc_targets)
        if off_fine_dir is not None
        else None,
        xc_targets,
    )
    on = _score_variant(
        summarize_run(on_base_dir, xc_targets),
        summarize_run(on_fine_dir, xc_targets)
        if on_fine_dir is not None
        else None,
        xc_targets,
    )
    off_it_b = (
        float(off.base.iterations_total)
        if off.base.iterations_total is not None
        else None
    )
    on_it_b = (
        float(on.base.iterations_total)
        if on.base.iterations_total is not None
        else None
    )
    off_it_f = (
        float(off.fine.iterations_total)
        if off.fine is not None and off.fine.iterations_total is not None
        else None
    )
    on_it_f = (
        float(on.fine.iterations_total)
        if on.fine is not None and on.fine.iterations_total is not None
        else None
    )
    shift_fine = (
        _diff_runs(on.fine, off.fine, xc_targets)
        if on.fine is not None and off.fine is not None
        else []
    )
    wall_fine = (
        _ratio(on.fine.wall_s, off.fine.wall_s)
        if on.fine is not None and off.fine is not None
        else None
    )
    return CaseScorecard(
        case=case,
        off_label=off_label,
        on_label=on_label,
        base_label=base_label,
        fine_label=fine_label,
        off=off,
        on=on,
        shift_fine=shift_fine,
        shift_base=_diff_runs(on.base, off.base, xc_targets),
        cost_ratio_wall_base=_ratio(on.base.wall_s, off.base.wall_s),
        cost_ratio_iters_base=_ratio(on_it_b, off_it_b),
        cost_ratio_wall_fine=wall_fine,
        cost_ratio_iters_fine=_ratio(on_it_f, off_it_f),
        equal_error_note=_equal_error_note(off, on),
    )


def _fmt_num(val: float | int | None, spec: str) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, int):
        return str(val)
    if not math.isfinite(val):
        return "n/a"
    return format(val, spec)


def format_markdown(cards: list[CaseScorecard]) -> str:
    """Render scorecards as a concise markdown table summary."""
    lines: list[str] = [
        "| case | variant | self max \\|dage\\| (%) | self max \\|dlogL\\| | "
        "self max \\|dlogTeff\\| | self max \\|dlogTc\\| | energy cons max | "
        "energy err max | remap dX max | retries (max/step) | steps | "
        "wall (s) | mean nz |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for card in cards:
        for vlabel, vscore in (
            (card.off_label, card.off),
            (card.on_label, card.on),
        ):
            r = vscore.base
            retries = (
                f"{r.retries_total} ({r.max_retries_per_step})"
                if r.retries_total is not None
                and r.max_retries_per_step is not None
                else _fmt_num(r.retries_total, "d")
            )
            tag = (
                f"`{vlabel}` ({card.base_label}->{card.fine_label})"
                if vscore.fine is not None
                else f"`{vlabel}` ({card.base_label}, no fine)"
            )
            lines.append(
                f"| `{card.case}` | {tag} | "
                f"{_fmt_num(vscore.max_abs_self_dage_pct, '.4f')} | "
                f"{_fmt_num(vscore.max_abs_self_dlog_l, '.5f')} | "
                f"{_fmt_num(vscore.max_abs_self_dlog_teff, '.5f')} | "
                f"{_fmt_num(vscore.max_abs_self_dlog_tc, '.5f')} | "
                f"{_fmt_num(r.energy_conservative_max_abs, '.2e')} | "
                f"{_fmt_num(r.energy_error_max_abs, '.2e')} | "
                f"{_fmt_num(r.species_remap_dx_max_abs, '.2e')} | "
                f"{retries} | "
                f"{_fmt_num(r.steps, 'd')} | "
                f"{_fmt_num(r.wall_s, '.2f')} | "
                f"{_fmt_num(r.mean_zones, '.0f')} |"
            )
    lines.append("")
    lines.append(
        "| case | on-off base max \\|dage\\| (%) | "
        "on-off fine max \\|dage\\| (%) | on-off base max \\|dlogL\\| | "
        "wall ratio (on/off, base) | iter ratio (on/off, base) | "
        "equal-error band |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for card in cards:
        lines.append(
            f"| `{card.case}` | "
            f"{_fmt_num(_max_abs_attr(card.shift_base, 'dage_pct'), '.4f')} | "
            f"{_fmt_num(_max_abs_attr(card.shift_fine, 'dage_pct'), '.4f')} | "
            f"{_fmt_num(_max_abs_attr(card.shift_base, 'dlog_l'), '.5f')} | "
            f"{_fmt_num(card.cost_ratio_wall_base, '.2f')}x | "
            f"{_fmt_num(card.cost_ratio_iters_base, '.2f')}x | "
            f"{card.equal_error_note} |"
        )
    return "\n".join(lines) + "\n"


def format_tsv(cards: list[CaseScorecard]) -> str:
    """Render scorecards as a flat TSV ledger (one row per case/variant)."""
    cols = (
        "case",
        "variant",
        "self_max_dage_pct",
        "self_max_dlog_l",
        "self_max_dlog_teff",
        "self_max_dlog_tc",
        "energy_cons_max_abs",
        "energy_err_max_abs",
        "energy_remap_max_abs",
        "step_energy_err_max_abs",
        "species_remap_dm_max_abs",
        "species_remap_dx_max_abs",
        "steps",
        "retries_total",
        "max_retries_per_step",
        "retry_rate",
        "iterations_total",
        "wall_s",
        "mean_zones",
        "end_zones",
        "shift_fine_max_dage_pct",
        "shift_fine_max_dlog_l",
        "cost_ratio_wall_base",
        "cost_ratio_iters_base",
        "equal_error_note",
    )
    rows = ["\t".join(cols)]
    for card in cards:
        shift_age = _fmt_num(_max_abs_attr(card.shift_fine, "dage_pct"), ".6f")
        shift_ll = _fmt_num(_max_abs_attr(card.shift_fine, "dlog_l"), ".6f")
        for vlabel, vscore in (
            (card.off_label, card.off),
            (card.on_label, card.on),
        ):
            r = vscore.base
            vals = (
                card.case,
                vlabel,
                _fmt_num(vscore.max_abs_self_dage_pct, ".6f"),
                _fmt_num(vscore.max_abs_self_dlog_l, ".6f"),
                _fmt_num(vscore.max_abs_self_dlog_teff, ".6f"),
                _fmt_num(vscore.max_abs_self_dlog_tc, ".6f"),
                _fmt_num(r.energy_conservative_max_abs, ".3e"),
                _fmt_num(r.energy_error_max_abs, ".3e"),
                _fmt_num(r.energy_remap_max_abs, ".3e"),
                _fmt_num(r.step_energy_err_max_abs, ".3e"),
                _fmt_num(r.species_remap_dm_max_abs, ".3e"),
                _fmt_num(r.species_remap_dx_max_abs, ".3e"),
                _fmt_num(r.steps, "d"),
                _fmt_num(r.retries_total, "d"),
                _fmt_num(r.max_retries_per_step, "d"),
                _fmt_num(r.retry_rate, ".4f"),
                _fmt_num(r.iterations_total, "d"),
                _fmt_num(r.wall_s, ".4f"),
                _fmt_num(r.mean_zones, ".2f"),
                _fmt_num(r.end_zones, "d"),
                shift_age,
                shift_ll,
                _fmt_num(card.cost_ratio_wall_base, ".4f"),
                _fmt_num(card.cost_ratio_iters_base, ".4f"),
                card.equal_error_note,
            )
            rows.append("\t".join(vals))
    return "\n".join(rows) + "\n"


def discover_cases(
    root: pathlib.Path,
    off_label: str,
    on_label: str,
    base_label: str,
    fine_label: str,
) -> list[
    tuple[
        str,
        pathlib.Path,
        pathlib.Path | None,
        pathlib.Path,
        pathlib.Path | None,
    ]
]:
    """Find ``{off, on} x {base, fine}`` run sets under ``root``.

    Accepts ``<case>.<off_label>.<base_label>`` or ``<case>.<off_label>`` for
    the baseline run, and leaves missing fine directories as ``None``.
    """
    suffix = f".{on_label}.{base_label}"
    found: list[
        tuple[
            str,
            pathlib.Path,
            pathlib.Path | None,
            pathlib.Path,
            pathlib.Path | None,
        ]
    ] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not entry.name.endswith(suffix):
            continue
        case = entry.name[: -len(suffix)]
        off_base = root / f"{case}.{off_label}.{base_label}"
        if not off_base.is_dir():
            off_base = root / f"{case}.{off_label}"
        if not off_base.is_dir():
            continue
        off_fine_cand = root / f"{case}.{off_label}.{fine_label}"
        on_fine_cand = root / f"{case}.{on_label}.{fine_label}"
        found.append(
            (
                case,
                off_base,
                off_fine_cand if off_fine_cand.is_dir() else None,
                entry,
                on_fine_cand if on_fine_cand.is_dir() else None,
            )
        )
    return found


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, help="Batch run root dir.")
    parser.add_argument(
        "--case", default="case", help="Case name (single mode)."
    )
    parser.add_argument("--off-base", type=pathlib.Path)
    parser.add_argument("--off-fine", type=pathlib.Path)
    parser.add_argument("--on-base", type=pathlib.Path)
    parser.add_argument("--on-fine", type=pathlib.Path)
    parser.add_argument("--off-label", default="off")
    parser.add_argument("--on-label", default="on")
    parser.add_argument("--base-label", default="base")
    parser.add_argument("--fine-label", default="fine")
    parser.add_argument(
        "--xc",
        default="0.5,0.3,0.1,0.01",
        help="Comma-separated center_h1 targets for matched comparisons.",
    )
    parser.add_argument(
        "--format",
        choices=("md", "tsv", "json"),
        default="md",
    )
    parser.add_argument("--output", type=pathlib.Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    xc_targets = tuple(
        float(x.strip()) for x in args.xc.split(",") if x.strip()
    )
    cards: list[CaseScorecard] = []
    if args.root is not None:
        quads = discover_cases(
            args.root,
            args.off_label,
            args.on_label,
            args.base_label,
            args.fine_label,
        )
        if not quads:
            print(
                f"no complete {args.off_label}/{args.on_label} x "
                f"{args.base_label}/{args.fine_label} quads in {args.root}",
                file=sys.stderr,
            )
            return 1
        for case, ob, of, nb, nf in quads:
            cards.append(
                score_case(
                    case,
                    ob,
                    of,
                    nb,
                    nf,
                    off_label=args.off_label,
                    on_label=args.on_label,
                    base_label=args.base_label,
                    fine_label=args.fine_label,
                    xc_targets=xc_targets,
                )
            )
    else:
        if args.off_base is None or args.on_base is None:
            print(
                "specify either --root or at least --off-base and --on-base",
                file=sys.stderr,
            )
            return 2
        cards.append(
            score_case(
                args.case,
                args.off_base,
                args.off_fine,
                args.on_base,
                args.on_fine,
                off_label=args.off_label,
                on_label=args.on_label,
                base_label=args.base_label,
                fine_label=args.fine_label,
                xc_targets=xc_targets,
            )
        )

    if args.format == "md":
        text = format_markdown(cards)
    elif args.format == "tsv":
        text = format_tsv(cards)
    else:
        payload: list[dict[str, Any]] = [dataclasses.asdict(c) for c in cards]
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"

    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
