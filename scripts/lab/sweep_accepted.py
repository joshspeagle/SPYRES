#!/usr/bin/env python3
"""Run accepted star cases in parallel and write a grouped S1 sweep table.

Reads a `spyres-lab scoreboard` JSON report, runs every accepted `star` case
with `case_run` under a per-case wall-time cap and memory-bounded concurrency,
compares each finished or timed-out run against its MESA reference history at
the same physical point, and writes both a TSV ledger and a markdown table
grouped by stop cause.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import json
import math
import os
import pathlib
import re
import signal
import subprocess
import sys
import time
from typing import Any

ACCEPTED_STATES = frozenset(
    {"settings_accepted", "starts_outputs_missing", "start"}
)
GROUP_ORDER: tuple[tuple[str, str], ...] = (
    ("1_reached_termination", "Reached required termination"),
    ("2_max_model_number", "Hit max_steps / max_model_number"),
    ("3_timeout", "Timed out (still advancing)"),
    ("4_mod_species_absent", ".mod species absent from target network"),
    (
        "5_net_change_bucket_nonempty",
        "net_change cannot inject into non-empty Z bucket",
    ),
    (
        "6_network_unsupported",
        "Network species count or reaction kind unsupported",
    ),
    ("7_create_pre_ms_needs_capture", "create_pre_ms needs capture"),
    ("8_other_error", "Other error"),
)
TSV_COLUMNS: tuple[str, ...] = (
    "group",
    "case",
    "start",
    "state",
    "required_termination",
    "how_far",
    "why_stopped",
    "steps_retries",
    "wall_s",
    "diff_same_point",
    "diff_end_vs_end",
)


@dataclasses.dataclass(frozen=True)
class SweepConfig:
    """Configuration for executing an accepted-case sweep.

    Attributes:
        case_run: Path to the `case_run` binary.
        test_suite_dir: Path to MESA's `star/test_suite` directory.
        mesa_dir: Path to `MESA_DIR`.
        data_dir: Path to `SPYRES_DATA_DIR`.
        out_dir: Directory for per-case output subdirectories.
        out_tsv: Path for the summary TSV output.
        mesa_histories_dir: Optional root of MESA reference histories
            (`<root>/<case>/LOGS/history.data`).
        out_md: Optional path for the grouped markdown table.
        timeout_s: Per-case wall-time cap in seconds.
        max_steps: Step limit passed to `case_run`.
        workers: Maximum concurrent worker processes.
        threads_per_worker: Rayon thread cap per worker process.
    """

    case_run: pathlib.Path
    test_suite_dir: pathlib.Path
    mesa_dir: pathlib.Path
    data_dir: pathlib.Path
    out_dir: pathlib.Path
    out_tsv: pathlib.Path
    mesa_histories_dir: pathlib.Path | None = None
    out_md: pathlib.Path | None = None
    timeout_s: float = 90.0
    max_steps: int = 50000
    workers: int = 2
    threads_per_worker: int = 2


@dataclasses.dataclass(frozen=True)
class SweepRecord:
    """Summary row for one swept case.

    Attributes:
        group: Canonical stop-cause group key from `GROUP_ORDER`.
        case: Test-suite case name.
        start: Starting `.mod` filename or start mode label.
        state: Scoreboard acceptance state.
        required_termination: Required termination code from the scoreboard.
        how_far: Compact progress string (models, age, logTc, Xc).
        why_stopped: Stop reason or first error line.
        steps_retries: Formatted `steps (retries)` count.
        wall_s: Wall-clock duration in seconds, formatted to two decimals.
        diff_same_point: Comparison against MESA at a matched point.
        diff_end_vs_end: End-to-end comparison against MESA's final row.
    """

    group: str
    case: str
    start: str
    state: str
    required_termination: str
    how_far: str
    why_stopped: str
    steps_retries: str
    wall_s: str
    diff_same_point: str
    diff_end_vs_end: str

    def as_tsv_row(self) -> str:
        """Format this record as a single tab-separated row."""
        values = [str(getattr(self, col)) for col in TSV_COLUMNS]
        cleaned = [v.replace("\t", " ").replace("\n", " ") for v in values]
        return "\t".join(cleaned)


def parse_fortran_float(text: str) -> float:
    """Parse a float string that may use Fortran `D`/`d` exponents."""
    return float(text.replace("D", "E").replace("d", "e"))


def read_mem_available_gib(
    meminfo_path: pathlib.Path = pathlib.Path("/proc/meminfo"),
) -> float | None:
    """Read `MemAvailable` in GiB from `/proc/meminfo` when present."""
    if not meminfo_path.is_file():
        return None
    for line in meminfo_path.read_text(errors="replace").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return float(parts[1]) / (1024.0 * 1024.0)
    return None


def choose_workers(
    requested: int | None,
    threads_per_worker: int,
    cpu_count: int | None = None,
    mem_available_gib: float | None = None,
    gib_per_worker: float = 2.0,
) -> int:
    """Bound concurrent workers by CPU count and available RAM.

    Args:
        requested: Explicit user worker cap, or `None` to auto-size.
        threads_per_worker: Thread count allocated to each worker process.
        cpu_count: Available logical CPU count (defaults to `os.cpu_count()`).
        mem_available_gib: Free/available RAM in GiB (read from `/proc/meminfo`
            when omitted).
        gib_per_worker: Conservative memory budget per worker in GiB.

    Returns:
        Positive integer worker count.
    """
    cpus = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 1))
    cpu_cap = max(1, cpus // max(1, threads_per_worker))
    mem = (
        read_mem_available_gib()
        if mem_available_gib is None
        else mem_available_gib
    )
    if mem is None:
        mem_cap = cpu_cap
    else:
        # Leave headroom for the OS and concurrent desktop/editor tasks.
        usable = max(gib_per_worker, mem - 2.0)
        mem_cap = max(1, int(usable // gib_per_worker))
    auto_cap = min(cpu_cap, mem_cap)
    if requested is None:
        return auto_cap
    return max(1, min(requested, auto_cap))


def select_accepted_cases(
    scoreboard: dict[str, Any], suite: str = "star"
) -> list[dict[str, Any]]:
    """Return accepted cases for `suite` from a parsed scoreboard JSON object.

    Args:
        scoreboard: Parsed JSON dict emitted by `spyres-lab scoreboard`.
        suite: Suite filter (default `"star"`).

    Returns:
        Sorted list of case entries in `ACCEPTED_STATES`.
    """
    selected = [
        entry
        for entry in scoreboard.get("cases", [])
        if entry.get("suite", "star") == suite
        and entry.get("state") in ACCEPTED_STATES
    ]
    selected.sort(key=lambda entry: str(entry.get("case", "")))
    return selected


def read_mesa_history(path: pathlib.Path) -> list[dict[str, float]]:
    """Parse a MESA `history.data` file into a list of numeric row dicts."""
    if not path.is_file():
        return []
    lines = path.read_text(errors="replace").splitlines()
    if len(lines) < 7:
        return []
    cols = lines[5].split()
    rows: list[dict[str, float]] = []
    for line in lines[6:]:
        parts = line.split()
        if len(parts) < len(cols):
            continue
        row: dict[str, float] = {}
        valid = True
        for name, token in zip(cols, parts, strict=False):
            try:
                row[name] = parse_fortran_float(token)
            except ValueError:
                valid = False
                break
        if valid:
            rows.append(row)
    return rows


def interp_history_row(
    rows: list[dict[str, float]], axis: str, target: float
) -> dict[str, float] | None:
    """Linearly interpolate a history table at the first crossing of `target`.

    Args:
        rows: Ordered history rows from `read_mesa_history`.
        axis: Column name used as interpolation coordinate.
        target: Target coordinate value.

    Returns:
        Interpolated row dict, or `None` if `target` is outside the range.
    """
    points = [
        (row[axis], row)
        for row in rows
        if axis in row and math.isfinite(row[axis])
    ]
    if not points:
        return None
    xs = [pt[0] for pt in points]
    lo, hi = min(xs), max(xs)
    tol = 1e-12 * max(1.0, abs(lo), abs(hi))
    if target < lo - tol or target > hi + tol:
        return None
    for i in range(len(points) - 1):
        x0, r0 = points[i]
        x1, r1 = points[i + 1]
        if (x0 <= target <= x1) or (x1 <= target <= x0):
            if x1 == x0:
                return dict(r0)
            frac = (target - x0) / (x1 - x0)
            return {
                k: r0[k] + frac * (r1[k] - r0[k])
                for k in r0
                if k in r1 and math.isfinite(r0[k]) and math.isfinite(r1[k])
            }
    best_row = min(points, key=lambda pt: abs(pt[0] - target))[1]
    return dict(best_row)


def _format_diffs(spy_row: dict[str, float], mesa_row: dict[str, float]) -> str:
    """Format `SPY - MESA` differences across standard observables."""
    parts: list[str] = []
    specs: tuple[tuple[str, tuple[str, ...], str], ...] = (
        ("dlogL", ("log_L",), "+.4f"),
        ("dlogTeff", ("log_Teff",), "+.4f"),
        ("dlogTc", ("log_cntr_T", "log_center_T"), "+.4f"),
        ("dXc", ("center_h1",), "+.4f"),
        ("dM", ("star_mass",), "+.4g"),
    )
    for label, keys, fmt in specs:
        sv = next(
            (spy_row[k] for k in keys if k in spy_row),
            None,
        )
        mv = next(
            (mesa_row[k] for k in keys if k in mesa_row),
            None,
        )
        if sv is not None and mv is not None:
            parts.append(f"{label}={sv - mv:{fmt}}")
    return " ".join(parts)


def classify_outcome(
    run_txt: str,
    stderr_text: str,
    timed_out: bool,
    timeout_s: float,
    exit_code: int | None,
) -> tuple[str, str]:
    """Classify a single case run into one of the canonical S1 stop groups.

    Args:
        run_txt: Contents of `run.txt` when the run completed normally.
        stderr_text: Captured stderr text.
        timed_out: Whether the subprocess hit its wall-time cap.
        timeout_s: Configured timeout in seconds.
        exit_code: Subprocess exit status, or `None` on timeout.

    Returns:
        `(group_key, reason_summary)` tuple.
    """
    err_lines = [ln.strip() for ln in stderr_text.splitlines() if ln.strip()]
    if run_txt:
        match = re.search(r"(?m)^mode [^;]+; stop: (.+)$", run_txt)
        stop = match.group(1).strip() if match else "exit_0"
        if stop.startswith("max_steps"):
            return "2_max_model_number", stop
        return "1_reached_termination", stop
    if timed_out:
        return (
            "3_timeout",
            f"timeout {timeout_s:g}s ({len(err_lines)} steps written)",
        )
    err = err_lines[0] if err_lines else f"exit_{exit_code}"
    if "is absent from target network" in err:
        return "4_mod_species_absent", re.sub(r"^Error:\s*", "", err)
    if "cannot inject solar abundance" in err:
        return "5_net_change_bucket_nonempty", re.sub(r"^Error:\s*", "", err)
    if (
        "composition solve is compiled for" in err
        or "paired reaclib kind" in err
    ):
        return "6_network_unsupported", re.sub(r"^Error:\s*", "", err)
    if "create_pre_main_sequence_model" in err:
        return "7_create_pre_ms_needs_capture", re.sub(r"^Error:\s*", "", err)
    return "8_other_error", re.sub(r"^Error:\s*", "", err)


def _find_load_model(case_dir: pathlib.Path, header_name: str) -> str | None:
    """Scan header and included inlists for `load_model_filename`."""
    seen: set[pathlib.Path] = set()

    def scan(path: pathlib.Path) -> str | None:
        if not path.is_file() or path in seen:
            return None
        seen.add(path)
        text = path.read_text(errors="replace")
        found = re.search(
            r"""(?i)load_model_filename\s*=\s*['"]([^'"]+)['"]""",
            text,
        )
        if found:
            return found.group(1)
        includes = re.findall(
            r"""(?i)extra_\w+_inlist_name\s*\(\d+\)\s*=\s*['"]([^'"]+)['"]""",
            text,
        )
        for inc in includes:
            nested = scan(case_dir / inc)
            if nested:
                return nested
        return None

    return scan(case_dir / header_name)


def _summarize_completed(
    run_txt: str,
    hist: list[dict[str, float]],
    ref: list[dict[str, float]],
) -> tuple[str, str, str, str]:
    """Extract progress, work counts, and MESA diffs for a finished run."""
    work_match = re.search(
        r"(?m)^steps (\d+) tries (\d+) iterations (\d+)", run_txt
    )
    if work_match:
        steps = int(work_match.group(1))
        tries = int(work_match.group(2))
        steps_retries = f"{steps} ({max(0, tries - steps)})"
    else:
        steps_retries = "-"

    if not hist:
        return "no_history", steps_retries, "-", "-"
    r0, sr = hist[0], hist[-1]
    tc = sr.get("log_cntr_T", sr.get("log_center_T", float("nan")))
    xc = sr.get("center_h1", float("nan"))
    how_far = (
        f"m={int(r0['model_number'])}->{int(sr['model_number'])}, "
        f"age={sr['star_age']:.4g}yr, logTc={tc:.3f}, Xc={xc:.4g}"
    )
    if not ref:
        return how_far, steps_retries, "no_mesa_history", "-"
    mr_end = ref[-1]
    mr_age = interp_history_row(ref, "star_age", sr["star_age"])
    if mr_age is not None:
        diff_same = "@SPY_age " + _format_diffs(sr, mr_age)
    else:
        sr_at_m = interp_history_row(hist, "star_age", mr_end["star_age"])
        if sr_at_m is not None:
            diff_same = "@MESA_age " + _format_diffs(sr_at_m, mr_end)
        else:
            diff_same = "no_age_overlap"
    if mr_end["star_age"] != 0.0:
        dage_pct = (
            (sr["star_age"] - mr_end["star_age"]) / mr_end["star_age"] * 100.0
        )
        diff_end = f"{_format_diffs(sr, mr_end)} dage={dage_pct:+.2f}%"
    else:
        diff_end = _format_diffs(sr, mr_end)
    return how_far, steps_retries, diff_same, diff_end


def _summarize_timeout(
    stderr_text: str, ref: list[dict[str, float]]
) -> tuple[str, str, str, str]:
    """Extract progress and model-matched MESA diffs from stderr progress."""
    lines = [ln.strip() for ln in stderr_text.splitlines() if ln.strip()]
    count = len(lines)
    steps_retries = f"{count} (timeout)"
    if not lines:
        return "no_step", steps_retries, "-", "-"
    m0 = re.search(r"model\s+(\d+)", lines[0])
    ml = re.search(
        r"model\s+(\d+)\s+dt\s+([\d.eE+-]+)\s+yr\s+log_L\s+([\d.eE+-]+)"
        r"\s+log_Teff\s+([\d.eE+-]+)\s+Xc\s+([\d.eE+-]+)",
        lines[-1],
    )
    if not (m0 and ml):
        return f"{count} steps", steps_retries, "-", "-"
    im0, iml = int(m0.group(1)), int(ml.group(1))
    dt_yr = float(ml.group(2))
    log_l = float(ml.group(3))
    log_teff = float(ml.group(4))
    xc = float(ml.group(5))
    how_far = f"m={im0}->{iml}, dt={dt_yr:.3e}yr, logL={log_l:.3f}, Xc={xc:.3g}"
    if not ref:
        return how_far, steps_retries, "no_mesa_history", "-"
    rm = interp_history_row(ref, "model_number", float(iml))
    if rm is None:
        return how_far, steps_retries, "no_mod_overlap", "-"
    spy_row = {"log_L": log_l, "log_Teff": log_teff, "center_h1": xc}
    return how_far, steps_retries, f"@m={iml} {_format_diffs(spy_row, rm)}", "-"


def run_single_case(entry: dict[str, Any], cfg: SweepConfig) -> SweepRecord:
    """Execute one accepted star case and return its summary record."""
    case = str(entry["case"])
    header = str(entry["header"])
    state = str(entry.get("state", ""))
    req = str(entry.get("required_termination", ""))
    case_out = cfg.out_dir / case
    case_out.mkdir(parents=True, exist_ok=True)
    header_path = cfg.test_suite_dir / case / header

    env = os.environ.copy()
    for key in list(env):
        if key.startswith("STAR_"):
            del env[key]
    env["MESA_DIR"] = str(cfg.mesa_dir)
    env["SPYRES_DATA_DIR"] = str(cfg.data_dir)
    env["STAR_INLISTS"] = str(header_path)
    env["RAYON_NUM_THREADS"] = str(cfg.threads_per_worker)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    cmd = [
        str(cfg.case_run),
        "-",
        str(case_out),
        "control",
        str(cfg.max_steps),
    ]
    t0 = time.monotonic()
    timed_out = False
    exit_code: int | None = None
    stdout_text = ""
    stderr_text = ""

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        stdout_text, stderr_text = proc.communicate(timeout=cfg.timeout_s)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            stdout_text, stderr_text = proc.communicate(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                stdout_text, stderr_text = proc.communicate(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
    wall_s = time.monotonic() - t0

    (case_out / "stdout.txt").write_text(stdout_text or "")
    (case_out / "stderr.txt").write_text(stderr_text or "")

    run_txt_path = case_out / "run.txt"
    run_txt = (
        run_txt_path.read_text(errors="replace")
        if run_txt_path.is_file()
        else ""
    )
    group, why = classify_outcome(
        run_txt, stderr_text or "", timed_out, cfg.timeout_s, exit_code
    )

    ref: list[dict[str, float]] = []
    if cfg.mesa_histories_dir is not None:
        ref_path = cfg.mesa_histories_dir / case / "LOGS" / "history.data"
        ref = read_mesa_history(ref_path)

    mod_match = re.search(r"(?m)^\s*start_path = .+/([^/\s]+)$", run_txt)
    if mod_match:
        start = mod_match.group(1)
    else:
        found_mod = _find_load_model(cfg.test_suite_dir / case, header)
        start = found_mod if found_mod else "create_pre_ms"

    if run_txt:
        hist = read_mesa_history(case_out / "LOGS" / "history.data")
        how_far, steps_retries, diff_same, diff_end = _summarize_completed(
            run_txt, hist, ref
        )
    elif timed_out:
        how_far, steps_retries, diff_same, diff_end = _summarize_timeout(
            stderr_text or "", ref
        )
    else:
        how_far, steps_retries, diff_same, diff_end = (
            "no_step",
            "0 (0)",
            "-",
            "-",
        )

    return SweepRecord(
        group=group,
        case=case,
        start=start,
        state=state,
        required_termination=req,
        how_far=how_far,
        why_stopped=why,
        steps_retries=steps_retries,
        wall_s=f"{wall_s:.2f}",
        diff_same_point=diff_same,
        diff_end_vs_end=diff_end,
    )


def write_tsv(records: list[SweepRecord], path: pathlib.Path) -> None:
    """Write sorted sweep records to a tab-separated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(TSV_COLUMNS)]
    lines.extend(rec.as_tsv_row() for rec in records)
    path.write_text("\n".join(lines) + "\n")


def render_grouped_markdown(records: list[SweepRecord]) -> str:
    """Render sweep records as a grouped markdown summary table."""
    counts = collections.Counter(rec.group for rec in records)
    by_group: dict[str, list[SweepRecord]] = collections.defaultdict(list)
    for rec in records:
        by_group[rec.group].append(rec)

    lines = [
        f"Total accepted cases swept: {len(records)}",
        "",
        "| Case | Start | How far | Why it stopped | Steps (retries)"
        " | Wall (s) | Diff vs MESA @ same point |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for key, title in GROUP_ORDER:
        items = sorted(by_group.get(key, []), key=lambda r: r.case)
        if not items:
            continue
        lines.append(f"| **{title} ({counts[key]})** | | | | | | |")
        for rec in items:
            why_short = rec.why_stopped.replace("|", "\\|")
            diff_text = rec.diff_same_point
            if rec.diff_end_vs_end not in ("-", ""):
                diff_text = f"{diff_text} (end: {rec.diff_end_vs_end})"
            lines.append(
                f"| `{rec.case}` | `{rec.start}` | {rec.how_far} "
                f"| {why_short} | {rec.steps_retries} | {rec.wall_s} "
                f"| {diff_text} |"
            )
    return "\n".join(lines) + "\n"


def run_sweep(
    scoreboard: dict[str, Any], cfg: SweepConfig
) -> list[SweepRecord]:
    """Run all accepted star cases in `scoreboard` and emit outputs."""
    cases = select_accepted_cases(scoreboard)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    records: list[SweepRecord] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, cfg.workers)
    ) as pool:
        futs = [pool.submit(run_single_case, entry, cfg) for entry in cases]
        for fut in concurrent.futures.as_completed(futs):
            records.append(fut.result())

    rank = {key: i for i, (key, _) in enumerate(GROUP_ORDER)}
    records.sort(key=lambda r: (rank.get(r.group, len(rank)), r.case))
    write_tsv(records, cfg.out_tsv)
    if cfg.out_md is not None:
        cfg.out_md.parent.mkdir(parents=True, exist_ok=True)
        cfg.out_md.write_text(render_grouped_markdown(records))
    return records


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for `sweep_accepted.py`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scoreboard",
        type=pathlib.Path,
        required=True,
        help="Path to JSON output from `spyres-lab scoreboard`.",
    )
    parser.add_argument(
        "--case-run",
        type=pathlib.Path,
        required=True,
        help="Path to the `case_run` executable.",
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        required=True,
        help="Path to `MESA_DIR`.",
    )
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        required=True,
        help="Path to `SPYRES_DATA_DIR`.",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        required=True,
        help="Directory for per-case output folders.",
    )
    parser.add_argument(
        "--out-tsv",
        type=pathlib.Path,
        required=True,
        help="Path for the summary TSV file.",
    )
    parser.add_argument(
        "--out-md",
        type=pathlib.Path,
        default=None,
        help="Optional path for the grouped markdown table.",
    )
    parser.add_argument(
        "--mesa-histories",
        type=pathlib.Path,
        default=None,
        help="Optional root containing `<case>/LOGS/history.data`.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=90.0,
        help="Per-case wall-time limit in seconds.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50000,
        help="Maximum step count passed to `case_run`.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker process cap (auto-sized by CPU/RAM when omitted).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="Rayon thread cap per worker.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for running an accepted-case sweep."""
    args = build_parser().parse_args(argv)
    scoreboard = json.loads(args.scoreboard.read_text())
    workers = choose_workers(args.workers, args.threads)
    cfg = SweepConfig(
        case_run=args.case_run,
        test_suite_dir=args.mesa_dir / "star" / "test_suite",
        mesa_dir=args.mesa_dir,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        out_tsv=args.out_tsv,
        mesa_histories_dir=args.mesa_histories,
        out_md=args.out_md,
        timeout_s=args.timeout,
        max_steps=args.max_steps,
        workers=workers,
        threads_per_worker=args.threads,
    )
    records = run_sweep(scoreboard, cfg)
    sys.stdout.write(render_grouped_markdown(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
