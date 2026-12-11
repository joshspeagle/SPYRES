# SPDX-License-Identifier: GPL-3.0-or-later
"""CLI parser, stepdump selectors, and entry point for ``spyres trace``."""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

from spyres import _dispatch
from spyres.schema import namelist as _namelist
from spyres.testing.compare import stepdump_compare
from spyres.testing.harness import (
    _reference_paths,
    _step_gate,
    case_manifest,
    harness_runner,
    report_inventory,
    runner_paths,
)
from spyres.testing.harness.cli import common as _cli_common


def _build_trace_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spyres trace",
        description=(
            "Run one upstream star, binary, or astero test-suite case and "
            "stream incremental MESA history logs."
        ),
        epilog=(
            "spyres trace bisect <suite>/<case> --work-dir DIR finds the "
            "first model whose step dump differs from MESA's, below the "
            "harness's first diverging history row (see 'spyres trace "
            "bisect --help')."
        ),
    )
    parser.add_argument(
        "suite",
        choices=case_manifest.VALID_SUITES,
        help="Upstream test suite ('star', 'binary', or 'astero').",
    )
    parser.add_argument(
        "case",
        help="Case name under $MESA_DIR/<suite>/test_suite or directory path.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help=(
            "Output directory (writes LOGS/history.data or "
            "binary_history.data) or explicit output file when "
            "--explicit-file is passed."
        ),
    )
    parser.add_argument(
        "--explicit-file",
        action="store_true",
        help="Write history directly to --out instead of a LOGS/ directory.",
    )
    parser.add_argument(
        "--mesa-dir",
        default=None,
        help="Optional override for $MESA_DIR test-suite root.",
    )
    parser.add_argument(
        "--max-steps",
        type=_cli_common._non_negative_int,
        default=None,
        help="Optional per-stage step cap (smoke mode only).",
    )
    parser.add_argument(
        "--full-stages",
        action="store_true",
        help="Execute optional early ./rn stages instead of skipping them.",
    )
    parser.add_argument(
        "--respect-intervals",
        action="store_true",
        help="Honor inlist history_interval instead of recording every step.",
    )
    parser.add_argument(
        "--write-profiles",
        action="store_true",
        help="Enable radial profileN.data output when targeting a directory.",
    )
    parser.add_argument(
        "--numerics-mode",
        choices=_dispatch.VALID_NUMERICS_MODES,
        default=None,
        help="Arithmetic mode ('strict' default, or 'fast'; #165).",
    )
    parser.add_argument(
        "--rates-cache",
        choices=("warm", "cold"),
        default="warm",
        help=(
            "Rate-table cache state to run from (#1656): 'warm' (default) "
            "uses the cache SPYRES fills itself, pre-warmed with the case's "
            "nets; 'cold' starts from an empty cache."
        ),
    )
    parser.add_argument(
        "--allow-unsupported-controls",
        action="store_true",
        help=(
            "Opt out of strict inlist validation for unread, unused, or "
            "unimplemented upstream controls (#147)."
        ),
    )
    parser.add_argument(
        "--extras-factory",
        default=None,
        help=(
            "'module:callable' returning case extras handlers; defaults "
            "to the case manifest's extras_factory, as the harness uses."
        ),
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=None,
        help="Optional wall-clock timeout in seconds.",
    )
    parser.add_argument(
        "--max-rss-gb",
        type=float,
        default=None,
        help="Optional resident-memory ceiling in GB.",
    )
    parser.add_argument(
        "--case-rss-ceilings",
        action="store_true",
        help=(
            "Raise --max-rss-gb to the case's manifest max_rss_gb when that "
            "is higher (for hosts with the memory, such as CI runners)."
        ),
    )
    parser.add_argument(
        "--compare",
        default=None,
        metavar="MESA_STEPDUMP",
        help=(
            "MESA 26.4.1 step dump (benchmarks/fortran_mesa/stepdumps) to "
            "compare with: runs the case with SPYRES's step dump on for "
            "the same number of models and reports the first record that "
            "differs (#372). Exit status: 0 when the records are "
            "bit-identical, 2 when they differ, 1 when the run fails."
        ),
    )
    parser.add_argument(
        "--stage",
        type=_cli_common._positive_int,
        default=None,
        metavar="S",
        help=(
            "With --compare: dump only the S-th stage of a multi-inlist case "
            "that reaches the solver (1-based; one MESA process per ./rn "
            "stage). Earlier stages run without dumping and the run stops "
            "after the window. Default: the stage recorded in the MESA "
            "dump's header; for a star window at the start of the run "
            "without one, the first stage whose dump section holds "
            "records; else every stage."
        ),
    )
    parser.add_argument(
        "--occurrence",
        type=_cli_common._positive_int,
        default=None,
        metavar="K",
        help=(
            "With --compare: the window opens at the K-th crossing of the "
            "dump's first model, a rise of the model number to it or a "
            "restart (a relax phase restarts the numbering) that lands at "
            "or above it. Default: the occurrence in the MESA dump's "
            "header, else 1."
        ),
    )
    parser.add_argument(
        "--ignore",
        nargs="*",
        default=[],
        metavar="NAME",
        help=(
            "With --compare: record types (EQU, DM, TRY, ...), column names "
            "(h1, lnd, ...) or 'xa' (every species column) left out, so a "
            "known difference does not hide the next one."
        ),
    )
    return parser


def _stepdump_window(mesa_dump: pathlib.Path) -> tuple[int, int | None]:
    """Returns the models per star and the first model number of a MESA dump.

    The first model number is ``None`` when the dump starts at the first
    model of the run.
    """
    steps: int | None = None
    first: int | None = None
    with mesa_dump.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            key, _, val = line[1:].partition(":")
            if key.strip() == "steps_per_star":
                steps = int(val)
            elif key.strip() == "first_model" and val.strip().isdigit():
                first = int(val)
    if steps is None:
        raise ValueError(f"{mesa_dump}: no steps_per_star header line")
    return steps, first


def _stepdump_selectors(
    mesa_dump: pathlib.Path,
    stage: int | None,
    occurrence: int | None,
) -> tuple[int | None, int]:
    """Returns the stage and occurrence of the window to dump.

    Args:
        mesa_dump: MESA dump whose ``# stage:`` and ``# occurrence:`` header
            lines (``all`` and ``1`` when absent) give the defaults.
        stage: Explicit ``--stage`` or ``None``.
        occurrence: Explicit ``--occurrence`` or ``None``.

    Returns:
        ``(stage, occurrence)``; ``stage`` is ``None`` for every stage.
    """
    head: dict[str, str] = {}
    with mesa_dump.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            key, _, val = line[1:].partition(":")
            head[key.strip()] = val.strip()
    if stage is None and head.get("stage", "all").isdigit():
        stage = int(head["stage"])
    if occurrence is None:
        occ = head.get("occurrence", "1")
        occurrence = int(occ) if occ.isdigit() and int(occ) > 0 else 1
    return stage, occurrence


_RECORD_TAGS = frozenset(
    {
        "NAMES",
        "EQNAMES",
        *stepdump_compare.SOLVER_TAGS,
        *stepdump_compare.ZONE_TAGS,
    }
)


_MAX_EXPECTED_STARS = 16


def _binary_evolves_both_stars(case_dir: pathlib.Path) -> bool:
    """Return whether ``&binary_job`` sets ``evolve_both_stars = .true.``."""
    entry = case_dir / "inlist"
    if not entry.is_file():
        entry = case_dir / "inlist_project"
    if not entry.is_file():
        raise FileNotFoundError(
            f"{case_dir}: missing binary inlist or inlist_project"
        )
    evolve_both = False
    seen: set[pathlib.Path] = set()

    def scan(path: pathlib.Path) -> None:
        nonlocal evolve_both
        resolved = path.resolve()
        if resolved in seen:
            return
        seen.add(resolved)
        if not path.is_file():
            raise FileNotFoundError(
                f"{path}: missing included binary_job inlist"
            )
        read_flags: dict[int, bool] = {}
        extra_names: dict[int, str] = {}
        for block in _namelist.parse_namelist_file(path):
            if block.name.lower() != "binary_job":
                continue
            for item in block.assignments:
                low = item.name.lower()
                if (
                    low == "evolve_both_stars"
                    and item.subscript is None
                    and isinstance(item.value, bool)
                ):
                    evolve_both = item.value
                elif (
                    low == "read_extra_binary_job_inlist"
                    and item.subscript is not None
                    and item.subscript.isdigit()
                    and isinstance(item.value, bool)
                ):
                    read_flags[int(item.subscript)] = item.value
                elif (
                    low == "extra_binary_job_inlist_name"
                    and item.subscript is not None
                    and item.subscript.isdigit()
                    and isinstance(item.value, str)
                ):
                    extra_names[int(item.subscript)] = item.value
        for idx in sorted(read_flags):
            target = extra_names.get(idx, "").strip()
            if read_flags[idx] and target:
                scan(case_dir / target)

    scan(entry)
    return evolve_both


def _multi_stars_count(case_dir: pathlib.Path) -> int:
    """Return ``num_stars`` from ``&multi_stars_job`` in a star case."""
    ms_path = case_dir / "inlist_multi_stars_job"
    num_stars: int | None = None
    for block in _namelist.parse_namelist_file(ms_path):
        if block.name.lower() != "multi_stars_job":
            continue
        for item in block.assignments:
            if item.name.lower() == "num_stars" and item.subscript is None:
                if (
                    not isinstance(item.value, int)
                    or isinstance(item.value, bool)
                    or item.value < 1
                    or item.value > _MAX_EXPECTED_STARS
                ):
                    raise ValueError(
                        f"{ms_path}: invalid num_stars={item.value!r} "
                        f"(expected 1..{_MAX_EXPECTED_STARS})"
                    )
                num_stars = item.value
    if num_stars is None:
        raise ValueError(f"{ms_path}: missing num_stars in &multi_stars_job")
    return num_stars


def _expected_stars_for_case(case_dir: pathlib.Path, suite: str) -> int:
    """Infer expected star count from ``case_dir`` inlists for ``suite``."""
    if not case_dir.is_dir():
        raise FileNotFoundError(f"{case_dir}: case directory does not exist")
    if suite == "binary":
        return 2 if _binary_evolves_both_stars(case_dir) else 1
    if suite == "star":
        ms_path = case_dir / "inlist_multi_stars_job"
        if ms_path.is_file() and not (case_dir / "inlist").is_file():
            return _multi_stars_count(case_dir)
        if not any(p.is_file() for p in case_dir.glob("inlist*")):
            raise FileNotFoundError(f"{case_dir}: missing inlist files")
        return 1
    if suite == "astero":
        if not any(p.is_file() for p in case_dir.glob("inlist*")):
            raise FileNotFoundError(f"{case_dir}: missing inlist files")
        return 1
    raise ValueError(f"unknown suite {suite!r} for {case_dir}")


def _dump_max_star_id(mesa_dump: pathlib.Path) -> int:
    """Return the highest star ID in the first active ``RUN`` section."""
    seen_records = False
    max_star = 1
    with mesa_dump.open(encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split(maxsplit=2)
            tag = parts[0]
            if tag == "RUN":
                if seen_records:
                    break
                continue
            if tag in _RECORD_TAGS and len(parts) >= 2 and parts[1].isdigit():
                seen_records = True
                max_star = max(max_star, int(parts[1]))
    return max_star


def _first_recorded_stage(mesa_dump: pathlib.Path) -> int:
    """Return the 1-based ``RUN`` section of the dump's first records.

    Each ``./rn`` stage that reaches the solver is one MESA process, and
    each process writes a ``RUN`` record when it opens the dump. Without a
    ``# stage:`` header the window lies in the first section that holds
    records; a dump with no records gives stage 1.
    """
    stage = 0
    with mesa_dump.open(encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split(maxsplit=2)
            if parts[0] == "RUN":
                stage += 1
            elif parts[0] in _RECORD_TAGS and len(parts) >= 2:
                return max(stage, 1)
    return 1


def _stepdump_expected_stars(
    mesa_dump: pathlib.Path,
    suite: str = "",
    case_dir: pathlib.Path | None = None,
) -> int:
    """Return expected star count for ``--compare``.

    Validates ``# expected_stars:`` when present and checks it against
    ``case_dir`` inlists. Falls back to the star IDs in the first active
    ``RUN`` section plus case inlists only when ``# expected_stars:`` is absent
    (legacy v2 dumps).
    """
    header_stars: int | None = None
    with mesa_dump.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            key, _, val = line[1:].partition(":")
            if key.strip() == "expected_stars":
                raw = val.strip()
                if not raw or not raw.isascii() or not raw.isdigit():
                    raise ValueError(
                        f"{mesa_dump}: invalid expected_stars header {raw!r}"
                    )
                parsed = int(raw)
                if parsed < 1 or parsed > _MAX_EXPECTED_STARS:
                    raise ValueError(
                        f"{mesa_dump}: expected_stars header {parsed} outside "
                        f"1..{_MAX_EXPECTED_STARS}"
                    )
                if header_stars is not None and header_stars != parsed:
                    raise ValueError(
                        f"{mesa_dump}: conflicting expected_stars headers "
                        f"({header_stars} vs {parsed})"
                    )
                header_stars = parsed
    inlist_stars = (
        _expected_stars_for_case(case_dir, suite)
        if case_dir is not None
        else None
    )
    if header_stars is not None:
        if inlist_stars is not None and header_stars != inlist_stars:
            raise ValueError(
                f"{mesa_dump}: expected_stars header ({header_stars}) "
                f"disagrees with {suite} case inlists ({inlist_stars}) in "
                f"{case_dir}"
            )
        return header_stars
    stars = _dump_max_star_id(mesa_dump)
    if inlist_stars is not None:
        stars = max(stars, inlist_stars)
    return stars


def trace_main(argv: list[str] | None = None) -> int:
    """Execute ``spyres trace star|binary|astero <case>``.

    Args:
        argv: CLI arguments following ``spyres trace``.

    Returns:
        Exit status (``0`` on success, ``1`` on run failure/timeout/OOM; with
        ``--compare``, ``2`` when the step dumps differ). ``bisect`` as the
        first argument runs :func:`spyres.testing.harness.trace_bisect.main`.
    """
    cli_args = list(sys.argv[1:] if argv is None else argv)
    if cli_args and cli_args[0] == "_worker":
        return _cli_common._run_worker(cli_args[1:])
    if cli_args and cli_args[0] == "bisect":
        from spyres.testing.harness import trace_bisect

        return trace_bisect.main(cli_args[1:])

    parser = _build_trace_parser()
    ns = parser.parse_args(cli_args)
    if ns.compare is None and (ns.stage or ns.occurrence):
        parser.error("--stage and --occurrence need --compare")
    eff_mode = runner_paths.resolve_effective_numerics_mode(ns.numerics_mode)
    case_dir = runner_paths.resolve_case_dir(
        ns.suite, ns.case, mesa_dir=ns.mesa_dir
    )
    flex_dump: pathlib.Path | None = None
    if ns.compare is not None:
        mesa_dump = pathlib.Path(ns.compare)
        steps, first = _stepdump_window(mesa_dump)
        flex_dump = pathlib.Path(ns.out) / "spyres.stepdump"
        flex_dump.parent.mkdir(parents=True, exist_ok=True)
        flex_dump.unlink(missing_ok=True)
        os.environ["SPYRES_STEPDUMP"] = str(flex_dump)
        os.environ["SPYRES_STEPDUMP_STEPS"] = str(steps)
        os.environ["SPYRES_STEPDUMP_NSTARS"] = str(
            _stepdump_expected_stars(mesa_dump, ns.suite, case_dir)
        )
        if first is not None:
            os.environ["SPYRES_STEPDUMP_FIRST"] = str(first)
        else:
            os.environ.pop("SPYRES_STEPDUMP_FIRST", None)
        stage, occurrence = _stepdump_selectors(
            mesa_dump, ns.stage, ns.occurrence
        )
        if first is None and stage is None:
            if ns.suite == "star":
                # A window at the start of the run lies in the first stage
                # whose MESA process wrote records. Selecting that stage
                # stops the run after its window while the earlier stages
                # run to their own end; a cap of the window length would
                # apply to every stage and start the later ones from
                # unrepresentative models.
                stage = _first_recorded_stage(mesa_dump)
            elif ns.max_steps is None:
                # The binary and astero runners mark no stage boundaries and
                # do not stop after a window, so the cap bounds the run.
                ns.max_steps = steps
        os.environ["SPYRES_STEPDUMP_OCCURRENCE"] = str(occurrence)
        if stage is None:
            os.environ.pop("SPYRES_STEPDUMP_STAGE", None)
        else:
            os.environ["SPYRES_STEPDUMP_STAGE"] = str(stage)
    # Without --extras-factory, run the case with its manifest extras, as the
    # harness does, so a traced run matches the campaign run of the case.
    # Under --case-rss-ceilings its memory ceiling is raised to the
    # manifest's max_rss_gb the same way.
    entry = case_manifest.load_case_manifest().by_key().get((ns.suite, ns.case))
    extras_factory = ns.extras_factory
    if extras_factory is None and entry is not None and entry.extras_factory:
        extras_factory = entry.extras_factory
    max_rss_gb = (
        ns.max_rss_gb
        if entry is None
        else _cli_common._report_raised_ceiling(ns, entry)
    )
    outcome = harness_runner.run_traced_case(
        ns.suite,
        case_dir,
        pathlib.Path(ns.out),
        max_steps=ns.max_steps,
        skip_optional=not ns.full_stages,
        respect_intervals=ns.respect_intervals,
        write_profiles=ns.write_profiles,
        is_logs_dir=not ns.explicit_file,
        numerics_mode=eff_mode,
        allow_unsupported_controls=bool(ns.allow_unsupported_controls),
        extras_factory=extras_factory,
        timeout_sec=ns.timeout_sec,
        max_rss_gb=max_rss_gb,
        rates_cache=ns.rates_cache,
    )
    print(f"rates cache: {outcome.rates_cache_state}", file=sys.stderr)
    mesa_total_steps: int | None = None
    mesa_total_retries: int | None = None
    if (
        entry is not None
        and ns.max_steps is None
        and _step_gate.has_history_reference(entry)
    ):
        try:
            mesa_total_steps, mesa_total_retries = (
                _reference_paths.extract_reference_total_counts(entry)
            )
        except (FileNotFoundError, OSError, ValueError):
            pass
    print(
        report_inventory.format_trace_summary_line(
            suite=outcome.suite,
            case=outcome.case,
            status=outcome.status,
            termination_code=outcome.termination_code,
            steps=outcome.steps,
            retries=outcome.retries,
            wall_time_sec=outcome.wall_time_sec,
            peak_rss_gb=outcome.peak_rss_gb,
            history_path=outcome.history_path,
            mesa_total_steps=mesa_total_steps,
            mesa_total_retries=mesa_total_retries,
        )
    )
    if outcome.error_message and outcome.status != "ok":
        print(f"error: {outcome.error_message}", file=sys.stderr)
    if flex_dump is not None:
        if not flex_dump.exists():
            print("error: SPYRES wrote no step dump", file=sys.stderr)
            return 1
        report, div = stepdump_compare.compare_files(
            pathlib.Path(ns.compare), flex_dump, frozenset(ns.ignore)
        )
        print(report, end="")
        if outcome.status != "ok":
            return 1
        return 0 if div is None else 2
    return 0 if outcome.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(trace_main())
