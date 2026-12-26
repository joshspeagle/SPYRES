# SPDX-License-Identifier: GPL-3.0-or-later
"""CLI parser, stepdump selectors, and entry point for ``spyres trace``."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from typing import TYPE_CHECKING

from spyres import _dispatch
from spyres._restart import resolve_restart_photo
from spyres.schema import namelist as _namelist
from spyres.testing.compare import stepdump_compare
from spyres.testing.harness import _trace_types, harness_runner, runner_paths

if TYPE_CHECKING:
    from spyres.testing.harness import case_manifest


def _positive_int(raw: str) -> int:
    val = int(raw)
    if val < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {val}")
    return val


def _non_negative_int(raw: str) -> int:
    val = int(raw)
    if val < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {val}")
    return val


def _run_worker(argv: list[str]) -> int:
    """Internal subprocess entry point used by ``run_traced_case`` guards."""
    parser = argparse.ArgumentParser(prog="spyres-trace-worker")
    parser.add_argument("suite", choices=_trace_types.VALID_SUITES)
    parser.add_argument("case_dir")
    parser.add_argument("out_target")
    parser.add_argument("meta_json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--is-logs-dir", action="store_true")
    mode.add_argument("--explicit-file", action="store_true")
    parser.add_argument("--max-steps", type=_non_negative_int, default=None)
    parser.add_argument("--full-stages", action="store_true")
    parser.add_argument("--stage-inlist", default=None)
    parser.add_argument("--respect-intervals", action="store_true")
    parser.add_argument("--write-profiles", action="store_true")
    parser.add_argument("--keep-artifacts", action="store_true")
    parser.add_argument(
        "--numerics-mode",
        choices=_dispatch.VALID_NUMERICS_MODES,
        default="strict",
    )
    parser.add_argument("--allow-unsupported-controls", action="store_true")
    parser.add_argument("--via-config", action="store_true")
    parser.add_argument("--mesa-dir", default=None)
    parser.add_argument("--extras-factory", default=None)
    ns = parser.parse_args(argv)

    rep = harness_runner.run_trace_inprocess(
        ns.suite,
        pathlib.Path(ns.case_dir),
        pathlib.Path(ns.out_target),
        max_steps=ns.max_steps,
        skip_optional=not ns.full_stages,
        respect_intervals=ns.respect_intervals,
        write_profiles=ns.write_profiles,
        keep_artifacts=ns.keep_artifacts,
        is_logs_dir=bool(ns.is_logs_dir),
        numerics_mode=ns.numerics_mode,
        allow_unsupported_controls=bool(ns.allow_unsupported_controls),
        extras_factory=ns.extras_factory,
        via_config=bool(ns.via_config),
        mesa_dir=ns.mesa_dir,
        stage_inlist=ns.stage_inlist,
    )
    payload = {
        "termination_code": rep.get("termination_code", ""),
        "total_steps": int(rep.get("total_steps", 0)),
        "stage_steps": list(runner_paths.stage_model_numbers(rep)),
        "stage_counters": _trace_types.counters_to_report(
            _trace_types.counters_from_report(rep)
        ),
        "total_retries": int(
            rep.get("total_retries", rep.get("binary_retries", 0))
        ),
        "rss_gb": runner_paths.proc_rss_gb(os.getpid()),
    }
    for key in ("star1_final_model_number", "star1_retries"):
        if rep.get(key) is not None:
            payload[key] = int(rep[key])
    if isinstance(rep.get("extras"), dict):
        payload["extras"] = rep["extras"]
    pathlib.Path(ns.meta_json).write_text(
        json.dumps(payload, allow_nan=False), encoding="utf-8"
    )
    return 0


def _build_trace_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spyres trace",
        description=(
            "Run one star, binary, or astero case and stream incremental "
            "MESA history logs."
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
        choices=_trace_types.VALID_SUITES,
        help="Suite ('star', 'binary', or 'astero').",
    )
    parser.add_argument(
        "case",
        help="Case directory path or name under $MESA_DIR/<suite>/test_suite.",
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
        type=_non_negative_int,
        default=None,
        help="Optional per-stage step cap (smoke mode only).",
    )
    parser.add_argument(
        "--photo",
        default=None,
        metavar="PHOTO_PATH",
        help=(
            "Restart the final stage from PHOTO_PATH (star or binary only) "
            "instead of starting from zero."
        ),
    )
    parser.add_argument(
        "--restart",
        nargs="?",
        const="",
        default=None,
        metavar="PHOTO",
        help=(
            "Continue a run from a saved photo using MESA ./re semantics "
            "(appending to existing LOGS/ and continuing remaining stages). "
            "Omit PHOTO to select the latest photo in photos/."
        ),
    )
    parser.add_argument(
        "--restart-stage",
        default=None,
        metavar="STAGE",
        help=(
            "With --restart on a multi-stage star case: stage name "
            "(stage_N), inlist filename, or 1-based stage index to resume."
        ),
    )
    parser.add_argument(
        "--final-model",
        default=None,
        metavar="NAME",
        help=(
            "With --photo: final saved model filename to require and copy to "
            "--out (defaults to output_mod or 'final.mod')."
        ),
    )
    parser.add_argument(
        "--keep-artifacts",
        action="store_true",
        help=(
            "Preserve generated non-history artifacts (photos/, saved .mod "
            "files, nets/) under --out (enabled automatically for user "
            "directory targets)."
        ),
    )
    parser.add_argument(
        "--full-stages",
        action="store_true",
        help="Execute optional early ./rn stages instead of skipping them.",
    )
    parser.add_argument(
        "--stage-inlist",
        default=None,
        metavar="HEADER",
        help=(
            "Run only the single ./rn do_one stage matching HEADER as stage 1 "
            "using preceding MESA_SKIP_OPTIONAL=t shipped .mod copies "
            "(star suite only; mutually exclusive with --full-stages, "
            "--photo, --restart, and --via-config)."
        ),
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
        type=_positive_int,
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
        type=_positive_int,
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
        return _run_worker(cli_args[1:])
    if cli_args and cli_args[0] == "bisect":
        try:
            from spyres.testing.harness import trace_bisect
        except ImportError:
            print(
                "error: 'spyres trace bisect' requires the [dev] extra "
                "and a SPYRES checkout (pip install -e '.[dev]').",
                file=sys.stderr,
            )
            return 1
        try:
            return trace_bisect.main(cli_args[1:])
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    parser = _build_trace_parser()
    ns = parser.parse_args(cli_args)
    if ns.compare is None and (ns.stage or ns.occurrence):
        parser.error("--stage and --occurrence need --compare")
    if ns.photo is not None:
        if ns.suite not in ("star", "binary"):
            parser.error("--photo supports only 'star' and 'binary' suites")
        if ns.compare is not None:
            parser.error("--photo cannot be combined with --compare")
        if ns.explicit_file:
            parser.error("--photo cannot be combined with --explicit-file")
    if ns.final_model is not None and ns.photo is None:
        parser.error("--final-model requires --photo")
    if ns.restart is not None:
        if ns.photo is not None:
            parser.error("--restart cannot be combined with --photo")
        if ns.suite not in ("star", "binary"):
            parser.error("--restart supports only 'star' and 'binary' suites")
        if ns.compare is not None:
            parser.error("--restart cannot be combined with --compare")
        if ns.explicit_file:
            parser.error("--restart cannot be combined with --explicit-file")
        if ns.timeout_sec is not None or ns.max_rss_gb is not None:
            parser.error(
                "--restart runs in-process and cannot be combined with "
                "--timeout-sec or --max-rss-gb"
            )
    if ns.restart_stage is not None:
        if ns.restart is None:
            parser.error("--restart-stage requires --restart")
        if ns.suite != "star":
            parser.error("--restart-stage supports only the 'star' suite")
    if ns.stage_inlist is not None:
        if not ns.stage_inlist.strip():
            parser.error("--stage-inlist must not be empty")
        if ns.suite != "star":
            parser.error("--stage-inlist supports only the 'star' suite")
        if ns.full_stages:
            parser.error("--stage-inlist cannot be combined with --full-stages")
        if ns.photo is not None:
            parser.error("--stage-inlist cannot be combined with --photo")
        if ns.restart is not None:
            parser.error("--stage-inlist cannot be combined with --restart")
        if getattr(ns, "via_config", False):
            parser.error("--stage-inlist cannot be combined with --via-config")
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
    # Without --extras-factory, run manifest cases with their manifest extras,
    # while skipping manifest lookups when the target is a local directory.
    is_dir_target = pathlib.Path(ns.case).is_dir()
    entry: case_manifest.CaseManifestEntry | None = None
    if not is_dir_target:
        try:
            from spyres.testing.harness import case_manifest
        except ImportError:
            case_manifest = None  # type: ignore[assignment]
        if (
            case_manifest is not None
            and case_manifest.default_manifest_path().is_file()
        ):
            entry = (
                case_manifest.load_case_manifest()
                .by_key()
                .get((ns.suite, ns.case))
            )
    extras_factory = ns.extras_factory
    if extras_factory is None and entry is not None and entry.extras_factory:
        extras_factory = entry.extras_factory
    if entry is None:
        max_rss_gb = ns.max_rss_gb
    else:
        from spyres.testing.harness.cli import common as _cli_common

        max_rss_gb = _cli_common._report_raised_ceiling(ns, entry)

    if ns.photo is not None:
        outcome = harness_runner.run_traced_photo_restart(
            ns.suite,
            case_dir,
            pathlib.Path(ns.photo),
            pathlib.Path(ns.out),
            max_steps=ns.max_steps,
            skip_optional=not ns.full_stages,
            respect_intervals=ns.respect_intervals,
            write_profiles=ns.write_profiles,
            numerics_mode=eff_mode,
            allow_unsupported_controls=bool(ns.allow_unsupported_controls),
            extras_factory=extras_factory,
            timeout_sec=ns.timeout_sec,
            max_rss_gb=max_rss_gb,
            final_model=ns.final_model,
            rates_cache=ns.rates_cache,
        )
    elif ns.restart is not None:
        try:
            photo_path = resolve_restart_photo(
                ns.suite,
                ns.restart,
                output_dir=pathlib.Path(ns.out),
                inputs_base_dir=case_dir,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        outcome = harness_runner.run_traced_restart(
            ns.suite,
            case_dir,
            photo_path,
            pathlib.Path(ns.out),
            restart_stage=ns.restart_stage,
            max_steps=ns.max_steps,
            skip_optional=not ns.full_stages,
            respect_intervals=ns.respect_intervals,
            write_profiles=ns.write_profiles,
            numerics_mode=eff_mode,
            allow_unsupported_controls=bool(ns.allow_unsupported_controls),
            extras_factory=extras_factory,
            rates_cache=ns.rates_cache,
        )
    else:
        keep_artifacts = bool(
            ns.keep_artifacts
            or (is_dir_target and not ns.explicit_file and ns.compare is None)
        )
        outcome = harness_runner.run_traced_case(
            ns.suite,
            case_dir,
            pathlib.Path(ns.out),
            max_steps=ns.max_steps,
            skip_optional=not ns.full_stages,
            respect_intervals=ns.respect_intervals,
            write_profiles=ns.write_profiles,
            keep_artifacts=keep_artifacts,
            is_logs_dir=not ns.explicit_file,
            numerics_mode=eff_mode,
            allow_unsupported_controls=bool(ns.allow_unsupported_controls),
            extras_factory=extras_factory,
            timeout_sec=ns.timeout_sec,
            max_rss_gb=max_rss_gb,
            rates_cache=ns.rates_cache,
            stage_inlist=ns.stage_inlist,
        )
    print(f"rates cache: {outcome.rates_cache_state}", file=sys.stderr)
    mesa_total_steps: int | None = None
    mesa_total_retries: int | None = None
    if (
        entry is not None
        and ns.max_steps is None
        and ns.photo is None
        and ns.restart is None
    ):
        try:
            from spyres.testing.harness import _reference_paths, _step_gate
        except ImportError:
            pass
        else:
            if _step_gate.has_history_reference(entry):
                try:
                    mesa_total_steps, mesa_total_retries = (
                        _reference_paths.extract_reference_total_counts(entry)
                    )
                except (FileNotFoundError, OSError, ValueError):
                    pass
    print(
        _trace_types.format_trace_summary_line(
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
