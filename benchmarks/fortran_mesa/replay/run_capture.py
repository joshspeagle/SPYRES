#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Captures MESA 26.4.1 routine records for record/replay (#552).

Builds a private overlay of a compiled MESA 26.4.1 tree in which
``star/private/turb_support.f90`` gains the capture calls of
``replay_patch.py`` and ``star/private/star_solver.f90`` the step-dump
records of ``../stepdumps/stepdump_patch.py``. The step dump bounds the run:
it stops MESA once ``--models`` models have been solved, and it records the
same models' solver state, so each capture comes with the step dump of the
run that produced it. Each case then runs through
``scripts/mesa_reference/run_mesa_case_26_4_1.sh`` (unmodified inlists,
``MESA_SKIP_OPTIONAL=t``) with both switched on.

Output, per case, under ``<out>/<suite>/``:

* ``<case>.replay``: a header of ``#`` lines recording the MESA version,
  compiler, SDK, thread count, window and the SHA-256 of every inlist,
  followed by the records documented in ``replay_patch.py``;
* ``<case>.stepdump``: the step dump of the same run.

The pristine tree is never modified: the overlay holds real copies of
``star/``, ``lib/`` and ``include/`` and symbolic links for everything else,
and the script checks afterwards that the pristine ``libstar.a`` carries
neither marker.

Requires ``spyres._rust`` to be importable (via
``../stepdumps/run_stepdumps.py``).

Usage::

    python run_capture.py --mesa-dir "$MESA_DIR" \\
        --mesasdk-root "$MESASDK_ROOT" --scratch <empty directory> \\
        --out <output directory> [--models 1] \\
        --cases star/conserve_angular_momentum [...]

Linking may need ``LIBRARY_PATH`` to point at a ``libz`` the SDK can use.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "stepdumps"))
import replay_patch  # noqa: E402
import run_stepdumps  # noqa: E402
import state_patch  # noqa: E402
import stepdump_patch  # noqa: E402

# Capture window when the step dump bounds the run (see ``run_case``).
UNBOUNDED_MODELS = 1_000_000_000


def _isolate_data_caches(
    src_data: pathlib.Path, dst_data: pathlib.Path
) -> None:
    """Builds an overlay ``data/`` tree with real empty ``*/cache/`` dirs.

    Replicates ``build_gcov_overlay.sh`` so MESA components that ignore
    ``MESA_CACHES_DIR`` (notably ``pc_support`` writing into
    ``data/eosPC_support_data/cache``) cannot write into the pristine tree.
    """
    dst_data.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_data.iterdir()):
        if item.is_dir() and (item / "cache").exists():
            dst_sub = dst_data / item.name
            dst_sub.mkdir(parents=True, exist_ok=True)
            (dst_sub / "cache").mkdir(exist_ok=True)
            for child in sorted(item.iterdir()):
                if child.name == "cache":
                    continue
                (dst_sub / child.name).symlink_to(child)
        else:
            (dst_data / item.name).symlink_to(item)


def resolve_caches_dir(
    mesa_dir: pathlib.Path,
    scratch: pathlib.Path,
    caches_dir: pathlib.Path | None,
) -> pathlib.Path:
    """Resolves an isolated ``MESA_CACHES_DIR`` outside ``mesa_dir``.

    Always ignores any pre-set ``MESA_CACHES_DIR`` environment variable and
    refuses equal or nested paths relative to ``mesa_dir``.
    """
    mesa_resolved = mesa_dir.resolve()
    resolved = (
        caches_dir.resolve()
        if caches_dir is not None
        else (scratch / "mesa_caches").resolve()
    )
    if (
        resolved == mesa_resolved
        or resolved.is_relative_to(mesa_resolved)
        or mesa_resolved.is_relative_to(resolved)
    ):
        raise ValueError(
            "resolved MESA_CACHES_DIR must stay strictly outside --mesa-dir"
        )
    return resolved


def build_overlay(
    mesa_dir: pathlib.Path,
    overlay: pathlib.Path,
    env: dict[str, str],
    *,
    probes: pathlib.Path | None = None,
    families: set[str] | None = None,
    state_routines: list[str] | None = None,
) -> None:
    """Creates and compiles the instrumented overlay of ``mesa_dir``.

    Args:
        mesa_dir: Pristine compiled MESA 26.4.1 tree.
        overlay: Absent directory for the overlay.
        env: SDK environment whose ``MESA_DIR`` is ``overlay``.
        probes: Optional path to a custom ``probes.toml`` manifest.
        families: Optional subset of family names to instrument.
        state_routines: Optional ``<file>:<routine>`` list whose star-state
            reads and writes are captured (``state_patch.py``); the record
            specification is written to ``<overlay>/state_spec.json``.

    Raises:
        SystemExit: If the pristine ``libstar.a`` carries a marker.
    """
    manifest = replay_patch.load_manifest(probes, families)
    copy_dirs = replay_patch.required_package_dirs(manifest) | {
        "lib",
        "include",
    }
    overlay.mkdir(parents=True)
    for entry in mesa_dir.iterdir():
        target = overlay / entry.name
        if entry.name in copy_dirs:
            shutil.copytree(entry, target, symlinks=True)
        elif entry.name == "data":
            _isolate_data_caches(entry, target)
        else:
            target.symlink_to(entry)
    replay_patch.patch_tree(overlay, manifest)
    if state_routines:
        spec = state_patch.patch_overlay(overlay, mesa_dir, state_routines)
        (overlay / "state_spec.json").write_text(
            json.dumps(spec, indent=1), encoding="utf-8"
        )
    solver = overlay / "star" / "private" / "star_solver.f90"
    solver.write_text(
        stepdump_patch.patch_text(solver.read_text(encoding="utf-8")),
        encoding="utf-8",
    )
    star = overlay / "star"
    for cmd in (["bash", "./mk"], ["bash", "./export"]):
        subprocess.run(cmd, cwd=star, env=env, check=True)
    pristine = (mesa_dir / "lib" / "libstar.a").read_bytes()
    for marker in (manifest.marker, stepdump_patch.MARKER, state_patch.MARKER):
        if marker.encode() in pristine:
            raise SystemExit(f"pristine libstar.a carries {marker}")


def _header(
    case_dir: pathlib.Path,
    ident: str,
    models: int,
    first_model: str,
    meta: dict[str, str],
) -> list[str]:
    """Returns the provenance header lines of one capture."""
    lines = [
        f"# case: {ident}",
        f"# mesa_version: {meta['mesa_version']}",
        f"# compiler: {meta['compiler']}",
        f"# mesa_sdk_version: {meta['mesa_sdk_version']}",
        "# omp_num_threads: "
        f"{meta.get('omp_num_threads', run_stepdumps.OMP_THREADS)}",
        f"# models_per_star: {models}",
        f"# first_model: {first_model}",
        "# produced by: benchmarks/fortran_mesa/replay/run_capture.py "
        "(capture calls only, MESA_SKIP_OPTIONAL=t); "
        "values are IEEE-754 binary64 bit patterns in hexadecimal",
        f"# mesa_caches: {meta.get('mesa_caches', 'isolated (default)')}",
    ]
    stepdump_header = run_stepdumps._header(case_dir, ident, models, meta)
    lines += [ln for ln in stepdump_header if ln.startswith("# inlist_")]
    return lines


def _write_stepdump(
    ident: str,
    dump: pathlib.Path,
    out: pathlib.Path,
    case_root: pathlib.Path,
    case: str,
    models: int,
    meta: dict[str, str],
    first: str,
    status: str,
) -> None:
    """Writes the step dump of the capture run next to its capture."""
    suite = ident.split("/", 1)[0]
    meta_dump = {**meta, "first_model": first}
    run_stepdumps._write_dump(
        ident,
        dump,
        out / suite / f"{case}.stepdump",
        case_root / case,
        models,
        meta_dump,
        status,
    )


def run_case(
    ident: str,
    env: dict[str, str],
    work: pathlib.Path,
    out: pathlib.Path,
    models: int,
    first_model: int | None,
    timeout_sec: int,
    meta: dict[str, str],
    window_models: int | None = None,
    zones: str | None = None,
    marker: str = replay_patch.MARKER,
    extra_env: dict[str, str] | None = None,
) -> str:
    """Runs one case with capture on and writes its output files.

    Args:
        ident: ``suite/case``.
        env: SDK environment with the overlay as ``MESA_DIR``.
        work: Scratch directory for case copies.
        out: Output directory.
        models: Models captured per star.
        first_model: First model number captured, or ``None`` for the
            first model of the run.
        timeout_sec: Wall-clock limit for build and run.
        meta: Build provenance from ``run_stepdumps.build_meta``.
        window_models: Distinct model numbers captured per star, for runs
            the step dump does not stop (RSP cases, whose solver writes no
            step dump); ``None`` leaves the window open up to the step
            dump's stop.

    Returns:
        A one-line status.
    """
    suite, case = ident.split("/", 1)
    tag = f"m{models}_f{first_model if first_model is not None else 'start'}"
    raw = work / f"{suite}__{case}__{tag}.replay.raw"
    dump = work / f"{suite}__{case}__{tag}.stepdump.raw"
    if raw.exists() or dump.exists():
        raise SystemExit(f"{raw}: earlier capture present; use a new scratch")
    case_root = run_stepdumps._case_root(env, suite, case, work / tag)
    run_env = {
        **env,
        "OUT": str(case_root),
        marker: str(raw),
        # The step dump's stop bounds the run, so the capture window is left
        # open: a loaded model keeps its saved model number until
        # set_initial_model_number resets it, so a count of distinct model
        # numbers would not line up with the solved models.
        f"{marker}_MODELS": str(
            window_models if window_models is not None else UNBOUNDED_MODELS
        ),
        stepdump_patch.MARKER: str(dump),
        f"{stepdump_patch.MARKER}_STEPS": str(models),
        f"{stepdump_patch.MARKER}_STOP": "1",
    }
    if first_model is not None:
        run_env[f"{marker}_FIRST"] = str(first_model)
        run_env[f"{stepdump_patch.MARKER}_FIRST"] = str(first_model)
    if zones:
        run_env[f"{marker}_ZONES"] = zones
    run_env.update(extra_env or {})
    status = run_stepdumps._run(ident, run_env, timeout_sec)
    if not raw.exists():
        return f"{ident}: {status}, no capture"
    first = str(first_model) if first_model is not None else "first of run"
    header = _header(case_root / case, ident, models, first, meta)
    if zones:
        header.append(f"# capture_zones: {zones}")
    if window_models is not None:
        header.append(
            f"# capture_window_models: {window_models} distinct model "
            "numbers per star (the step dump does not stop this run)"
        )
    dest = out / suite / f"{case}.replay"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(header) + "\n")
        with raw.open(encoding="utf-8") as src:
            shutil.copyfileobj(src, fh)
    if not dump.exists():
        status += ", no step dump"
    else:
        _write_stepdump(
            ident, dump, out, case_root, case, models, meta, first, status
        )
    counts: dict[str, int] = {}
    with raw.open(encoding="utf-8") as src:
        for line in src:
            tag_ = line.split(" ", 1)[0].strip()
            counts[tag_] = counts.get(tag_, 0) + 1
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    size_mb = dest.stat().st_size / 1e6
    return f"{ident}: {status}, {summary}, {size_mb:.1f} MB"


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesa-dir", type=pathlib.Path, required=True)
    parser.add_argument("--mesasdk-root", type=pathlib.Path, required=True)
    parser.add_argument("--scratch", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--models", type=int, default=1)
    parser.add_argument("--first-model", type=int, default=None)
    parser.add_argument(
        "--window-models",
        type=int,
        default=None,
        help="Capture only this many distinct model numbers per star (for "
        "RSP cases, which the step dump does not stop).",
    )
    parser.add_argument("--timeout-sec", type=int, default=1800)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument(
        "--reuse-overlay",
        action="store_true",
        help="Use an overlay already built under --scratch.",
    )
    parser.add_argument(
        "--probes",
        type=pathlib.Path,
        default=None,
        help="Declarative probes.toml manifest (default: replay/probes.toml).",
    )
    parser.add_argument(
        "--families",
        type=str,
        default=None,
        help="Comma-separated probe families to instrument (default: all).",
    )
    parser.add_argument(
        "--zones",
        type=str,
        default=None,
        help="Optional SPYRES_REPLAY_ZONES filter, e.g. 1,5,10-20.",
    )
    parser.add_argument(
        "--state-routine",
        action="append",
        default=None,
        help="<file>:<routine> whose star-state reads and writes are "
        "captured (state_patch.py); repeatable.",
    )
    parser.add_argument(
        "--state-snap",
        type=int,
        default=0,
        help="Snapshot-diff the whole star state around this many calls of "
        "each state routine (needs --omp-threads 1).",
    )
    parser.add_argument("--state-snap-skip", type=int, default=0)
    parser.add_argument(
        "--state-only",
        default=None,
        help="Comma list of wrapped routines that record (e.g. "
        "SWITCH_TO_RADIATIVE); the others in the overlay stay silent.",
    )
    parser.add_argument(
        "--omp-threads",
        type=int,
        default=None,
        help="OpenMP threads of the capture run (default: the reference 4).",
    )
    parser.add_argument(
        "--caches-dir",
        type=pathlib.Path,
        default=None,
        help="Isolated MESA_CACHES_DIR override (default: "
        "<scratch>/mesa_caches; ignores env).",
    )
    args = parser.parse_args()
    families = (
        {f.strip() for f in args.families.split(",") if f.strip()}
        if args.families
        else None
    )
    manifest = replay_patch.load_manifest(args.probes, families)
    mesa_dir = args.mesa_dir.resolve()
    scratch = args.scratch.resolve()
    resolved_caches_dir = resolve_caches_dir(mesa_dir, scratch, args.caches_dir)
    caches_mode = (
        "isolated (explicit)"
        if args.caches_dir is not None
        else "isolated (default)"
    )
    overlay = scratch / "mesa_overlay"
    env = run_stepdumps.sdk_env(args.mesasdk_root.resolve(), overlay)
    env["MESA_CACHES_DIR"] = str(resolved_caches_dir)
    if not args.reuse_overlay:
        if scratch.exists() and any(scratch.iterdir()):
            raise SystemExit("--scratch must be empty or absent")
        resolved_caches_dir.mkdir(parents=True, exist_ok=True)
        build_overlay(
            mesa_dir,
            overlay,
            env,
            probes=args.probes,
            families=families,
            state_routines=args.state_routine,
        )
    else:
        resolved_caches_dir.mkdir(parents=True, exist_ok=True)
    if args.omp_threads is not None:
        env["OMP_NUM_THREADS"] = str(args.omp_threads)
    if args.state_snap and env["OMP_NUM_THREADS"] != "1":
        raise SystemExit("--state-snap needs --omp-threads 1")
    extra_env = {}
    if args.state_snap:
        extra_env[f"{state_patch.MARKER}_SNAP"] = str(args.state_snap)
        extra_env[f"{state_patch.MARKER}_SNAP_SKIP"] = str(args.state_snap_skip)
    if args.state_only:
        extra_env[f"{state_patch.MARKER}_ONLY"] = args.state_only.upper()
    meta = run_stepdumps.build_meta(mesa_dir, env)
    meta["mesa_caches"] = caches_mode
    work = scratch / "cases"
    work.mkdir(parents=True, exist_ok=True)
    out = args.out.resolve()
    for ident in args.cases:
        print(
            run_case(
                ident,
                env,
                work,
                out,
                args.models,
                args.first_model,
                args.timeout_sec,
                meta,
                args.window_models,
                args.zones,
                manifest.marker,
                extra_env,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
