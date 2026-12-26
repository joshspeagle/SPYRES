# SPDX-License-Identifier: GPL-3.0-or-later
"""Execution of a planned capture run and assembly of its snapshot.

:func:`execute` runs the frozen engine for one window, filters the dump,
collects the history and requested artifacts, scans what was captured,
writes ``manifest.toml`` and verifies every hash. :func:`assemble` does the
part after the engine run, so a dump obtained some other way (or a
synthetic one in tests) becomes a snapshot the same way.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from spyres.lab.capture import manifest as mf
from spyres.lab.capture.history import (
    SECONDS_PER_YEAR,
    read_star_ages,
    read_surf_avg_omega,
)
from spyres.lab.capture.plan import STEPDUMP, STEPDUMP_RAW, TRACE_DIR, Run
from spyres.lab.capture.recipe import Target, Window
from spyres.lab.capture.start_model import (
    part_first_model,
    resolve_start_model_file,
)
from spyres.lab.capture.stepdump import (
    ROTATION_VARIABLES,
    DumpSummary,
    filter_dump,
    scan,
)

ENGINE_NAME = "mesa-26.4.1"
"""Name of the frozen engine recorded in manifests."""


@dataclasses.dataclass(frozen=True)
class Outcome:
    """Result of one capture.

    Attributes:
        snapshot_dir: The snapshot directory.
        returncode: Engine exit status (``None`` when not run).
        missing_models: Window models (after ``keep``) without a call.
        incomplete_models: Models whose first call lacks per-zone records,
            or a complete Jacobian when one was requested.
        problems: Hash verification messages (empty when all match).
    """

    snapshot_dir: pathlib.Path
    returncode: int | None
    missing_models: list[int]
    incomplete_models: list[int]
    problems: list[str]

    @property
    def ok(self) -> bool:
        """Whether the engine succeeded and the snapshot is complete."""
        return (
            self.returncode in (0, None)
            and not self.missing_models
            and not self.incomplete_models
            and not self.problems
        )


def utc_now() -> str:
    """UTC time as ``YYYY-MM-DDTHH:MM:SS.ffffffZ``."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def engine_version(engine_cmd: Sequence[str]) -> tuple[str, str]:
    """Asks the engine for its version.

    Args:
        engine_cmd: Engine command words.

    Returns:
        ``(version, full line)`` from ``<engine> --version``, or
        ``("unknown", message)`` when the command fails.
    """
    try:
        res = subprocess.run(
            [*engine_cmd, "--version"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "unknown", f"--version failed: {exc}"
    line = res.stdout.strip().splitlines()[0] if res.stdout.strip() else ""
    if res.returncode != 0 or not line:
        return "unknown", f"--version exited {res.returncode}"
    return line.split()[0], line


def window_gaps(target: Target, window: Window) -> list[dict[str, str]]:
    """Quantities this window cannot capture with the existing switches."""
    gaps = [
        {
            "quantity": "residual_per_iteration",
            "reason": (
                "the step dump writes EQU only at the solver call; later "
                "Newton iterations have scalar norms (RESID) and, with "
                "XTRA Jacobians, blocks but no residual vector"
            ),
        },
        {
            "quantity": "micro_outputs_full",
            "reason": (
                "AUX holds ten derived fields; full EOS, opacity, "
                "neutrino and rate outputs with partials are not dumped"
            ),
        },
    ]
    if not window.jacobian_zones:
        gaps.append(
            {
                "quantity": "jacobian",
                "reason": "window did not set SPYRES_STEPDUMP_XTRA_JAC_ZONES",
            }
        )
    if target.op_split_burn:
        gaps.append(
            {
                "quantity": "burn_inputs",
                "reason": (
                    "op_split_burn: STATE mass fractions are after the "
                    "split burn; the burn's own inputs are not dumped"
                ),
            }
        )
    if target.rotation:
        gaps.append(
            {
                "quantity": "omega",
                "reason": (
                    "angular velocity is not a solver variable and is not "
                    "in the step dump"
                ),
            }
        )
    return gaps


def jacobian_spec_covers(spec: str, nz: int) -> bool:
    """Whether a ``SPYRES_STEPDUMP_XTRA_JAC_ZONES`` value covers zones
    ``1..nz`` (so a complete Jacobian is expected).

    Args:
        spec: Comma-separated 1-based zones and ``a:b`` ranges, or ``""``.
        nz: Zone count of the call.

    Returns:
        ``True`` when every zone ``1..nz`` is listed.
    """
    if not spec or nz <= 0:
        return False
    zones: set[int] = set()
    for part in spec.split(","):
        a, sep, b = part.partition(":")
        lo = int(a)
        hi = int(b) if sep else lo
        zones.update(range(lo, min(hi, nz) + 1))
    return all(z in zones for z in range(1, nz + 1))


def _rel(base: pathlib.Path, p: pathlib.Path) -> str:
    return p.relative_to(base).as_posix()


def has_rotation_state(summary: DumpSummary) -> bool:
    """Whether any star's captured ``NAMES`` record holds a rotation variable.

    Uses exact token membership against :data:`ROTATION_VARIABLES` so species
    such as ``prot`` are never misclassified as rotation.
    """
    return any(
        v in ROTATION_VARIABLES
        for names in summary.names.values()
        for v in names.variables
    )


def _read_run_record_rotation_flag(
    snapshot: pathlib.Path,
    captured_models: Sequence[int],
) -> tuple[bool | None, str]:
    """Reads ``provenance["controls.rotation_flag"]`` from run_record.json."""
    rec_path = snapshot / TRACE_DIR / "run_record.json"
    if not rec_path.is_file():
        return None, "run_record.json missing"
    data = json.loads(rec_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        return None, "run_record.json is not an object"
    prov = data.get("provenance")
    if not isinstance(prov, Mapping) or "controls.rotation_flag" not in prov:
        return None, "controls.rotation_flag absent from provenance"
    entry = prov["controls.rotation_flag"]
    if not isinstance(entry, Mapping):
        return None, "controls.rotation_flag is not an object"
    eff = entry.get("effective_value")
    hist = entry.get("history")
    max_model = max(captured_models) if captured_models else None
    hist_true = False
    if isinstance(hist, list):
        for item in hist:
            if not isinstance(item, Mapping):
                continue
            val = item.get("value")
            mnum = item.get("model_number")
            if val is True and (
                max_model is None
                or not isinstance(mnum, int)
                or mnum <= max_model
            ):
                hist_true = True
                break
    if eff is True or hist_true:
        return True, "run_record controls.rotation_flag=true"
    if eff is False:
        return False, "run_record controls.rotation_flag=false"
    return None, "controls.rotation_flag unresolved"


def derive_rotation(
    snapshot: pathlib.Path,
    summary: DumpSummary,
    histories: Sequence[pathlib.Path],
    wanted_models: Sequence[int],
) -> tuple[bool | None, str]:
    """Derives whether a capture rotates from run record, history, and NAMES.

    Returns:
        ``(True | False | None, detail)`` where ``None`` means cannot tell.
        Any positive signal wins; ``False`` requires at least one definitive
        ``False`` source and no unresolved ``cannot_tell`` history check.
    """
    positives: list[str] = []
    negatives: list[str] = []
    unknowns: list[str] = []

    all_models = sorted(
        {m for sid in summary.names for m in summary.models(sid)}
    ) or list(wanted_models)
    rr_val, rr_msg = _read_run_record_rotation_flag(snapshot, all_models)
    if rr_val is True:
        positives.append(rr_msg)
    elif rr_val is False:
        negatives.append(rr_msg)

    if not histories:
        unknowns.append("no trace history.data")
    else:
        for h in histories:
            rel = _rel(snapshot, h)
            sid = _history_star_id(rel)
            star_models = summary.models(sid if sid is not None else 1)
            models = star_models if star_models else list(wanted_models)
            omega_map = read_surf_avg_omega(h)
            if omega_map is None:
                unknowns.append(f"{rel}: surf_avg_omega column missing")
                continue
            checked = [m for m in models if m in omega_map]
            if not checked:
                unknowns.append(
                    f"{rel}: no captured models present for surf_avg_omega"
                )
                continue
            nonzero = [m for m in checked if abs(omega_map[m]) > 0.0]
            if nonzero:
                positives.append(
                    f"{rel}: surf_avg_omega nonzero at model {nonzero[0]}"
                )
            else:
                negatives.append(f"{rel}: surf_avg_omega=0")

    if has_rotation_state(summary):
        positives.append("stepdump NAMES contains rotation variable")

    if positives:
        return True, "; ".join(positives)
    if negatives and not unknowns:
        return False, "; ".join(negatives)
    return None, "; ".join(unknowns or [rr_msg])


def _history_star_id(rel: str) -> int | None:
    """Returns the star id inferred from ``LOGS<id>/history.data``, if any."""
    for part in pathlib.PurePosixPath(rel).parts:
        if part.startswith("LOGS") and part[4:].isdigit():
            return int(part[4:])
    return None


def _argv_mesa_dir(argv: Sequence[str]) -> pathlib.Path | None:
    """Returns the ``--mesa-dir`` value from a planned engine argv, if any."""
    for i, tok in enumerate(argv[:-1]):
        if tok == "--mesa-dir":
            return pathlib.Path(argv[i + 1])
    return None


def assemble(
    snapshot: pathlib.Path,
    target: Target,
    window: Window,
    *,
    engine: Mapping[str, Any],
    env: Mapping[str, str],
    created_at: str,
    mesa_dir: pathlib.Path | str | None = None,
) -> Outcome:
    """Turns the files in a snapshot directory into a verified snapshot.

    Expects ``stepdump.raw.txt`` (the engine's dump) and the trace output
    under ``trace/``. Writes the filtered ``stepdump.txt``, then
    ``manifest.toml``, then re-hashes every listed file.

    Args:
        snapshot: Snapshot directory.
        target: The target.
        window: The window.
        engine: ``[engine]`` table.
        env: Step-dump variables used (recorded with the snapshot path
            written as ``<snapshot>``).
        created_at: Manifest timestamp.

    Returns:
        The outcome (``returncode`` is ``None``).

    Raises:
        FileNotFoundError: If the raw dump is missing.
        ValueError: If the dump has no ``NAMES`` record.
    """
    raw = snapshot / STEPDUMP_RAW
    if not raw.is_file():
        raise FileNotFoundError(f"{raw}: the engine wrote no step dump")
    keep = set(window.keep) if window.keep else None
    filter_dump(
        raw,
        snapshot / STEPDUMP,
        keep_model=(lambda m: m in keep) if keep else None,
        max_jacobian_iteration=window.jacobian_iterations,
    )
    raw_digest, raw_size = mf.sha256_file(raw)
    summary = scan(snapshot / STEPDUMP)
    files = [mf.file_entry(snapshot, STEPDUMP, "stepdump", "stepdump")]
    histories = sorted((snapshot / TRACE_DIR).rglob("history.data"))
    ages: dict[int, float] = {}
    ages_by_star: dict[int, dict[int, float]] = {}
    for h in histories:
        rel = _rel(snapshot, h)
        files.append(mf.file_entry(snapshot, rel, "history", "history"))
        star_ages = read_star_ages(h)
        sid = _history_star_id(rel)
        if sid is not None:
            ages_by_star.setdefault(sid, {}).update(star_ages)
        else:
            ages.update(star_ages)
    for bh in sorted((snapshot / TRACE_DIR).rglob("binary_history.data")):
        files.append(
            mf.file_entry(snapshot, _rel(snapshot, bh), "history", "history")
        )
    for name in window.artifacts:
        hits = sorted((snapshot / TRACE_DIR).rglob(name))
        for h in hits:
            facility = "model" if name.endswith(".mod") else "photo"
            files.append(
                mf.file_entry(snapshot, _rel(snapshot, h), "artifact", facility)
            )
    log = snapshot / "engine.log"
    if log.is_file():
        files.append(mf.file_entry(snapshot, "engine.log", "engine_log", "log"))
    found_artifacts = {pathlib.PurePosixPath(f.path).name for f in files}
    missing_artifacts = [
        a for a in window.artifacts if a not in found_artifacts
    ]
    wanted = list(window.keep) if window.keep else list(window.models)
    missing_set: set[int] = set()
    incomplete_set: set[int] = set()
    for star_id in range(1, target.nstars + 1):
        present = set(summary.models(star_id))
        star_nvar = (
            len(summary.names[star_id].variables)
            if star_id in summary.names
            else 0
        )
        for m in wanted:
            if m not in present:
                missing_set.add(m)
                continue
            first = next(
                (
                    c
                    for c in summary.calls
                    if c.star == star_id and c.model == m
                ),
                None,
            )
            if first is None:
                continue
            if not first.has_zones() or (
                jacobian_spec_covers(window.jacobian_zones, first.nz)
                and not first.complete_jacobian_iterations(star_nvar)
            ):
                incomplete_set.add(m)
    missing = sorted(missing_set)
    incomplete = sorted(incomplete_set)
    snapshot_s = str(snapshot)
    request: dict[str, Any] = {
        "window": window.label,
        "first_model": window.first,
        "last_model": window.last,
        "keep": list(window.keep),
        "occurrence": window.occurrence,
        "every_call": window.every_call,
        "jacobian_zones": window.jacobian_zones,
        "jacobian_iterations": window.jacobian_iterations,
        "artifacts": list(window.artifacts),
        "status": window.status,
        "raw_stepdump_sha256": raw_digest,
        "raw_stepdump_bytes": raw_size,
        "missing_models": missing,
        "incomplete_models": incomplete,
        "missing_artifacts": missing_artifacts,
        "env": {k: v.replace(snapshot_s, "<snapshot>") for k, v in env.items()},
    }
    derived_rotation, rot_detail = derive_rotation(
        snapshot, summary, histories, wanted
    )
    if derived_rotation is None:
        raise ValueError(
            f"recipe rotation={target.rotation}, cannot tell from capture: "
            f"{rot_detail}"
        )
    if derived_rotation != target.rotation:
        raise ValueError(
            f"recipe rotation={target.rotation} disagrees with derived "
            f"rotation={derived_rotation}: {rot_detail}"
        )
    case: dict[str, Any] = {
        "suite": target.suite,
        "case": target.case,
        "target": target.name,
        "part": target.part,
        "part_inlist": target.part_inlist,
        "skip_optional": not target.full_stages,
        "op_split_burn": target.op_split_burn,
        "rotation": derived_rotation,
    }
    if target.single_stage:
        case["single_stage"] = True
    if mesa_dir is not None:
        skip_opt = not target.full_stages
        case_dir = (
            pathlib.Path(mesa_dir) / target.suite / "test_suite" / target.case
        )
        case["part_first_model"] = part_first_model(
            case_dir,
            target.part_inlist,
            skip_optional=skip_opt,
        )
        case["start_model_source"] = (
            "shipped" if (target.single_stage or skip_opt) else "generated"
        )
        start_file = resolve_start_model_file(
            case_dir,
            target.part_inlist,
            skip_optional=skip_opt,
        )
        if start_file is not None:
            case["start_model_file"] = start_file
    step_start: dict[str, Any] | None = None
    step_start_missing: str | None = None
    if (
        mesa_dir is not None
        and case.get("part_first_model") == window.first
        and isinstance(case.get("start_model_file"), str)
    ):
        start_name = pathlib.PurePosixPath(case["start_model_file"]).name
        src_path: pathlib.Path | None = None
        if case.get("start_model_source") == "shipped":
            cand = (
                pathlib.Path(mesa_dir)
                / target.suite
                / "test_suite"
                / target.case
                / start_name
            )
            if not cand.is_file():
                raise FileNotFoundError(
                    f"{cand}: shipped start model not found for step_start"
                )
            src_path = cand
        else:
            hits = sorted((snapshot / TRACE_DIR).rglob(start_name))
            if not hits:
                step_start_missing = (
                    f"non-shipped start model {start_name!r} not found "
                    f"under {TRACE_DIR}/"
                )
            elif len(hits) > 1:
                cands = ", ".join(_rel(snapshot, h) for h in hits)
                step_start_missing = (
                    f"multiple candidate start models for {start_name!r} "
                    f"under {TRACE_DIR}/: {cands}"
                )
            else:
                src_path = hits[0]
        if src_path is not None:
            rel = f"step_start/{start_name}"
            dst_path = snapshot / rel
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)
            files.append(mf.file_entry(snapshot, rel, "start_model", "model"))
            step_start = {
                "state_point": "step_start",
                "model": case["part_first_model"],
                "path": rel,
                "source_file": case["start_model_file"],
            }
    doc = mf.build_manifest(
        created_at=created_at,
        engine=engine,
        case=case,
        request=request,
        summary=summary,
        files=files,
        ages_yr=ages,
        ages_by_star=ages_by_star or None,
        gaps=window_gaps(target, window),
        seconds_per_year=SECONDS_PER_YEAR,
        stepdump_path=STEPDUMP,
        op_split_burn=target.op_split_burn,
        step_start=step_start,
        step_start_missing=step_start_missing,
    )
    (snapshot / mf.MANIFEST_NAME).write_text(mf.dumps(doc), encoding="utf-8")
    problems = mf.verify(snapshot)
    return Outcome(snapshot, None, missing, incomplete, problems)


def summarize(summary: DumpSummary) -> str:
    """One-line description of a dump scan."""
    models = summary.models(1)
    span = f"{models[0]}-{models[-1]}" if models else "none"
    return f"{len(summary.calls)} solver calls, models {span}"


def execute(
    run: Run,
    *,
    engine: Mapping[str, Any],
    threads: int | None = None,
    niceness: int = 0,
    keep_raw: bool = False,
) -> Outcome:
    """Runs the frozen engine for one window and assembles the snapshot.

    Args:
        run: The planned run.
        engine: ``[engine]`` table for the manifest.
        threads: When set, ``OMP_NUM_THREADS`` and ``RAYON_NUM_THREADS``.
        niceness: Added to the engine process's nice value.
        keep_raw: Keep ``stepdump.raw.txt`` after filtering.

    Returns:
        The outcome.

    Raises:
        FileExistsError: If the snapshot directory exists and is not empty.
        ValueError: If ``engine["commit"]`` is missing or blank.
    """
    if not str(engine.get("commit", "")).strip():
        raise ValueError(
            "engine.commit must be a non-empty string "
            "(pass --engine-commit or set SPYRES_LAB_ENGINE_COMMIT)"
        )
    sdir = run.snapshot_dir
    if sdir.exists() and any(sdir.iterdir()):
        raise FileExistsError(f"{sdir} exists and is not empty")
    sdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(run.env)
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
        env["RAYON_NUM_THREADS"] = str(threads)
    created_at = utc_now()
    with (sdir / "engine.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            list(run.argv),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            preexec_fn=(lambda: os.nice(niceness)) if niceness else None,
        )
    raw = sdir / STEPDUMP_RAW
    if not raw.is_file():
        return Outcome(sdir, proc.returncode, list(run.window.models), [], [])
    outcome = assemble(
        sdir,
        run.target,
        run.window,
        engine=engine,
        env=run.env,
        created_at=created_at,
        mesa_dir=_argv_mesa_dir(run.argv),
    )
    if not keep_raw:
        raw.unlink()
    return dataclasses.replace(outcome, returncode=proc.returncode)
