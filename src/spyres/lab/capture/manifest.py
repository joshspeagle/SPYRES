# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``spyres-capture/1`` snapshot manifest (``#2219``).

A manifest (``manifest.toml`` in each snapshot directory) records where a
capture came from (case, part, frozen-engine version, the exact switches),
which files it holds with their SHA-256, which solver calls it covers and
which quantities each holds, and the units and zone ordering of the
values. The format is specified in ``docs/design/capture-v1.md``; the Rust
loader (``spyres-next-capture``) reads the same file.
"""

from __future__ import annotations

import dataclasses
import hashlib
import pathlib
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.lab.capture import _toml
from spyres.lab.capture.stepdump import (
    CallSummary,
    DumpSummary,
    jacobian_spec_zones,
)

SCHEMA = "spyres-capture/1"
"""Schema identifier written in every manifest."""

WRITER = "spyres.lab.capture 0.1.0"
"""Program name and version recorded in ``writer``."""

MANIFEST_NAME = "manifest.toml"
"""File name of the manifest inside a snapshot directory."""

FACILITIES = (
    "stepdump",
    "history",
    "photo",
    "model",
    "replay_tap",
    "log",
    "profile",
)
"""Frozen-engine facilities a file can come from."""

ROLES = (
    "stepdump",
    "history",
    "artifact",
    "engine_log",
    "start_model",
    "profile",
)
"""Roles of the files in a snapshot."""

STATE_POINTS = ("first_solver_call", "step_start", "step_end")
"""Points in a step at which captured state is recorded."""

PROFILE_FLOAT_FORMAT = "(1pes40.16e3, 1x)"
"""Default frozen-engine profile floating-point format."""

PROFILE_SIGNIFICANT_DIGITS = 17
"""Significant decimal digits emitted by :data:`PROFILE_FLOAT_FORMAT`."""

PROFILE_PRECISION_NOTE = (
    "lnT, lnR, and lnd come from printed base-10 log columns "
    "(logT, logR_cm, logRho) to 17-digit decimal round-off and must not "
    "be used for bit-exact binary64 checks."
)
"""Precision caveat recorded in ``[step_end]`` for profile captures."""

MODEL_SIDECAR_NOTE = (
    "Full-precision MESA .mod files written at the end of each listed "
    "model N, so model N-1 is where step N starts, before that step's "
    "remesh, mass change, mixing and element diffusion."
)
"""Provenance note recorded in ``[model_sidecars]``."""

QUANTITIES = (
    "start_state",
    "micro_inputs",
    "aux_outputs",
    "residual_initial",
    "solver_scalars",
    "jacobian",
    "burn_inputs",
    "age",
)
"""Quantities a snapshot entry can hold (see the design page)."""

CONVENTIONS: dict[str, str] = {
    "zone_order": "surface-first",
    "frozen_zone_index": "1-based, zone 1 at the surface",
    "new_zone_index": "k = frozen zone - 1 (no reversal)",
    "float_encoding": "IEEE-754 binary64 as 16 upper-case hex digits",
    "variable_order": "frozen solver slot order (layout.variables)",
    "jacobian_storage": (
        "frozen row-major blocks: (k * nvar + i) * nvar + j, row i the "
        "equation, column j the variable"
    ),
    "jacobian_scaling": "partial derivative times x_scale(j, k_var)",
    "lower_block": "d equ(k) / d x(k-1) (frozen lblk)",
    "upper_block": "d equ(k) / d x(k+1) (frozen ublk)",
    "row_pairing": "equation slot i is paired with variable slot i",
    "start_state": (
        "solver state at the call: after remeshing and any operator-split "
        "burn of the step, before the first Newton correction"
    ),
}
"""Value conventions written into every manifest."""

UNITS: dict[str, str] = {
    "lnd": "ln(rho / (g cm^-3))",
    "lnT": "ln(T / K)",
    "lnR": "ln(r / cm), outer face of the cell",
    "L": "erg s^-1, outer face of the cell",
    "v": "cm s^-1, outer face of the cell",
    "xa": "mass fraction",
    "dm": "g",
    "dt": "s",
    "age": "s",
    "equ": "frozen scaled residual (dimensionless)",
    "Peos": "dyn cm^-2",
    "opacity": "cm^2 g^-1",
    "gradT": "1",
    "gradr": "1",
    "grada": "1",
    "eps_nuc": "erg g^-1 s^-1",
    "mlt_vc": "cm s^-1",
    "chiRho": "1",
    "chiT": "1",
    "Cp": "erg g^-1 K^-1",
}
"""Units of the captured quantities."""


@dataclasses.dataclass(frozen=True)
class FileEntry:
    """One file of a snapshot.

    Attributes:
        path: Path relative to the snapshot directory, ``/``-separated.
        role: One of :data:`ROLES`.
        facility: One of :data:`FACILITIES`.
        sha256: Lowercase hex SHA-256.
        bytes: Size in bytes.
    """

    path: str
    role: str
    facility: str
    sha256: str
    bytes: int


def sha256_file(path: pathlib.Path) -> tuple[str, int]:
    """SHA-256 (lowercase hex) and size of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    n = 0
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def file_entry(
    snapshot: pathlib.Path, rel: str, role: str, facility: str
) -> FileEntry:
    """Hashes ``snapshot/rel`` into a :class:`FileEntry`."""
    digest, size = sha256_file(snapshot / rel)
    return FileEntry(rel, role, facility, digest, size)


def call_quantities(
    call: CallSummary,
    nvar: int,
    *,
    has_age: bool,
    op_split_burn: bool,
    jacobian_zones: str = "",
) -> tuple[list[str], list[int]]:
    """Quantities present for one call, and its complete Jacobian iterations.

    Args:
        call: Counts from the dump scan.
        nvar: Unknowns per zone.
        has_age: Whether the start age is known.
        op_split_burn: Whether the part burns operator-split before the
            solve (then the ``STATE`` mass fractions are post-burn and are
            not the burn's inputs).
        jacobian_zones: ``SPYRES_STEPDUMP_XTRA_JAC_ZONES`` spec, or ``""``
            to require all zones ``1..nz``.

    Returns:
        ``(quantities, jacobian_iterations)``.
    """
    q: list[str] = []
    zones = call.has_zones()
    if zones:
        q += ["start_state", "micro_inputs", "aux_outputs", "residual_initial"]
    if call.iterations:
        q.append("solver_scalars")
    expected_zones = (
        jacobian_spec_zones(jacobian_zones, call.nz) if jacobian_zones else None
    )
    jac = (
        call.complete_jacobian_iterations(nvar, expected_zones) if zones else []
    )
    if jac:
        q.append("jacobian")
    if zones and not op_split_burn:
        q.append("burn_inputs")
    if has_age:
        q.append("age")
    return q, jac


def build_manifest(
    *,
    created_at: str,
    engine: Mapping[str, Any],
    case: Mapping[str, Any],
    request: Mapping[str, Any],
    summary: DumpSummary,
    files: Sequence[FileEntry],
    ages_yr: Mapping[int, float],
    ages_by_star: Mapping[int, Mapping[int, float]] | None = None,
    gaps: Sequence[Mapping[str, str]],
    seconds_per_year: float,
    stepdump_path: str,
    op_split_burn: bool,
    step_start: Mapping[str, Any] | None = None,
    step_start_missing: str | None = None,
    step_end: Mapping[str, Any] | None = None,
    model_sidecars: Mapping[str, Any] | None = None,
    model_versions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assembles a manifest document.

    Args:
        created_at: UTC timestamp ``YYYY-MM-DDTHH:MM:SS.ffffffZ``.
        engine: ``[engine]`` table (name, version, version_line, commit,
            command, numerics_mode).
        case: ``[case]`` table (suite, case, part, part_inlist,
            skip_optional, op_split_burn, rotation).
        request: ``[request]`` table (window, filters, environment).
        summary: Scan of the (filtered) step dump.
        files: Hashed files.
        ages_yr: History ``star_age`` (yr) by model number.
        ages_by_star: Optional per-star history ``star_age`` (yr) maps
            (for multi-star captures such as ``LOGS1``/``LOGS2``).
        gaps: ``{quantity, reason}`` entries for quantities not captured.
        seconds_per_year: Conversion used for ``age_start_s``.
        stepdump_path: Manifest path of the step dump.
        op_split_burn: As in :func:`call_quantities`.

    Returns:
        The manifest as nested mappings, ready for :func:`dumps`.

    Raises:
        ValueError: If ``engine["commit"]`` is missing/blank, or if the dump
            has no ``NAMES`` record for star 1.
    """
    if step_start is not None and step_start_missing is not None:
        raise ValueError(
            "step_start and step_start_missing are mutually exclusive"
        )
    if step_start_missing is not None and not step_start_missing.strip():
        raise ValueError("step_start_missing must be a non-empty string")
    engine_commit = str(engine.get("commit", "")).strip()
    if not engine_commit:
        raise ValueError(
            "engine.commit must be a non-empty string "
            "(pass --engine-commit or set SPYRES_LAB_ENGINE_COMMIT)"
        )
    if 1 not in summary.names:
        raise ValueError("step dump has no NAMES record for star 1")
    names = summary.names[1]
    nvar = len(names.variables)
    species_names = (
        names.variables[names.nvar_hydro :] if nvar > names.nvar_hydro else []
    )
    snaps: list[dict[str, Any]] = []
    for c in summary.calls:
        star_ages = (
            ages_by_star[c.star]
            if ages_by_star and c.star in ages_by_star
            else ages_yr
        )
        age_yr = star_ages.get(c.model - 1)
        quantities, jac = call_quantities(
            c,
            nvar,
            has_age=age_yr is not None,
            op_split_burn=op_split_burn,
            jacobian_zones=str(request.get("jacobian_zones", "")),
        )
        entry: dict[str, Any] = {
            "star": c.star,
            "model": c.model,
            "call": c.call,
            "nz": c.nz,
            "dt_s": c.dt,
        }
        if age_yr is not None:
            entry["age_start_s"] = age_yr * seconds_per_year
            entry["age_source"] = (
                f"history star_age of model {c.model - 1} (yr) times "
                f"{seconds_per_year!r} s/yr"
            )
        entry["quantities"] = quantities
        entry["jacobian_iterations"] = jac
        if c.hydro_only:
            entry["hydro_only"] = True
        entry["state_point"] = "first_solver_call"
        entry["file"] = stepdump_path
        snaps.append(entry)
    doc: dict[str, Any] = {
        "schema": SCHEMA,
        "writer": WRITER,
        "created_at": created_at,
        "engine": dict(engine),
        "case": dict(case),
        "request": dict(request),
        "conventions": dict(CONVENTIONS),
        "layout": {
            "nvar": nvar,
            "nvar_hydro": names.nvar_hydro,
            "species": names.species,
            "variables": list(names.variables),
            "equations": list(names.equations),
            "species_names": species_names,
            "aux_columns": [
                "Peos",
                "opacity",
                "gradT",
                "gradr",
                "grada",
                "eps_nuc",
                "mlt_vc",
                "chiRho",
                "chiT",
                "Cp",
            ],
        },
        "units": dict(UNITS),
        "dump": {
            "runs": summary.runs,
            "done": summary.done,
            "header": list(summary.header),
            "models": summary.models(1),
            "skipped_records": dict(sorted(summary.skipped.items())),
        },
    }
    if not doc["dump"]["skipped_records"]:
        del doc["dump"]["skipped_records"]
    doc["files"] = [dataclasses.asdict(f) for f in files]
    doc["snapshots"] = snaps
    if step_start is not None:
        doc["step_start"] = dict(step_start)
    if step_start_missing is not None:
        doc["step_start_missing"] = step_start_missing
    if step_end is not None:
        _validate_step_end(step_end, paths={f.path for f in files})
        doc["step_end"] = dict(step_end)
    if model_sidecars is not None:
        _validate_model_sidecars(
            model_sidecars,
            files_by_path={f.path: f.facility for f in files},
        )
        doc["model_sidecars"] = dict(model_sidecars)
    if model_versions is not None:
        _validate_model_versions(model_versions)
        doc["model_versions"] = dict(model_versions)
    if gaps:
        doc["gaps"] = [dict(g) for g in gaps]
    return doc


def dumps(doc: Mapping[str, Any]) -> str:
    """Serializes a manifest document as TOML."""
    return _toml.dumps(
        doc,
        header=(
            "Frozen-engine capture snapshot (spyres-capture/1, #2219).\n"
            "Local only: never commit snapshot directories."
        ),
    )


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _validate_model_sidecars(
    ms: Any,
    files_by_path: Mapping[str, str],
) -> None:
    """Validates a ``[model_sidecars]`` table against snapshot files."""
    if not isinstance(ms, Mapping):
        raise ValueError("model_sidecars must be a table")
    if ms.get("state_point") != "step_end":
        raise ValueError("model_sidecars.state_point must be 'step_end'")
    if ms.get("source") != "write_model_with_profile":
        raise ValueError(
            "model_sidecars.source must be 'write_model_with_profile'"
        )
    note = ms.get("note")
    if not isinstance(note, str) or not note.strip():
        raise ValueError("model_sidecars.note must be a non-empty string")
    models = ms.get("models")
    if (
        not isinstance(models, list)
        or not models
        or not all(
            isinstance(m, int) and not isinstance(m, bool) and m >= 1
            for m in models
        )
    ):
        raise ValueError(
            "model_sidecars.models must be a non-empty list of positive ints"
        )
    ms_files = ms.get("files")
    if (
        not isinstance(ms_files, list)
        or not ms_files
        or not all(isinstance(p, str) for p in ms_files)
    ):
        raise ValueError(
            "model_sidecars.files must be a non-empty list of strings"
        )
    for rel in ms_files:
        facility = files_by_path.get(rel)
        if facility is None:
            raise ValueError(f"model_sidecars.files names unlisted {rel!r}")
        if facility != "model":
            raise ValueError(
                f"model_sidecars.files entry {rel!r} must have "
                f"facility='model', got {facility!r}"
            )


def _validate_model_version_entry(entry: Any, ctx: str) -> None:
    """Validates one ``start`` / ``end`` entry inside ``[model_versions]``."""
    if not isinstance(entry, Mapping):
        raise ValueError(f"{ctx} must be a table")
    if not isinstance(entry.get("file"), str) or not entry["file"].strip():
        raise ValueError(f"{ctx}.file must be a non-empty string")
    if not isinstance(entry.get("version_number"), str):
        raise ValueError(f"{ctx}.version_number must be a string")
    if not isinstance(entry.get("matches_expected"), bool):
        raise ValueError(f"{ctx}.matches_expected must be a bool")


def _validate_model_versions(mv: Any) -> None:
    """Validates ``[model_versions]`` (never fails on non-matching versions)."""
    if not isinstance(mv, Mapping):
        raise ValueError("model_versions must be a table")
    exp = mv.get("expected")
    if not isinstance(exp, str) or not exp.strip():
        raise ValueError("model_versions.expected must be a non-empty string")
    nm = mv.get("non_matching")
    if not isinstance(nm, list) or not all(isinstance(x, str) for x in nm):
        raise ValueError("model_versions.non_matching must be a list of strs")
    if "start" in mv:
        _validate_model_version_entry(mv["start"], "model_versions.start")
    if "end" in mv:
        end = mv["end"]
        if not isinstance(end, list):
            raise ValueError("model_versions.end must be a list of tables")
        for idx, entry in enumerate(end):
            _validate_model_version_entry(entry, f"model_versions.end[{idx}]")


def _validate_step_end(se: Any, paths: set[str]) -> None:
    """Validates a ``[step_end]`` table against snapshot file paths."""
    if not isinstance(se, Mapping):
        raise ValueError("step_end must be a table")
    if se.get("state_point") != "step_end":
        raise ValueError("step_end.state_point must be 'step_end'")
    if se.get("source") != "profile":
        raise ValueError("step_end.source must be 'profile'")
    fmt = se.get("float_format")
    if not isinstance(fmt, str) or not fmt.strip():
        raise ValueError("step_end.float_format must be a non-empty string")
    digits = se.get("significant_digits")
    if not isinstance(digits, int) or isinstance(digits, bool) or digits < 1:
        raise ValueError("step_end.significant_digits must be a positive int")
    if se.get("history_byte_identical") is not True:
        raise ValueError("step_end.history_byte_identical must be true")
    h_sha = se.get("history_sha256")
    b_sha = se.get("baseline_history_sha256")
    if not _is_sha256(h_sha):
        raise ValueError("step_end.history_sha256: malformed sha256")
    if not _is_sha256(b_sha):
        raise ValueError("step_end.baseline_history_sha256: malformed sha256")
    if h_sha != b_sha:
        raise ValueError(
            "step_end.history_sha256 must equal baseline_history_sha256"
        )
    note = se.get("precision_note")
    if not isinstance(note, str) or not note.strip():
        raise ValueError("step_end.precision_note must be a non-empty string")
    se_files = se.get("files")
    if (
        not isinstance(se_files, list)
        or not se_files
        or not all(isinstance(p, str) for p in se_files)
    ):
        raise ValueError("step_end.files must be a non-empty list of strings")
    for rel in se_files:
        if rel not in paths:
            raise ValueError(f"step_end.files names unlisted {rel!r}")


def read_manifest(snapshot: pathlib.Path) -> dict[str, Any]:
    """Reads and validates ``snapshot/manifest.toml``.

    Args:
        snapshot: Snapshot directory.

    Returns:
        The parsed manifest.

    Raises:
        ValueError: For a wrong schema, an unknown role, facility or
            quantity, a path leaving the snapshot, a malformed hash, a
            duplicate file, or a snapshot naming an unlisted step dump.
    """
    doc = tomllib.loads((snapshot / MANIFEST_NAME).read_text("utf-8"))
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"schema must be {SCHEMA!r}")
    for key in ("engine", "case", "conventions", "layout", "units"):
        if not isinstance(doc.get(key), dict):
            raise ValueError(f"missing table [{key}]")
    case_tbl = doc["case"]
    if "start_model_source" in case_tbl and case_tbl[
        "start_model_source"
    ] not in ("shipped", "generated"):
        raise ValueError(
            "case.start_model_source must be 'shipped' or 'generated'"
        )
    if "start_model_file" in case_tbl and not isinstance(
        case_tbl["start_model_file"], str
    ):
        raise ValueError("case.start_model_file must be a string")
    if "single_stage" in case_tbl and not isinstance(
        case_tbl["single_stage"], bool
    ):
        raise ValueError("case.single_stage must be a bool")
    if "capture_commit" in doc["engine"] and not isinstance(
        doc["engine"]["capture_commit"], str
    ):
        raise ValueError("engine.capture_commit must be a string")
    paths: set[str] = set()
    files_by_path: dict[str, str] = {}
    dumps_listed: set[str] = set()
    for f in doc.get("files", []):
        path = f["path"]
        if path.startswith("/") or ".." in path.split("/"):
            raise ValueError(f"{path}: path leaves the snapshot")
        if path in paths:
            raise ValueError(f"{path}: listed twice")
        paths.add(path)
        if f["role"] not in ROLES or f["facility"] not in FACILITIES:
            raise ValueError(f"{path}: unknown role or facility")
        files_by_path[path] = f["facility"]
        sha = f["sha256"]
        if len(sha) != 64 or any(ch not in "0123456789abcdef" for ch in sha):
            raise ValueError(f"{path}: malformed sha256")
        if f["role"] == "stepdump":
            dumps_listed.add(path)
    seen: set[tuple[int, int, int]] = set()
    for s in doc.get("snapshots", []):
        ident = (s["star"], s["model"], s["call"])
        if ident in seen:
            raise ValueError(f"snapshot {ident} listed twice")
        seen.add(ident)
        bad = [q for q in s["quantities"] if q not in QUANTITIES]
        if bad:
            raise ValueError(f"unknown quantities {bad}")
        if s["file"] not in dumps_listed:
            raise ValueError(f"snapshot {ident} names unlisted {s['file']}")
        if "hydro_only" in s and not isinstance(s["hydro_only"], bool):
            raise ValueError(f"snapshot {ident}: hydro_only must be a bool")
        if "state_point" in s and s["state_point"] not in STATE_POINTS:
            raise ValueError(
                f"snapshot {ident}: invalid state_point {s['state_point']!r}"
            )
    if "step_start" in doc and "step_start_missing" in doc:
        raise ValueError(
            "manifest cannot define both step_start and step_start_missing"
        )
    if "step_start" in doc:
        ss = doc["step_start"]
        if not isinstance(ss, dict):
            raise ValueError("step_start must be a table")
        if ss.get("state_point") != "step_start":
            raise ValueError("step_start.state_point must be 'step_start'")
        if not isinstance(ss.get("model"), int) or isinstance(
            ss.get("model"), bool
        ):
            raise ValueError("step_start.model must be an int")
        if not isinstance(ss.get("path"), str) or ss["path"] not in paths:
            raise ValueError("step_start.path must name a listed file")
        if not isinstance(ss.get("source_file"), str):
            raise ValueError("step_start.source_file must be a string")
    if "step_start_missing" in doc:
        ssm = doc["step_start_missing"]
        if not isinstance(ssm, str) or not ssm.strip():
            raise ValueError("step_start_missing must be a non-empty string")
    if "step_end" in doc:
        _validate_step_end(doc["step_end"], paths)
    if "model_sidecars" in doc:
        _validate_model_sidecars(doc["model_sidecars"], files_by_path)
    if "model_versions" in doc:
        _validate_model_versions(doc["model_versions"])
    return doc


def verify(snapshot: pathlib.Path) -> list[str]:
    """Checks every listed file against its size and SHA-256.

    Args:
        snapshot: Snapshot directory.

    Returns:
        One message per missing or changed file; empty when all match.
    """
    doc = read_manifest(snapshot)
    problems = []
    for f in doc.get("files", []):
        p = snapshot / f["path"]
        if not p.is_file():
            problems.append(f"{f['path']}: missing")
            continue
        digest, size = sha256_file(p)
        if digest != f["sha256"] or size != f["bytes"]:
            problems.append(
                f"{f['path']}: sha256 {digest} ({size} bytes) differs from "
                f"recorded {f['sha256']} ({f['bytes']} bytes)"
            )
    return problems
