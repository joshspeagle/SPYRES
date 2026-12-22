# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic stratified sampling and audit harness for ``ported`` rows.

Draws a pre-registered stratified random sample of ``status == "ported"``
entries from ``benchmarks/migration_map/`` (all ``[[rows]]`` plus
``[[internal_writes]]``) grouped by ``(kind, mesa_source_module)`` using
``n_h = min(N_h, max(2, round(0.3 * sqrt(N_h))))`` and seed ``20060200``
(``#2006``). Provides Markdown pre-registration output, JSON manifest export,
fail-closed result validation, and Markdown result rendering.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import io
import json
import math
import pathlib
import random
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.migrate import schema, store
from spyres.testing.inventory import merge_registries

DEFAULT_SEED: int = 20060200
ALLOCATION_COEFF: float = 0.3
MIN_PER_STRATUM: int = 2
MANIFEST_SCHEMA_VERSION: int = 1
VALID_VERDICTS: frozenset[str] = frozenset(
    {"agree", "partial_check", "departure", "map_inaccuracy"}
)
_SORTED_VERDICTS: tuple[str, ...] = (
    "agree",
    "partial_check",
    "departure",
    "map_inaccuracy",
)
_VERDICT_DISPLAY: Mapping[str, str] = {
    "agree": "agree",
    "partial_check": "partial check",
    "departure": "departure",
    "map_inaccuracy": "map_inaccuracy",
}


@dataclasses.dataclass(frozen=True, slots=True)
class AuditCandidate:
    """Single ``status == "ported"`` row eligible for stratified sampling.

    Attributes:
        kind: Entry category (``control``, ``column``, ``field``, ``hook``,
            ``routine``, or ``internal_write``).
        module: Top-level MESA source directory derived from ``mesa_source``.
        key: Canonical row identifier (``<namelist>::<mesa_name>`` for
            controls, ``site_id`` for internal writes, or ``mesa_name``).
        namelist: Lowercase namelist group (controls and internal writes).
        mesa_name: Raw MESA identifier.
        mesa_source: Upstream MESA ``<path>:<line[-end]>`` citation.
        rust_target: SPYRES Rust target citation.
        python_name: Python API path when populated.
        transform: Transform rule text.
        evidence: Existing evidence token string.
        fortran_type: Declared Fortran type for control rows.
    """

    kind: str
    module: str
    key: str
    namelist: str
    mesa_name: str
    mesa_source: str
    rust_target: str
    python_name: str
    transform: str
    evidence: str
    fortran_type: str = ""

    @property
    def sort_key(self) -> tuple[str, str, str, str]:
        """Deterministic intra-stratum ordering key."""
        return (self.kind, self.module, self.key, self.mesa_source)

    @property
    def stratum(self) -> tuple[str, str]:
        """Stratum key ``(kind, mesa_source_module)``."""
        return (self.kind, self.module)

    def to_dict(self, *, sample_index: int | None = None) -> dict[str, Any]:
        """Serialize this candidate row to a JSON-compatible dictionary."""
        out: dict[str, Any] = {}
        if sample_index is not None:
            out["sample_index"] = sample_index
        out.update(
            {
                "kind": self.kind,
                "module": self.module,
                "key": self.key,
                "namelist": self.namelist,
                "mesa_name": self.mesa_name,
                "mesa_source": self.mesa_source,
                "rust_target": self.rust_target,
                "python_name": self.python_name,
                "transform": self.transform,
                "evidence": self.evidence,
                "fortran_type": self.fortran_type,
            }
        )
        return out


@dataclasses.dataclass(frozen=True, slots=True)
class StratumSummary:
    """Population and sample count for one ``(kind, module)`` stratum."""

    kind: str
    module: str
    population: int
    sample: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize this stratum summary to a JSON-compatible dictionary."""
        return {
            "kind": self.kind,
            "module": self.module,
            "population": self.population,
            "sample": self.sample,
        }


@dataclasses.dataclass(frozen=True, slots=True)
class SamplePlan:
    """Stratified audit sample drawn from a migration-map snapshot."""

    base_sha: str
    seed: int
    population_size: int
    strata: tuple[StratumSummary, ...]
    rows: tuple[AuditCandidate, ...]

    @property
    def sample_size(self) -> int:
        """Total number of sampled rows across all strata."""
        return len(self.rows)

    def to_manifest_dict(self) -> dict[str, Any]:
        """Serialize the full sample plan as a deterministic JSON manifest."""
        return {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "base_sha": self.base_sha,
            "seed": self.seed,
            "allocation_rule": (
                "n_h = min(N_h, max(2, round(0.3 * sqrt(N_h))))"
            ),
            "population_size": self.population_size,
            "sample_size": self.sample_size,
            "stratum_count": len(self.strata),
            "strata": [s.to_dict() for s in self.strata],
            "rows": [
                row.to_dict(sample_index=idx)
                for idx, row in enumerate(self.rows, start=1)
            ],
        }


@dataclasses.dataclass(frozen=True, slots=True)
class AuditResultRow:
    """Validated per-row audit verdict loaded from an audit JSON file."""

    kind: str
    module: str
    key: str
    mesa_source: str
    verdict: str
    upstream_ref: str
    spyres_ref: str
    notes: str = ""

    @property
    def identity_key(self) -> tuple[str, str, str, str]:
        """Canonical identity matching :attr:`AuditCandidate.sort_key`."""
        return (self.kind, self.module, self.key, self.mesa_source)


def extract_mesa_source_module(mesa_source: str) -> str:
    """Return the top-level MESA module prefix from ``mesa_source``."""
    if "/" in mesa_source:
        return mesa_source.split("/", 1)[0]
    head = mesa_source.split(":", 1)[0]
    return head or "unknown"


def compute_stratum_allocation(population: int) -> int:
    """Compute ``n_h = min(N_h, max(2, round(0.3 * sqrt(N_h))))``."""
    if population <= 0:
        return 0
    raw = round(ALLOCATION_COEFF * math.sqrt(population))
    return min(population, max(MIN_PER_STRATUM, raw))


def _resolve_repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


def _resolve_base_sha(repo_root: pathlib.Path, explicit_sha: str) -> str:
    if explicit_sha.strip():
        return explicit_sha.strip()
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--short=9", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return "unknown"


def _list_crate_src_paths(repo_root: pathlib.Path, git_rev: str) -> list[str]:
    ls_proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "ls-tree",
            "-d",
            "--name-only",
            git_rev,
            "crates/",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if ls_proc.returncode != 0:
        detail = (ls_proc.stderr or ls_proc.stdout).strip()
        raise RuntimeError(
            f"git archive {git_rev!r} failed listing crates/: {detail}"
        )
    src_paths: list[str] = []
    for crate_dir in ls_proc.stdout.splitlines():
        candidate = f"{crate_dir}/src"
        chk = subprocess.run(
            [
                "git",
                "-C",
                str(repo_root),
                "cat-file",
                "-e",
                f"{git_rev}:{candidate}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if chk.returncode == 0:
            src_paths.append(candidate)
    return src_paths


def _extract_map_dir_from_git(
    repo_root: pathlib.Path,
    git_rev: str,
    dest_dir: pathlib.Path,
) -> pathlib.Path:
    src_paths = _list_crate_src_paths(repo_root, git_rev)
    archive_paths = [
        "benchmarks/migration_map",
        "benchmarks/dashboard",
        "benchmarks/migration_map_unwired_audit.toml",
        "benchmarks/history_harness",
        *src_paths,
    ]
    archive_path = dest_dir / "migration_map.tar"
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "archive",
            "--format=tar",
            "-o",
            str(archive_path),
            git_rev,
            *archive_paths,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(
            f"git archive {git_rev!r} benchmarks/migration_map failed: {detail}"
        )
    with tarfile.open(archive_path, "r:") as tf:
        tf.extractall(dest_dir, filter="data")
    extracted = dest_dir / "benchmarks" / "migration_map"
    if not extracted.is_dir():
        raise RuntimeError(
            f"git archive {git_rev!r} did not contain benchmarks/migration_map"
        )
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    with (
        contextlib.redirect_stdout(buf_out),
        contextlib.redirect_stderr(buf_err),
    ):
        rc = merge_registries.main(["--repo-root", str(dest_dir), "--write"])
    if rc != 0:
        detail = (buf_err.getvalue() or buf_out.getvalue()).strip()
        raise RuntimeError(
            f"merge_registries failed for archived {git_rev!r}: {detail}"
        )
    return extracted


def collect_ported_candidates(
    repo_root: pathlib.Path,
    *,
    map_dir: pathlib.Path | None = None,
    github_snapshot: pathlib.Path | None = None,
    git_rev: str | None = None,
) -> list[AuditCandidate]:
    """Load all ``status == "ported"`` rows via ``store.load_migration_map``.

    When ``git_rev`` is given and ``map_dir`` is ``None``, archives
    ``benchmarks/migration_map``, ``benchmarks/dashboard``,
    ``benchmarks/migration_map_unwired_audit.toml``,
    ``benchmarks/history_harness``, and ``crates/*/src`` from ``git_rev`` into
    a temporary directory, rebuilds the merged registry files there, and fails
    closed if ``git archive`` or registry merging fails.
    """
    if git_rev is not None and map_dir is None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_root = pathlib.Path(tmp_str)
            extracted_map_dir = _extract_map_dir_from_git(
                repo_root, git_rev, tmp_root
            )
            # Historical git_rev snapshots predate #2102's plot_support field.
            loaded = store.load_migration_map(
                extracted_map_dir,
                repo_root=tmp_root,
                github_snapshot=github_snapshot,
                require_plot_support=False,
            )
    else:
        target_map_dir = (
            map_dir
            if map_dir is not None
            else repo_root / "benchmarks" / "migration_map"
        )
        loaded = store.load_migration_map(
            target_map_dir,
            repo_root=repo_root,
            github_snapshot=github_snapshot,
        )
    candidates: list[AuditCandidate] = []
    for entry in loaded.entries:
        if entry.status != schema.MigrationStatus.PORTED:
            continue
        key = (
            f"{entry.namelist}::{entry.mesa_name}"
            if entry.kind == schema.EntryKind.CONTROL and entry.namelist
            else entry.mesa_name
        )
        candidates.append(
            AuditCandidate(
                kind=entry.kind.value,
                module=extract_mesa_source_module(entry.mesa_source),
                key=key,
                namelist=entry.namelist,
                mesa_name=entry.mesa_name,
                mesa_source=entry.mesa_source,
                rust_target=entry.rust_target,
                python_name=entry.python_name,
                transform=entry.transform,
                evidence=entry.evidence,
                fortran_type=entry.fortran_type,
            )
        )
    for iw in loaded.internal_writes:
        if iw.status != schema.MigrationStatus.PORTED:
            continue
        candidates.append(
            AuditCandidate(
                kind="internal_write",
                module=extract_mesa_source_module(iw.mesa_source),
                key=iw.site_id,
                namelist=iw.namelist,
                mesa_name=iw.mesa_name,
                mesa_source=iw.mesa_source,
                rust_target=iw.rust_target,
                python_name="",
                transform="",
                evidence=iw.evidence,
            )
        )
    return candidates


def draw_stratified_sample(
    candidates: Sequence[AuditCandidate],
    *,
    seed: int = DEFAULT_SEED,
    base_sha: str = "unknown",
) -> SamplePlan:
    """Draw a deterministic stratified sample without replacement."""
    grouped: dict[tuple[str, str], list[AuditCandidate]] = (
        collections.defaultdict(list)
    )
    for row in candidates:
        grouped[row.stratum].append(row)

    rng = random.Random(seed)
    strata: list[StratumSummary] = []
    drawn: list[AuditCandidate] = []
    for stratum in sorted(grouped):
        pool = sorted(grouped[stratum], key=lambda item: item.sort_key)
        n_pop = len(pool)
        n_draw = compute_stratum_allocation(n_pop)
        picked = rng.sample(pool, n_draw)
        picked.sort(key=lambda item: item.sort_key)
        strata.append(
            StratumSummary(
                kind=stratum[0],
                module=stratum[1],
                population=n_pop,
                sample=n_draw,
            )
        )
        drawn.extend(picked)

    return SamplePlan(
        base_sha=base_sha,
        seed=seed,
        population_size=len(candidates),
        strata=tuple(strata),
        rows=tuple(drawn),
    )


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_design_markdown(plan: SamplePlan) -> str:
    """Render the pre-registration Markdown summary for a sample plan."""
    by_kind_n: collections.Counter[str] = collections.Counter()
    by_kind_pop: collections.Counter[str] = collections.Counter()
    for st in plan.strata:
        by_kind_pop[st.kind] += st.population
        by_kind_n[st.kind] += st.sample

    lines: list[str] = [
        "## V2-R8 Pre-Registered Audit Sample (`#2006`)",
        "",
        f"- **Base revision:** `{plan.base_sha}`",
        f"- **PRNG seed:** `{plan.seed}` (Python stdlib `random.Random`)",
        (
            '- **Population:** all `status == "ported"` rows across '
            "`benchmarks/migration_map/` (`[[rows]]` and `[[internal_writes]]`)"
        ),
        (
            "- **Strata:** `(kind, mesa_source_module)` pairs "
            f"(`{len(plan.strata)}` strata)"
        ),
        (
            "- **Allocation rule:** "
            "`n_h = min(N_h, max(2, round(0.3 * sqrt(N_h))))` "
            "(sampling without replacement per stratum sorted by "
            "`(kind, module, key, mesa_source)`)"
        ),
        (
            f"- **Total drawn:** `{plan.sample_size}` / "
            f"`{plan.population_size}` rows"
        ),
        "",
        "### Totals by Kind",
        "",
        "| Kind | Population (`N`) | Drawn (`n`) |",
        "| :--- | ---: | ---: |",
    ]
    for kind in sorted(by_kind_pop):
        lines.append(f"| `{kind}` | {by_kind_pop[kind]} | {by_kind_n[kind]} |")
    lines.append(
        f"| **Total** | **{plan.population_size}** | **{plan.sample_size}** |"
    )
    lines.extend(
        [
            "",
            f"### Stratum Allocation ({len(plan.strata)} Strata)",
            "",
            "| Kind | Module | `N_h` | `n_h` |",
            "| :--- | :--- | ---: | ---: |",
        ]
    )
    for st in plan.strata:
        lines.append(
            f"| `{st.kind}` | `{st.module}` | {st.population} | {st.sample} |"
        )
    lines.extend(
        [
            "",
            f"### Drawn Sample ({plan.sample_size} Rows)",
            "",
            "| # | Kind | Module | Key / ID | `mesa_source` | `rust_target` |",
            "| ---: | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for idx, row in enumerate(plan.rows, start=1):
        rt_disp = f"`{_md_cell(row.rust_target)}`" if row.rust_target else ""
        lines.append(
            f"| {idx} | `{row.kind}` | `{row.module}` | "
            f"`{_md_cell(row.key)}` | `{_md_cell(row.mesa_source)}` | "
            f"{rt_disp} |"
        )
    lines.append("")
    return "\n".join(lines)


def _require_non_empty_str(
    mapping: Mapping[str, Any],
    field: str,
    *,
    origin: str,
    errors: list[str],
) -> str:
    val = mapping.get(field)
    if not isinstance(val, str) or not val.strip():
        errors.append(f"{origin}: field {field!r} must be a non-empty string")
        return ""
    return val.strip()


def validate_audit_results(
    plan: SamplePlan,
    payload: Any,
) -> tuple[list[AuditResultRow], list[str]]:
    """Validate audit verdict JSON strictly against the drawn sample plan."""
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return ([], ["audit JSON root must be an object"])

    raw_rows = payload.get("results")
    if not isinstance(raw_rows, list):
        return ([], ["audit JSON must contain a 'results' list"])

    expected_by_key = {row.sort_key: row for row in plan.rows}
    seen: set[tuple[str, str, str, str]] = set()
    validated: list[AuditResultRow] = []

    for idx, item in enumerate(raw_rows):
        origin = f"results[{idx}]"
        if not isinstance(item, Mapping):
            errors.append(f"{origin}: entry must be an object")
            continue
        kind = _require_non_empty_str(
            item, "kind", origin=origin, errors=errors
        )
        module = _require_non_empty_str(
            item, "module", origin=origin, errors=errors
        )
        key = _require_non_empty_str(item, "key", origin=origin, errors=errors)
        mesa_source = _require_non_empty_str(
            item, "mesa_source", origin=origin, errors=errors
        )
        verdict = _require_non_empty_str(
            item, "verdict", origin=origin, errors=errors
        )
        upstream_ref = _require_non_empty_str(
            item, "upstream_ref", origin=origin, errors=errors
        )
        spyres_ref = _require_non_empty_str(
            item, "spyres_ref", origin=origin, errors=errors
        )
        notes_raw = item.get("notes", "")
        if not isinstance(notes_raw, str):
            errors.append(f"{origin}: optional field 'notes' must be a string")
            notes = ""
        else:
            notes = notes_raw.strip()

        if verdict and verdict not in VALID_VERDICTS:
            errors.append(
                f"{origin}: invalid verdict {verdict!r}; expected one of "
                f"{list(_SORTED_VERDICTS)}"
            )
        id_key = (kind, module, key, mesa_source)
        if all(id_key):
            if id_key in seen:
                errors.append(f"{origin}: duplicate result for {id_key!r}")
                continue
            seen.add(id_key)
            if id_key not in expected_by_key:
                errors.append(
                    f"{origin}: unexpected row not in sample: {id_key!r}"
                )
                continue
        validated.append(
            AuditResultRow(
                kind=kind,
                module=module,
                key=key,
                mesa_source=mesa_source,
                verdict=verdict,
                upstream_ref=upstream_ref,
                spyres_ref=spyres_ref,
                notes=notes,
            )
        )

    missing = sorted(set(expected_by_key) - seen)
    for id_key in missing:
        errors.append(f"missing result for sampled row {id_key!r}")

    if errors:
        return ([], errors)
    validated.sort(key=lambda item: item.identity_key)
    return (validated, [])


def render_results_markdown(
    plan: SamplePlan,
    results: Sequence[AuditResultRow],
) -> str:
    """Render validated per-row audit results and stratum summary tables."""
    total_counts: collections.Counter[str] = collections.Counter(
        r.verdict for r in results
    )
    by_stratum: dict[tuple[str, str], collections.Counter[str]] = (
        collections.defaultdict(collections.Counter)
    )
    for row in results:
        by_stratum[(row.kind, row.module)][row.verdict] += 1

    partial_count = total_counts.get("partial_check", 0)
    lines: list[str] = [
        "## V2-R8 Audit Results (`#2006`)",
        "",
        f"- **Base revision:** `{plan.base_sha}`",
        f"- **Seed:** `{plan.seed}`",
        f"- **Sample evaluated:** `{len(results)}` / `{plan.population_size}`",
        (
            "- **Totals:** "
            + ", ".join(
                f"`{_VERDICT_DISPLAY[v]}` = {total_counts.get(v, 0)}"
                for v in _SORTED_VERDICTS
            )
        ),
        (
            "- **Reading depth:** `agree` rows were checked line by line "
            "against MESA `26.4.1` and SPYRES, while `partial check` rows "
            f"(`{partial_count}`) were checked on entry guards, core branches, "
            "constants, sampled table values, or key formulas rather than line "
            "by line across every tail branch."
        ),
        "",
        "### Summary by Stratum",
        "",
        (
            "| Kind | Module | `n_h` | "
            + " | ".join(f"`{_VERDICT_DISPLAY[v]}`" for v in _SORTED_VERDICTS)
            + " |"
        ),
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st in plan.strata:
        sc = by_stratum[(st.kind, st.module)]
        counts_cols = " | ".join(str(sc.get(v, 0)) for v in _SORTED_VERDICTS)
        lines.append(
            f"| `{st.kind}` | `{st.module}` | {st.sample} | {counts_cols} |"
        )
    lines.extend(
        [
            "",
            f"### Per-Row Verdicts ({len(results)} Rows)",
            "",
            (
                "| # | Kind | Module | Key / ID | Verdict | `upstream_ref` | "
                "`spyres_ref` | Notes |"
            ),
            "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for idx, row in enumerate(results, start=1):
        lines.append(
            f"| {idx} | `{row.kind}` | `{row.module}` | "
            f"`{_md_cell(row.key)}` | `{_VERDICT_DISPLAY[row.verdict]}` | "
            f"`{_md_cell(row.upstream_ref)}` | "
            f"`{_md_cell(row.spyres_ref)}` | {_md_cell(row.notes)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _write_or_print(text: str, output_path: pathlib.Path | None) -> None:
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Pre-register, validate, and render the stratified audit sample "
            "of status == 'ported' migration-map rows (#2006)."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=None,
        help="SPYRES repository root (defaults to checkout root).",
    )
    parser.add_argument(
        "--map-dir",
        type=pathlib.Path,
        default=None,
        help="Migration-map fragment directory.",
    )
    parser.add_argument(
        "--github-snapshot",
        type=pathlib.Path,
        default=None,
        help="Optional explicit offline GitHub snapshot JSON path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"PRNG seed for stratified sampling (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--base-sha",
        type=str,
        default="",
        help="Explicit base revision SHA for rendered Markdown/manifest.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Optional output path for --design-md or --render-results.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--design-md",
        action="store_true",
        help="Emit Markdown pre-registration design and all drawn row keys.",
    )
    mode.add_argument(
        "--write-manifest",
        type=pathlib.Path,
        default=None,
        help="Write deterministic JSON sample manifest to the given path.",
    )
    mode.add_argument(
        "--render-results",
        type=pathlib.Path,
        default=None,
        help="Validate and render per-row Markdown results from audit JSON.",
    )
    mode.add_argument(
        "--check",
        type=pathlib.Path,
        default=None,
        help="Validate schema and coverage of audit JSON against the sample.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning ``0`` on success and ``1`` on failure."""
    args = build_parser().parse_args(argv)
    repo_root = (
        args.repo_root.resolve()
        if args.repo_root is not None
        else _resolve_repo_root()
    )
    base_sha = _resolve_base_sha(repo_root, args.base_sha)
    explicit_git_rev = (
        args.base_sha.strip()
        if args.base_sha.strip() and args.map_dir is None
        else None
    )
    try:
        candidates = collect_ported_candidates(
            repo_root,
            map_dir=args.map_dir,
            github_snapshot=args.github_snapshot,
            git_rev=explicit_git_rev,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    plan = draw_stratified_sample(
        candidates,
        seed=args.seed,
        base_sha=base_sha,
    )

    if args.design_md:
        _write_or_print(render_design_markdown(plan), args.output)
        return 0

    if args.write_manifest is not None:
        manifest_text = (
            json.dumps(plan.to_manifest_dict(), indent=2, sort_keys=False)
            + "\n"
        )
        args.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.write_manifest.write_text(manifest_text, encoding="utf-8")
        return 0

    audit_path: pathlib.Path = (
        args.render_results if args.render_results is not None else args.check
    )
    try:
        payload = json.loads(audit_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: failed to read {audit_path}: {exc}", file=sys.stderr)
        return 1

    validated, errors = validate_audit_results(plan, payload)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    if args.render_results is not None:
        _write_or_print(render_results_markdown(plan, validated), args.output)
    else:
        print(
            f"Audit results check OK: {len(validated)} / "
            f"{plan.population_size} rows across {len(plan.strata)} strata."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
