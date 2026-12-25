# SPDX-License-Identifier: GPL-3.0-or-later
"""TOML case manifest and declared known-gaps loader for history comparisons.

Defines the schema for ``benchmarks/history_harness/case_manifest.toml`` and
``benchmarks/history_harness/known_gaps.toml``, covering the 106 upstream test
cases of MESA release ``26.4.1`` (``90 star``, ``8 binary``, ``8 astero``).
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import tomllib
from typing import Any, Literal

from spyres.data import fetch
from spyres.testing.compare import artifact_compare
from spyres.testing.harness import regenerated_inputs

SuiteName = Literal["star", "binary", "astero"]
ReferenceStatus = Literal[
    "no_reference_yet",
    "interim_0b2e6bb",
    "mesa_26_4_1",
    "mesa_26_4_1_artifact",
]
ReferenceRatesCache = Literal["warm", "cold"]

VALID_SUITES: tuple[str, ...] = ("star", "binary", "astero")
VALID_REFERENCE_STATUSES: tuple[str, ...] = (
    "no_reference_yet",
    "interim_0b2e6bb",
    "mesa_26_4_1",
    "mesa_26_4_1_artifact",
)
VALID_REFERENCE_RATES_CACHES: tuple[str, ...] = ("warm", "cold")
_ISSUE_RE = re.compile(r"^#[1-9][0-9]*$")
_DEFAULT_STAR_FINAL_TOLERANCES: dict[str, float] = {
    "rel_star_age": 0.001,
    "log_L": 0.001,
    "log_Teff": 0.0005,
    "log_R": 0.001,
    "log_center_T": 0.001,
    "log_center_Rho": 0.002,
}
_DEFAULT_STAR_TRACK_TOLERANCES: dict[str, float] = {
    "log_L": 0.005,
    "log_Teff": 0.002,
    "log_R": 0.005,
    "log_center_T": 0.002,
    "log_center_Rho": 0.005,
}


def repo_root() -> pathlib.Path:
    """Return the repository root directory relative to this module.

    Returns:
        Resolved repository root ``pathlib.Path`` when running from a source
        checkout, or the current working directory otherwise.
    """
    candidate = pathlib.Path(__file__).resolve().parents[4]
    if (candidate / "benchmarks" / "history_harness").is_dir():
        return candidate
    return pathlib.Path.cwd()


def default_manifest_path() -> pathlib.Path:
    """Return the default ``case_manifest.toml`` path.

    Returns:
        Path to ``benchmarks/history_harness/case_manifest.toml``.
    """
    return repo_root() / "benchmarks" / "history_harness" / "case_manifest.toml"


def default_known_gaps_path() -> pathlib.Path:
    """Return the default ``known_gaps.toml`` path.

    Returns:
        Path to ``benchmarks/history_harness/known_gaps.toml``.
    """
    return repo_root() / "benchmarks" / "history_harness" / "known_gaps.toml"


@dataclasses.dataclass(frozen=True)
class DepartureSpec:
    """Documented intentional or pending departure attached to a case.

    Attributes:
        issue: Linked GitHub issue reference formatted as ``#<number>``.
        rationale: Brief explanation of the departure and upstream mechanism.
    """

    issue: str
    rationale: str


_VALID_GAP_KINDS: frozenset[str] = frozenset(
    {"", "tolerance_pass", "diverged", "artifact", "photo_restart"}
)


@dataclasses.dataclass(frozen=True)
class KnownGapSpec:
    """Declared known gap for a failing or non-bit-identical upstream case.

    Attributes:
        suite: Upstream test suite (``"star"``, ``"binary"``, or ``"astero"``).
        case: Upstream test-case directory name.
        issue: Linked open GitHub issue formatted as ``#<number>``.
        reason: Concise statement of missing physics or divergence mechanism.
        cluster: Optional root-cause cluster slug from Stream S/T triage.
        cluster_issue: Optional parent cluster issue tag formatted as
            ``#<number>``.
        gap_kind: Optional classification (``"tolerance_pass"``,
            ``"diverged"``, ``"artifact"``, ``"photo_restart"``, or empty
            string).
    """

    suite: SuiteName
    case: str
    issue: str
    reason: str
    cluster: str = ""
    cluster_issue: str = ""
    gap_kind: str = ""


@dataclasses.dataclass(frozen=True)
class CaseManifestEntry:
    """Manifest specification for a single upstream MESA ``26.4.1`` case.

    Attributes:
        suite: Upstream test suite (``"star"``, ``"binary"``, or ``"astero"``).
        case: Upstream test-case directory name.
        reference_status: Availability and provenance of stored reference data
            (``"no_reference_yet"``, ``"interim_0b2e6bb"``, or
            ``"mesa_26_4_1"``, or ``"mesa_26_4_1_artifact"`` for a case that
            takes zero steps and is judged by its ``artifact`` table, ``#606``).
        reference_path: Path relative to the fetched ``mesa_histories`` cache or
            repository root to the stored reference file (empty string when
            ``reference_status == "no_reference_yet"``).
        required_termination: Expected upstream termination code string (may
            contain ``|``-separated accepted alternatives when upstream sets
            ``required_termination_code_string(1..N)``).
        independent_var: Monotonic coordinate column name for track comparison
            (for example ``"star_age"`` in yr, ``"age"`` in yr, or
            ``"model_number"``).
        final_tolerances: Mapping from column name (or ``"rel_<xcol>"``) to
            maximum allowed absolute (or relative) difference at termination.
        track_tolerances: Mapping from column name to maximum allowed absolute
            deviation across the interpolated common track overlap.
        pr_ci: Whether the case belongs to the fast per-pull-request CI subset.
        uses_pulsation_scaffolding: True when the case currently relies on the
            in-house pulsation solver rather than ported GYRE or ADIPLS; such
            cases cannot count as passing under ``notes/SCOPE.md``.
        scaffolding_issue: Linked ``#<number>`` issue when
            ``uses_pulsation_scaffolding`` is True.
        uses_library_extras: True if a case dispatches per-case test hooks
            inside library crates rather than test-side ``extras_factory``
            callbacks (deprecated gate retained for manifest schema stability;
            ``False`` for all cases after ``#148``).
        library_extras_issue: Optional ``#<number>`` issue when
            ``uses_library_extras`` is True.
        extras_status: Status of the case's upstream extras logic from
            ``extras_status.toml`` (``"ported"``, ``"stock"``, ``"unported"``,
            or ``""`` when no ledger sits next to the manifest). An
            ``"unported"`` case runs without its upstream extras logic and
            never counts as passing.
        extras_issue: ``#<number>`` issue owning the port when
            ``extras_status`` is ``"unported"``.
        extras_factory: Optional ``"module:callable"`` path returning test-side
            extras handlers for the case.
        departures: Tuple of documented ``DepartureSpec`` items.
        track_reference_dir: Path to the per-track ``astero`` search references
            (``runs/astero/<case>/tracks`` in ``mesa-histories-v4``, holding
            full 53-column ``track_0001.data``, ``track_0002.data``, ...),
            because ``LOGS/history.data`` keeps only the last track (``#430``).
            Empty when the case is compared against ``reference_path`` alone.
        artifact: Optional ``[cases.artifact]`` declaration for a case with
            no history (``#606``). It is judged in place of the history
            comparison when ``reference_status`` is
            ``"mesa_26_4_1_artifact"``; with ``"no_reference_yet"`` the
            comparison is reported but the verdict does not use it.
        regenerated_inputs: Upstream case files replaced by models
            regenerated with MESA ``26.4.1`` (``[[cases.regenerated_inputs]]``,
            ``#866``); empty for the shipped inputs.
        data_bundles: Names of the on-demand data bundles
            (``src/spyres/data/bundles.toml``) the case reads, such as the
            OP monochromatic opacity data that upstream locates through an
            environment variable; empty for a case that needs only the
            default bundles.
        full_chain_bundle: Optional on-demand full-chain reference bundle
            name used when running the harness with ``--full-stages``
            (``#2210``); empty when the case has no separate full-chain
            bundle.
        max_rss_gb: Resident-memory ceiling (``GB``) the case needs when it
            is above a run's ``--max-rss-gb``. Under ``--case-rss-ceilings``
            such a case runs with that ceiling and with no other case at the
            same time; otherwise, and when ``None``, it keeps the run's.
        reference_rates_cache: MESA ``26.4.1`` reference rate-table cache state
            (``"warm"`` or ``"cold"``, ``#1656``) that the harness reproduces
            in a scoped ``SPYRES_RATES_CACHE`` directory.
    """

    suite: SuiteName
    case: str
    reference_status: ReferenceStatus
    reference_path: str
    required_termination: str
    independent_var: str
    final_tolerances: dict[str, float]
    track_tolerances: dict[str, float]
    pr_ci: bool = False
    uses_pulsation_scaffolding: bool = False
    scaffolding_issue: str = ""
    uses_library_extras: bool = False
    library_extras_issue: str = ""
    extras_factory: str = ""
    extras_status: str = ""
    extras_issue: str = ""
    departures: tuple[DepartureSpec, ...] = ()
    track_reference_dir: str = ""
    artifact: artifact_compare.ArtifactSpec | None = None
    regenerated_inputs: tuple[regenerated_inputs.RegeneratedInput, ...] = ()
    data_bundles: tuple[str, ...] = ()
    full_chain_bundle: str = ""
    max_rss_gb: float | None = None
    reference_rates_cache: ReferenceRatesCache = "warm"
    component_independent_var: str = "star_age"
    component_final_tolerances: dict[str, float] = dataclasses.field(
        default_factory=lambda: dict(_DEFAULT_STAR_FINAL_TOLERANCES)
    )
    component_track_tolerances: dict[str, float] = dataclasses.field(
        default_factory=lambda: dict(_DEFAULT_STAR_TRACK_TOLERANCES)
    )

    @property
    def key(self) -> tuple[str, str]:
        """Return the ``(suite, case)`` lookup key."""
        return (self.suite, self.case)

    def component_spec(
        self,
        component_name: str,
        reference_path: str = "",
    ) -> CaseManifestEntry:
        """Build the stellar tolerance spec for a binary ``LOGS{1,2}`` track."""
        return CaseManifestEntry(
            suite="star",
            case=f"{self.case}/{component_name}",
            reference_status=self.reference_status,
            reference_path=reference_path,
            required_termination=self.required_termination,
            independent_var=self.component_independent_var,
            final_tolerances=dict(self.component_final_tolerances),
            track_tolerances=dict(self.component_track_tolerances),
        )


@dataclasses.dataclass(frozen=True)
class HarnessManifest:
    """Validated collection of upstream MESA ``26.4.1`` case specifications.

    Attributes:
        mesa_release: Pinned upstream MESA release tag (``"26.4.1"``).
        zenodo_record: Zenodo archive identifier for the pinned release.
        cases: Tuple of ``CaseManifestEntry`` records in canonical order.
        extras_factory: Optional default ``"module:callable"`` spec resolving
            test-side extras handlers.
    """

    mesa_release: str
    zenodo_record: str
    cases: tuple[CaseManifestEntry, ...]
    extras_factory: str = ""

    def by_key(self) -> dict[tuple[str, str], CaseManifestEntry]:
        """Return a dictionary mapping ``(suite, case)`` to its entry.

        Returns:
            Dictionary keyed by ``(suite, case)``.
        """
        return {entry.key: entry for entry in self.cases}


def _validate_issue_ref(issue: str, context: str) -> str:
    cleaned = issue.strip()
    if not _ISSUE_RE.match(cleaned):
        msg = f"{context}: invalid issue reference {issue!r} (expected '#N')"
        raise ValueError(msg)
    return cleaned


def _parse_tol_map(
    raw: dict[str, Any] | None,
    base: dict[str, float],
    context: str,
) -> dict[str, float]:
    merged = dict(base)
    if raw is None:
        return merged
    for col, val in raw.items():
        fval = float(val)
        if fval <= 0.0:
            msg = f"{context}: tolerance for {col!r} must be positive ({fval})"
            raise ValueError(msg)
        merged[str(col)] = fval
    return merged


def _parse_data_bundles(
    raw: Any, known: frozenset[str], context: str
) -> tuple[str, ...]:
    """Validate a case's ``data_bundles`` against the on-demand bundles.

    Every other bundle is installed by the default fetch, so only an
    on-demand bundle (``on_demand = true`` in ``bundles.toml``) is named.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(n, str) for n in raw):
        raise ValueError(f"{context}: data_bundles must be a list of names")
    names = tuple(n.strip() for n in raw)
    unknown = sorted(set(names) - known)
    if unknown:
        raise ValueError(
            f"{context}: data_bundles {unknown} are not on-demand bundles"
        )
    if len(set(names)) != len(names):
        raise ValueError(f"{context}: data_bundles repeats a name")
    return names


def _parse_full_chain_bundle(
    raw: Any, known: frozenset[str], context: str
) -> str:
    """Validate an optional ``full_chain_bundle`` on-demand bundle name."""
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError(f"{context}: full_chain_bundle must be a string")
    name = raw.strip()
    if name and name not in known:
        raise ValueError(
            f"{context}: full_chain_bundle {name!r} is not an on-demand bundle"
        )
    return name


def _parse_max_rss_gb(raw: Any, context: str) -> float | None:
    """Validate a case's ``max_rss_gb`` (positive, in ``GB``)."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"{context}: max_rss_gb must be a number")
    value = float(raw)
    if not value > 0.0:
        raise ValueError(f"{context}: max_rss_gb must be positive ({value})")
    return value


EXTRAS_STATUS_FILENAME = "extras_status.toml"
_EXTRAS_STATUSES = ("ported", "stock", "unported")


def _load_extras_status(
    manifest_dir: pathlib.Path,
) -> dict[tuple[str, str], tuple[str, str]]:
    """Load ``extras_status.toml`` from the manifest directory when present.

    Args:
        manifest_dir: Directory holding ``case_manifest.toml``.

    Returns:
        Mapping from ``(suite, case)`` to ``(status, issue)``; empty when the
        ledger file does not exist.

    Raises:
        ValueError: If a row has an unknown status or an ``"unported"`` row
            lacks a ``#<number>`` issue.
    """
    ledger_path = manifest_dir / EXTRAS_STATUS_FILENAME
    if not ledger_path.is_file():
        return {}
    with ledger_path.open("rb") as fh:
        rows = tomllib.load(fh).get("cases", [])
    out: dict[tuple[str, str], tuple[str, str]] = {}
    for row in rows:
        key = (str(row["suite"]), str(row["case"]))
        status = str(row.get("status", ""))
        issue = str(row.get("issue", "")).strip()
        ctx = f"{EXTRAS_STATUS_FILENAME}: {key[0]}/{key[1]}"
        if status not in _EXTRAS_STATUSES:
            raise ValueError(f"{ctx}: unknown status {status!r}")
        if status == "unported" and not re.fullmatch(r"#\d+", issue):
            raise ValueError(f"{ctx}: unported extras need a '#<number>' issue")
        out[key] = (status, issue)
    return out


def load_case_manifest(
    path: pathlib.Path | str | None = None,
) -> HarnessManifest:
    """Load and validate ``case_manifest.toml``.

    Args:
        path: Optional path to ``case_manifest.toml``. Defaults to
            ``default_manifest_path()``.

    Returns:
        Validated ``HarnessManifest`` instance.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If any suite, status, tolerance, issue link, data
            bundle name, memory ceiling, or duplicate case entry is invalid.
    """
    manifest_path = (
        default_manifest_path() if path is None else pathlib.Path(path)
    )
    with manifest_path.open("rb") as fh:
        data = tomllib.load(fh)

    extras_ledger = _load_extras_status(manifest_path.parent)
    on_demand = frozenset(
        b.name for b in fetch.load_bundles_manifest()[2] if b.on_demand
    )

    meta = data.get("metadata", {})
    mesa_release = str(meta.get("mesa_release", ""))
    zenodo_record = str(meta.get("zenodo_record", ""))
    if not mesa_release:
        raise ValueError(f"{manifest_path}: missing metadata.mesa_release")

    defaults_raw = data.get("defaults", {})
    global_extras_factory = str(defaults_raw.get("extras_factory", "")).strip()
    suite_defaults: dict[
        str,
        tuple[str, dict[str, float], dict[str, float], bool, str, str, str],
    ] = {}
    for s_name in VALID_SUITES:
        s_block = defaults_raw.get(s_name, {})
        xcol = str(s_block.get("independent_var", "star_age"))
        ftol = _parse_tol_map(
            s_block.get("final_tolerances"),
            {},
            f"defaults.{s_name}.final_tolerances",
        )
        ttol = _parse_tol_map(
            s_block.get("track_tolerances"),
            {},
            f"defaults.{s_name}.track_tolerances",
        )
        def_lib_ext = bool(s_block.get("uses_library_extras", False))
        def_lib_iss = str(s_block.get("library_extras_issue", "")).strip()
        if def_lib_ext:
            def_lib_iss = _validate_issue_ref(
                def_lib_iss, f"defaults.{s_name}.library_extras_issue"
            )
        def_ext_factory = str(
            s_block.get("extras_factory", global_extras_factory)
        ).strip()
        def_rates_cache = str(
            s_block.get("reference_rates_cache", "warm")
        ).strip()
        if def_rates_cache not in VALID_REFERENCE_RATES_CACHES:
            raise ValueError(
                f"defaults.{s_name}: invalid reference_rates_cache "
                f"{def_rates_cache!r}"
            )
        suite_defaults[s_name] = (
            xcol,
            ftol,
            ttol,
            def_lib_ext,
            def_lib_iss,
            def_ext_factory,
            def_rates_cache,
        )

    raw_cases = data.get("cases", [])
    if not raw_cases:
        raise ValueError(f"{manifest_path}: 'cases' list cannot be empty")

    entries: list[CaseManifestEntry] = []
    seen: set[tuple[str, str]] = set()
    for raw in raw_cases:
        suite = str(raw.get("suite", "")).strip()
        case = str(raw.get("case", "")).strip()
        ctx = f"{suite}/{case}"
        if suite not in VALID_SUITES:
            raise ValueError(f"{ctx}: unknown suite {suite!r}")
        if not case:
            raise ValueError(f"{manifest_path}: empty case name in {raw!r}")
        if (suite, case) in seen:
            raise ValueError(f"{ctx}: duplicate manifest entry")
        seen.add((suite, case))

        ref_status = str(raw.get("reference_status", "")).strip()
        if ref_status not in VALID_REFERENCE_STATUSES:
            raise ValueError(f"{ctx}: invalid reference_status {ref_status!r}")
        ref_path = str(raw.get("reference_path", "")).strip()
        if ref_status == "no_reference_yet" and ref_path:
            raise ValueError(
                f"{ctx}: reference_path must be empty when status is "
                "no_reference_yet"
            )
        if ref_status != "no_reference_yet" and not ref_path:
            raise ValueError(
                f"{ctx}: reference_path required for status {ref_status!r}"
            )

        req_term = str(raw.get("required_termination", "")).strip()
        if not req_term:
            raise ValueError(f"{ctx}: required_termination cannot be empty")

        (
            def_x,
            def_ftol,
            def_ttol,
            def_lib_ext,
            def_lib_iss,
            def_ext_factory,
            def_rates_cache,
        ) = suite_defaults[suite]
        inherit_defaults = bool(raw.get("inherit_default_tolerances", True))
        base_ftol = def_ftol if inherit_defaults else {}
        base_ttol = def_ttol if inherit_defaults else {}
        xcol = str(raw.get("independent_var", def_x)).strip()
        ftol = _parse_tol_map(
            raw.get("final_tolerances"), base_ftol, f"{ctx}.final_tolerances"
        )
        ttol = _parse_tol_map(
            raw.get("track_tolerances"), base_ttol, f"{ctx}.track_tolerances"
        )

        uses_scaff = bool(raw.get("uses_pulsation_scaffolding", False))
        scaff_issue = str(raw.get("scaffolding_issue", "")).strip()
        if uses_scaff:
            scaff_issue = _validate_issue_ref(
                scaff_issue, f"{ctx}.scaffolding_issue"
            )

        uses_lib_ext = bool(raw.get("uses_library_extras", def_lib_ext))
        lib_ext_issue = str(
            raw.get("library_extras_issue", def_lib_iss)
        ).strip()
        if uses_lib_ext:
            lib_ext_issue = _validate_issue_ref(
                lib_ext_issue, f"{ctx}.library_extras_issue"
            )

        deps: list[DepartureSpec] = []
        for dep in raw.get("departures", []):
            d_issue = _validate_issue_ref(
                str(dep.get("issue", "")), f"{ctx}.departures"
            )
            d_rat = str(dep.get("rationale", "")).strip()
            if not d_rat:
                raise ValueError(f"{ctx}: departure {d_issue} lacks rationale")
            deps.append(DepartureSpec(issue=d_issue, rationale=d_rat))

        extras_factory = str(raw.get("extras_factory", def_ext_factory)).strip()
        track_ref_dir = str(raw.get("track_reference_dir", "")).strip()
        artifact_raw = raw.get("artifact")
        artifact = (
            artifact_compare.parse_spec(artifact_raw, ctx)
            if artifact_raw is not None
            else None
        )
        if ref_status == "mesa_26_4_1_artifact" and (
            artifact is None or ref_path != artifact.reference
        ):
            raise ValueError(
                f"{ctx}: status 'mesa_26_4_1_artifact' needs an artifact "
                "table whose reference equals reference_path"
            )
        if artifact is not None and ref_status not in (
            "no_reference_yet",
            "mesa_26_4_1_artifact",
        ):
            raise ValueError(
                f"{ctx}: an artifact table needs status 'no_reference_yet' "
                "or 'mesa_26_4_1_artifact'"
            )
        if track_ref_dir and (suite != "astero" or ref_status != "mesa_26_4_1"):
            raise ValueError(
                f"{ctx}: track_reference_dir needs suite 'astero' and "
                "reference_status 'mesa_26_4_1'"
            )
        regen = regenerated_inputs.parse_regenerated_inputs(
            raw.get("regenerated_inputs"), ctx
        )
        star_x, star_ftol, star_ttol, _, _, _, _ = suite_defaults["star"]
        comp_ftol = _parse_tol_map(
            raw.get("component_final_tolerances"),
            star_ftol,
            f"{ctx}.component_final_tolerances",
        )
        comp_ttol = _parse_tol_map(
            raw.get("component_track_tolerances"),
            star_ttol,
            f"{ctx}.component_track_tolerances",
        )

        ref_rates_cache = str(
            raw.get("reference_rates_cache", def_rates_cache)
        ).strip()
        if ref_rates_cache not in VALID_REFERENCE_RATES_CACHES:
            raise ValueError(
                f"{ctx}: invalid reference_rates_cache {ref_rates_cache!r}"
            )
        entries.append(
            CaseManifestEntry(
                suite=suite,  # type: ignore[arg-type]
                case=case,
                reference_status=ref_status,  # type: ignore[arg-type]
                reference_path=ref_path,
                required_termination=req_term,
                independent_var=xcol,
                final_tolerances=ftol,
                track_tolerances=ttol,
                pr_ci=bool(raw.get("pr_ci", False)),
                uses_pulsation_scaffolding=uses_scaff,
                scaffolding_issue=scaff_issue,
                uses_library_extras=uses_lib_ext,
                library_extras_issue=lib_ext_issue,
                extras_factory=extras_factory,
                extras_status=extras_ledger.get((suite, case), ("", ""))[0],
                extras_issue=extras_ledger.get((suite, case), ("", ""))[1],
                departures=tuple(deps),
                track_reference_dir=track_ref_dir,
                artifact=artifact,
                regenerated_inputs=regen,
                data_bundles=_parse_data_bundles(
                    raw.get("data_bundles"), on_demand, ctx
                ),
                full_chain_bundle=_parse_full_chain_bundle(
                    raw.get("full_chain_bundle"), on_demand, ctx
                ),
                max_rss_gb=_parse_max_rss_gb(raw.get("max_rss_gb"), ctx),
                reference_rates_cache=ref_rates_cache,  # type: ignore[arg-type]
                component_independent_var=star_x,
                component_final_tolerances=comp_ftol,
                component_track_tolerances=comp_ttol,
            )
        )

    return HarnessManifest(
        mesa_release=mesa_release,
        zenodo_record=zenodo_record,
        cases=tuple(entries),
        extras_factory=global_extras_factory,
    )


def load_known_gaps(
    path: pathlib.Path | str | None = None,
) -> dict[tuple[str, str], KnownGapSpec]:
    """Load and validate ``known_gaps.toml``.

    Args:
        path: Optional path to ``known_gaps.toml``. Defaults to
            ``default_known_gaps_path()``.

    Returns:
        Dictionary mapping ``(suite, case)`` to its ``KnownGapSpec``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If any gap lacks a valid ``#<number>`` issue link or reason.
    """
    gaps_path = (
        default_known_gaps_path() if path is None else pathlib.Path(path)
    )
    with gaps_path.open("rb") as fh:
        data = tomllib.load(fh)

    out: dict[tuple[str, str], KnownGapSpec] = {}
    for raw in data.get("gaps", []):
        suite = str(raw.get("suite", "")).strip()
        case = str(raw.get("case", "")).strip()
        ctx = f"known_gaps:{suite}/{case}"
        if suite not in VALID_SUITES or not case:
            raise ValueError(f"{ctx}: invalid suite or case")
        if (suite, case) in out:
            raise ValueError(f"{ctx}: duplicate known gap entry")
        issue = _validate_issue_ref(str(raw.get("issue", "")), ctx)
        reason = str(raw.get("reason", "")).strip()
        if not reason:
            raise ValueError(f"{ctx}: reason cannot be empty")
        cluster = str(raw.get("cluster", "")).strip()
        raw_cluster_issue = str(raw.get("cluster_issue", "")).strip()
        cluster_issue = (
            _validate_issue_ref(raw_cluster_issue, f"{ctx}.cluster_issue")
            if raw_cluster_issue
            else ""
        )
        gap_kind = str(raw.get("gap_kind", "")).strip()
        if gap_kind not in _VALID_GAP_KINDS:
            raise ValueError(
                f"{ctx}: invalid gap_kind {gap_kind!r}; expected one of "
                "('tolerance_pass', 'diverged', 'artifact', 'photo_restart')"
            )
        out[(suite, case)] = KnownGapSpec(
            suite=suite,  # type: ignore[arg-type]
            case=case,
            issue=issue,
            reason=reason,
            cluster=cluster,
            cluster_issue=cluster_issue,
            gap_kind=gap_kind,
        )
    return out


def _matches_single_termination(req: str, obs: str) -> bool:
    if not req or not obs or obs == "max_steps_cap":
        return False
    if obs == req:
        return True
    if obs.startswith(f"{req}(") and obs.endswith(")"):
        return True
    if "_term=" in obs:
        tail = obs.rsplit("_term=", 1)[1]
        return _matches_single_termination(req, tail)
    if req in ("xtra1", "t_xtra1"):
        return obs in ("xtra1", "t_xtra1")
    return False


def termination_matches(required: str, observed: str) -> bool:
    """Check whether ``observed`` termination satisfies ``required``.

    Supports ``|``-delimited multi-code specifications (corresponding to MESA
    ``required_termination_code_string(1..N)``), species-parameterized codes
    such as ``xa_central_lower_limit(he4)``, and ``astero`` summary suffixes
    ending in ``_term=<code>`` while keeping ``extras_finish_step`` and
    ``extras_check_model`` distinct.

    Args:
        required: Expected upstream termination code(s) from the manifest.
        observed: Observed termination code returned by the tracer.

    Returns:
        True if ``observed`` matches at least one alternative in ``required``
        and is not ``"max_steps_cap"``.
    """
    obs = observed.strip()
    if not obs or obs == "max_steps_cap":
        return False
    for alt in required.split("|"):
        if _matches_single_termination(alt.strip(), obs):
            return True
    return False
