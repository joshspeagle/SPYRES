# SPDX-License-Identifier: GPL-3.0-or-later
"""Wire routine-table entries and offline deferred issues into migration maps.

Synthesizes ``MigrationEntry(kind="routine", ...)`` rows directly from the
dashboard routine table (``port_manifest``, ``routine_inventory.json``,
``port_status_na``, and ``unported_branches.toml``) without duplicating
``port_manifest`` data into ``routines.toml``, and attaches open
deferred-register issues from an offline ``github_snapshot.json`` file.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.migrate import schema

DEFAULT_GITHUB_SNAPSHOT_REL: pathlib.Path = (
    pathlib.Path("benchmarks") / "dashboard" / "github_snapshot.json"
)
DEFAULT_UNWIRED_AUDIT_REL: pathlib.Path = (
    pathlib.Path("benchmarks") / "migration_map_unwired_audit.toml"
)
NONRUNTIME_NOT_APPLICABLE_TEST: str = (
    "test:tests/migrate/test_migration_map_nonruntime.py::"
    "test_not_applicable_rows_accepted_with_no_runtime_effect"
)
UNEVIDENCED_TRACKING_ISSUE: str = "#2058"
MAX_CASE_EVIDENCE_TOKENS: int = 3
_ORACLE_CLAIMS_CACHE: dict[tuple[Any, ...], dict[str, tuple[str, ...]]] = {}
_INVENTORY_REL: pathlib.Path = (
    pathlib.Path("benchmarks") / "dashboard" / "routine_inventory.json"
)
_PORT_MANIFEST_REL: pathlib.Path = (
    pathlib.Path("benchmarks") / "dashboard" / "port_manifest.toml"
)

_EXT_GROUP = r"(?:f90|F90|f|inc|incl|dek|fpp|fypp)"
_FULL_PATH_RE: re.Pattern[str] = re.compile(
    rf"\b([A-Za-z0-9_]+(?:/[A-Za-z0-9_.-]+)+\.{_EXT_GROUP})\b"
)
_FILE_LINE_RE: re.Pattern[str] = re.compile(
    rf"([A-Za-z0-9_./{{}},-]+?\.{_EXT_GROUP}):"
    r"([1-9][0-9]*(?:-[1-9][0-9]*)?(?:\s*,\s*[1-9][0-9]*(?:-[1-9][0-9]*)?)*)"
)
_QUAL_IDENT_RE: re.Pattern[str] = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)\b"
)


@dataclasses.dataclass(frozen=True, slots=True)
class DeferredIssue:
    """Single deferred-register entry read from an offline GitHub snapshot.

    Attributes:
        number: Positive GitHub issue number.
        title: Issue title text containing optional upstream ``file:line`` refs.
        state: Lowercase issue state string (e.g. ``open`` or ``closed``).
        kind: Backlog classification (``upstream-bug`` or ``enhancement``).
        parity_pending: Whether the issue carries the snapshot's
            ``parity_pending`` flag.
        needs_confirmation: Whether the issue carries ``needs-confirmation``.
    """

    number: int
    title: str
    state: str
    kind: str = ""
    parity_pending: bool = False
    needs_confirmation: bool = False

    @property
    def tag(self) -> str:
        """Return canonical ``#NNN`` tracker tag for this issue."""
        return f"#{self.number}"


@dataclasses.dataclass(frozen=True, slots=True)
class RoutineLoadResult:
    """Synthesized routine entries and deferred-issue attachment diagnostics.

    Attributes:
        entries: Tuple of validated :class:`schema.MigrationEntry` routine rows.
        origins: Mapping from ``entry.identity_key`` to routine-table origin
            label.
        deferred_tags_by_key: Mapping from ``entry.identity_key`` to open
            deferred-register ``#NNN`` tags attached from the snapshot.
        deferred_issues_attached: Count of distinct open deferred-register issue
            numbers attached across the synthesized routine entries.
        snapshot_path: Resolved offline GitHub snapshot path, or empty string.
        errors: Deterministic tuple of diagnostic errors, if any.
    """

    entries: tuple[schema.MigrationEntry, ...]
    origins: Mapping[tuple[str, ...], str]
    deferred_tags_by_key: Mapping[tuple[str, ...], tuple[str, ...]]
    deferred_issues_attached: int
    snapshot_path: str
    errors: tuple[str, ...] = ()


def default_github_snapshot(repo_root: pathlib.Path) -> pathlib.Path:
    """Return the default offline GitHub snapshot path under ``repo_root``."""
    return repo_root / DEFAULT_GITHUB_SNAPSHOT_REL


def _has_port_manifest_files(repo_root: pathlib.Path) -> bool:
    manifest_file = repo_root / _PORT_MANIFEST_REL
    manifest_dir = manifest_file.with_suffix("")
    return manifest_file.is_file() or (
        manifest_dir.is_dir() and (manifest_dir / "_metadata.toml").is_file()
    )


def has_routine_table_sources(repo_root: pathlib.Path) -> bool:
    """Return ``True`` when ``repo_root`` contains routine-table inputs."""
    return (repo_root / _INVENTORY_REL).is_file() and _has_port_manifest_files(
        repo_root
    )


def load_open_deferred_issues(
    snapshot_path: pathlib.Path,
) -> tuple[DeferredIssue, ...]:
    """Load open deferred-register issues from an offline GitHub snapshot.

    Reads only the local JSON file at ``snapshot_path`` and never performs any
    network or GitHub CLI calls.

    Args:
        snapshot_path: Path to a JSON file matching ``github_snapshot.json``.

    Returns:
        Deterministic tuple of open :class:`DeferredIssue` entries sorted by
        issue number.

    Raises:
        ValueError: If the snapshot file is missing, unreadable, or malformed.
    """
    try:
        raw_text = snapshot_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"failed to read offline GitHub snapshot {snapshot_path}: {exc}"
        ) from exc

    if not isinstance(payload, Mapping):
        raise ValueError(
            f"malformed GitHub snapshot {snapshot_path}: expected JSON object"
        )
    raw_items = payload.get("deferred_169")
    if not isinstance(raw_items, list):
        raise ValueError(
            f"malformed GitHub snapshot {snapshot_path}: 'deferred_169' must "
            "be a list"
        )

    parsed: dict[int, DeferredIssue] = {}
    for idx, item in enumerate(raw_items):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"malformed GitHub snapshot {snapshot_path}: "
                f"deferred_169[{idx}] must be an object"
            )
        num = item.get("number")
        title = item.get("title")
        state = item.get("state")
        if (
            type(num) is not int
            or num <= 0
            or not isinstance(title, str)
            or not isinstance(state, str)
        ):
            raise ValueError(
                f"malformed GitHub snapshot {snapshot_path}: "
                f"deferred_169[{idx}] requires int 'number' > 0, str 'title', "
                "and str 'state'"
            )
        state_clean = state.strip().lower()
        if state_clean != "open":
            continue
        parsed[num] = DeferredIssue(
            number=num,
            title=title,
            state=state_clean,
            kind=str(item.get("kind", "")),
            parity_pending=bool(item.get("parity_pending", False)),
            needs_confirmation=bool(item.get("needs_confirmation", False)),
        )
    return tuple(parsed[k] for k in sorted(parsed))


def _canonical_id_for_row(
    row: Sequence[Any], all_rows: Sequence[Sequence[Any]]
) -> str:
    name = str(row[0])
    parent = str(row[2])
    base = f"{parent}::{name}" if parent else name
    if name:
        name_low = name.lower()
        parent_low = parent.lower()
        if parent:
            hits = sum(
                1
                for other in all_rows
                if str(other[0]).lower() == name_low
                and str(other[2]).lower() == parent_low
            )
        else:
            hits = sum(
                1 for other in all_rows if str(other[0]).lower() == name_low
            )
        if hits == 1:
            return base
    return f"{base}@{int(row[3])}"


def _own_line_segments(
    routines: Sequence[Sequence[Any]],
) -> list[list[tuple[int, int]]]:
    segments_by_idx: list[list[tuple[int, int]]] = []
    for idx, row in enumerate(routines):
        first = int(row[3])
        last = int(row[4])
        inner = sorted(
            (int(c[3]), int(c[4]))
            for c in routines[idx + 1 :]
            if int(c[3]) <= last and int(c[4]) <= last
        )
        cur = first
        segs: list[tuple[int, int]] = []
        for a, b in inner:
            if a > cur:
                segs.append((cur, a - 1))
            cur = max(cur, b + 1)
        if cur <= last:
            segs.append((cur, last))
        segments_by_idx.append(segs if segs else [(first, last)])
    return segments_by_idx


def _parse_line_spans(spec: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            start_s, end_s = tok.split("-", 1)
            start, end = int(start_s), int(end_s)
            if 1 <= start <= end:
                spans.append((start, end))
        else:
            line = int(tok)
            if line >= 1:
                spans.append((line, line))
    return spans


def _expand_braces(path_token: str) -> list[str]:
    match = re.search(r"\{([^{}]+)\}", path_token)
    if match is None:
        return [path_token]
    prefix = path_token[: match.start()]
    suffix = path_token[match.end() :]
    out: list[str] = []
    for option in match.group(1).split(","):
        out.extend(_expand_braces(f"{prefix}{option.strip()}{suffix}"))
    return out


def _routine_symbol_hits(
    routines: Sequence[Sequence[Any]],
    cids: Sequence[str],
    *,
    qtoks_lower: set[str],
    bare_toks_lower: set[str],
) -> set[int]:
    name_counts: dict[str, int] = {}
    for row in routines:
        rname = str(row[0]).lower()
        if rname:
            name_counts[rname] = name_counts.get(rname, 0) + 1

    hits: set[int] = set()
    for idx, (row, cid) in enumerate(zip(routines, cids, strict=True)):
        rname_low = str(row[0]).lower()
        if not rname_low:
            continue
        if cid.lower() in qtoks_lower:
            hits.add(idx)
            continue
        if ("_" in rname_low or len(rname_low) >= 5) and (
            rname_low in bare_toks_lower
            and (not row[2] or name_counts.get(rname_low, 0) == 1)
        ):
            hits.add(idx)
    return hits


def _resolve_citation_candidates(
    fpath: str,
    *,
    inventory_files: Mapping[str, Mapping[str, Any]],
    by_basename: Mapping[str, list[str]],
    explicit_paths: set[str],
    bare_toks_lower: set[str],
    cids_by_file: Mapping[str, list[str]],
    qtoks_lower: set[str],
) -> list[str]:
    if "/" in fpath:
        return [fpath] if fpath in inventory_files else []

    fpath_low = fpath.lower()
    explicit_matching = [
        p
        for p in sorted(explicit_paths)
        if p in inventory_files and p.rsplit("/", 1)[-1].lower() == fpath_low
    ]
    if explicit_matching:
        return explicit_matching

    cands = list(by_basename.get(fpath_low, ()))
    if len(cands) <= 1:
        return cands

    by_module = [
        c for c in cands if c.split("/", 1)[0].lower() in bare_toks_lower
    ]
    if len(by_module) == 1:
        return by_module

    explicit_dirs = {p.split("/", 1)[0].lower() for p in explicit_paths}
    by_dir = [c for c in cands if c.split("/", 1)[0].lower() in explicit_dirs]
    if len(by_dir) == 1:
        return by_dir

    by_symbol = [
        c
        for c in cands
        if _routine_symbol_hits(
            inventory_files[c].get("routines", ()),
            cids_by_file[c],
            qtoks_lower=qtoks_lower,
            bare_toks_lower=bare_toks_lower,
        )
    ]
    if len(by_symbol) == 1:
        return by_symbol
    return cands


def match_deferred_issues_to_routines(
    issues: Sequence[DeferredIssue],
    inventory_files: Mapping[str, Mapping[str, Any]],
) -> dict[tuple[str, str], tuple[str, ...]]:
    """Match open deferred-register issues by upstream ``file:line``.

    Inspects ``file:line`` citations in each open issue title (matching both
    ``<mesa_subdir>/...:<line[-end]>`` and unambiguous ``<file>:<line[-end]>``
    forms, including comma-separated lines/ranges) and attaches matching issue
    numbers when the cited lines intersect a routine's own lines or when a
    routine symbol in the cited file is named in the issue title.

    Args:
        issues: Sequence of :class:`DeferredIssue` records. Only ``open``
            issues are attached.
        inventory_files: Mapping from ``upstream_path`` to inventory file
            records containing ``routines`` lists.

    Returns:
        Mapping from ``(upstream_path, canonical_routine_id)`` to sorted
        unique ``#NNN`` tracker tags.
    """
    by_basename: dict[str, list[str]] = {}
    own_by_file: dict[str, list[list[tuple[int, int]]]] = {}
    cids_by_file: dict[str, list[str]] = {}
    for up in sorted(inventory_files):
        rec = inventory_files[up]
        routines = rec.get("routines", ())
        by_basename.setdefault(up.rsplit("/", 1)[-1].lower(), []).append(up)
        own_by_file[up] = _own_line_segments(routines)
        cids_by_file[up] = [
            _canonical_id_for_row(row, routines) for row in routines
        ]

    matched_nums: dict[tuple[str, str], set[int]] = {}
    for issue in issues:
        if issue.state.lower() != "open":
            continue
        title = issue.title
        explicit_paths = set(_FULL_PATH_RE.findall(title))
        raw_qtoks = _QUAL_IDENT_RE.findall(title)
        qtoks_lower = {tok.lower() for tok in raw_qtoks}
        bare_toks_lower = {tok.lower() for tok in raw_qtoks if "::" not in tok}

        for cite_match in _FILE_LINE_RE.finditer(title):
            raw_fpath, line_spec = cite_match.group(1), cite_match.group(2)
            spans = _parse_line_spans(line_spec)
            if not spans:
                continue
            expanded = _expand_braces(raw_fpath)
            is_braced = len(expanded) > 1
            for fpath in expanded:
                cands = _resolve_citation_candidates(
                    fpath,
                    inventory_files=inventory_files,
                    by_basename=by_basename,
                    explicit_paths=explicit_paths,
                    bare_toks_lower=bare_toks_lower,
                    cids_by_file=cids_by_file,
                    qtoks_lower=qtoks_lower,
                )
                if len(cands) != 1:
                    continue
                up = cands[0]
                routines = inventory_files[up].get("routines", ())
                owns = own_by_file[up]
                cids = cids_by_file[up]

                sym_hits = _routine_symbol_hits(
                    routines,
                    cids,
                    qtoks_lower=qtoks_lower,
                    bare_toks_lower=bare_toks_lower,
                )
                line_hits = {
                    idx
                    for idx, segs in enumerate(owns)
                    if any(
                        not (b < sa or a > sb)
                        for a, b in segs
                        for sa, sb in spans
                    )
                }
                chosen = (
                    (line_hits & sym_hits)
                    if (is_braced and sym_hits)
                    else (line_hits | sym_hits)
                )
                for idx in chosen:
                    matched_nums.setdefault((up, cids[idx]), set()).add(
                        issue.number
                    )

    return {
        key: tuple(f"#{n}" for n in sorted(nums))
        for key, nums in matched_nums.items()
    }


def _normalize_rust_target(rust_target: str) -> str:
    if "::" not in rust_target:
        return rust_target.strip()
    head, _, syms_raw = rust_target.partition("::")
    parts = [part.strip() for part in syms_raw.split("+") if part.strip()]
    if not parts:
        return head.strip()
    return f"{head.strip()}::{'+'.join(parts)}"


def _derive_transform(routine_name: str, rust_target: str) -> str:
    if "::" not in rust_target:
        return "identity"
    syms_raw = rust_target.split("::", 1)[1]
    if "+" in syms_raw:
        return f"split:{syms_raw}"
    if "::" not in syms_raw and syms_raw.lower() == routine_name.lower():
        return "identity"
    return f"rename:{syms_raw}"


def _rust_file_from_target(rust_target: str) -> str:
    return rust_target.split("::", 1)[0].split(":", 1)[0]


def _merge_issue_tags(
    base_issues: Sequence[str],
    deferred_tags: Sequence[str],
) -> tuple[str, ...]:
    merged: list[str] = []
    seen: set[str] = set()
    for tag in (*base_issues, *deferred_tags):
        clean = tag.strip()
        if clean and clean not in seen:
            seen.add(clean)
            merged.append(clean)
    return tuple(merged)


def oracle_id_from_reference(reference: str) -> str:
    """Derive a schema-conforming ``oracle:<id>`` token from a reference.

    Args:
        reference: Provenance-checked ``[[tests.oracles]]`` reference string.

    Returns:
        Canonical ``oracle:<id>`` string matching ``schema._ORACLE_ID_RE``.
    """
    ref = reference.strip()
    if ref.startswith("benchmarks/fortran_mesa/"):
        parts = ref.split("/")
        slug = parts[2] if len(parts) >= 3 else pathlib.PurePosixPath(ref).stem
    elif ref.startswith("mesa_module_hex:"):
        mod = ref.split(":", 1)[1].split("/", 1)[0]
        slug = f"module_hex_{mod}"
    elif ref.startswith("mesa_histories:"):
        slug = "mesa_histories"
    elif ref.startswith("mesa_pulse_export:"):
        slug = "mesa_pulse_export"
    elif ref.startswith("mesa_test_inputs:"):
        mod = ref.split(":", 1)[1].split("/", 1)[0]
        slug = f"mesa_test_inputs_{mod}"
    elif ref.startswith("tests/fixtures/golden/"):
        parts = ref.split("/")
        mod = parts[3] if len(parts) >= 4 else "fixture"
        stem = pathlib.PurePosixPath(ref).stem
        slug = f"golden_{mod}_{stem}"
    elif ref.startswith("crates/") and "/tests/data/" in ref:
        slug = pathlib.PurePosixPath(ref).stem
    else:
        raw_stem = re.sub(r"\.[A-Za-z0-9]+$", "", ref)
        slug = raw_stem.replace(":", "_").replace("/", "_")
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", slug).strip("._-")
    if not clean or not clean[0].isalnum():
        clean = f"ref_{clean}" if clean else "unknown"
    return f"oracle:{clean}"


def _mask_to_case_tokens(
    cases: Sequence[str],
    mask: int,
    *,
    limit: int = MAX_CASE_EVIDENCE_TOKENS,
) -> tuple[str, ...]:
    if not mask or not cases:
        return ()
    hits = sorted(
        f"case:{cases[idx]}" for idx in range(len(cases)) if (mask >> idx) & 1
    )
    return tuple(hits[:limit])


def _oracle_claims_cache_key(
    repo_root: pathlib.Path,
    tax_dir: pathlib.Path,
    manifest: Any,
) -> tuple[Any, ...]:
    recipes_dir = repo_root / "benchmarks" / "fortran_mesa" / "recipes"
    tax_sig = tuple(
        (p.name, p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(tax_dir.glob("*.toml"))
    )
    recipes_sig = (
        tuple(
            (p.name, p.stat().st_mtime_ns, p.stat().st_size)
            for p in sorted(recipes_dir.glob("*.toml"))
        )
        if recipes_dir.is_dir()
        else ()
    )
    manifest_sig = tuple(
        (
            getattr(e, "upstream_path", ""),
            tuple(tuple(pair) for pair in getattr(e, "routine_map", ())),
        )
        for e in getattr(manifest, "entries", ())
    )
    return (str(repo_root.resolve()), tax_sig, recipes_sig, manifest_sig)


def _collect_routine_evidence_sources(
    repo_root: pathlib.Path,
    manifest: Any,
    *,
    routine_table_mod: Any,
) -> tuple[dict[str, tuple[str, ...]], list[str], dict[str, int]]:
    frozen_oracles: dict[str, tuple[str, ...]] = {}
    tax_dir = repo_root / "benchmarks" / "dashboard" / "test_taxonomy"
    if tax_dir.is_dir():
        use_cache = (
            getattr(routine_table_mod, "__name__", "")
            == "spyres.testing.inventory.routine_table"
        )
        cache_key: tuple[Any, ...] | None = None
        if use_cache:
            try:
                cache_key = _oracle_claims_cache_key(
                    repo_root, tax_dir, manifest
                )
            except OSError:
                cache_key = None
        if cache_key is not None and cache_key in _ORACLE_CLAIMS_CACHE:
            frozen_oracles = _ORACLE_CLAIMS_CACHE[cache_key]
        else:
            oracles_by_routine: dict[str, set[str]] = {}
            try:
                claims = routine_table_mod.oracle_claims(repo_root, manifest)
            except (OSError, ValueError):
                claims = ()
            for claim in claims:
                if not getattr(claim, "failures", ()):
                    tok = oracle_id_from_reference(str(claim.reference))
                    oracles_by_routine.setdefault(
                        str(claim.routine), set()
                    ).add(tok)
            frozen_oracles = {
                key: tuple(sorted(vals))
                for key, vals in oracles_by_routine.items()
            }
            if cache_key is not None:
                _ORACLE_CLAIMS_CACHE[cache_key] = frozen_oracles
    cr_cases: list[str] = []
    cr_masks: dict[str, int] = {}
    try:
        from spyres.testing.inventory import _case_reached

        cr_data = _case_reached.load(repo_root)
        if cr_data.get("state") == "current":
            cr_cases = list(cr_data.get("cases", ()))
            cr_masks = dict(cr_data.get("masks", {}))
    except (
        ImportError,
        OSError,
        ValueError,
        KeyError,
        tomllib.TOMLDecodeError,
    ):
        pass
    return (frozen_oracles, cr_cases, cr_masks)


def _format_routine_evidence(
    oracle_tokens: Sequence[str],
    case_tokens: Sequence[str],
) -> str:
    tokens: list[str] = []
    seen: set[str] = set()
    for tok in (*sorted(set(oracle_tokens)), *case_tokens):
        if tok and tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return " ".join(tokens)


def _load_unwired_audit(
    repo_root: pathlib.Path,
) -> tuple[dict[str, tuple[str, str, str]], list[str]]:
    path = repo_root / DEFAULT_UNWIRED_AUDIT_REL
    if not path.is_file():
        return ({}, [f"missing unwired routine audit file: {path}"])
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        return ({}, [f"{path.name}: failed to parse unwired audit: {exc}"])
    rows = raw.get("entries")
    if not isinstance(rows, list):
        return ({}, [f"{path.name}: 'entries' must be a list of tables"])
    audit: dict[str, tuple[str, str, str]] = {}
    errors: list[str] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"{path.name}: entries[{idx}] must be a table")
            continue
        mesa_name = str(row.get("mesa_name", "")).strip()
        cls = str(row.get("classification", "")).strip()
        call_path = str(row.get("call_path", "")).strip()
        issue = str(row.get("issue", "")).strip()
        if not mesa_name:
            errors.append(f"{path.name}: entries[{idx}] missing mesa_name")
            continue
        if cls not in {"engine_called", "library_only"}:
            errors.append(
                f"{path.name}: entries[{idx}] invalid classification {cls!r}"
            )
            continue
        if cls == "engine_called" and (not call_path or not issue):
            errors.append(
                f"{path.name}: {mesa_name} engine_called requires call_path "
                "and issue"
            )
            continue
        if mesa_name in audit:
            errors.append(f"{path.name}: duplicate entry for {mesa_name!r}")
            continue
        audit[mesa_name] = (cls, call_path, issue)
    return (audit, errors)


def _record_to_entry(
    rec: Any,
    *,
    deferred_tags: tuple[str, ...],
    unwired_info: tuple[str, str, str] | None = None,
    derived_evidence: str = "",
) -> schema.MigrationEntry:
    mesa_name = f"{rec.upstream_path}::{rec.canonical_id}"
    mesa_source = (
        f"{rec.upstream_path}:{rec.first}"
        if rec.first == rec.last
        else f"{rec.upstream_path}:{rec.first}-{rec.last}"
    )

    if rec.level == "full":
        rust_target = _normalize_rust_target(rec.rust_target)
        transform = _derive_transform(rec.routine, rust_target)
        evidence = derived_evidence
        extra_issues: tuple[str, ...] = (
            () if derived_evidence else (UNEVIDENCED_TRACKING_ISSUE,)
        )
        if unwired_info is not None:
            cls, call_path, issue = unwired_info
            if cls == "engine_called":
                status = schema.MigrationStatus.PARTIAL
                issues = _merge_issue_tags(
                    (issue, *extra_issues), deferred_tags
                )
                notes = (
                    f"Unwired in SPYRES; MESA 26.4.1 engine calls via "
                    f"{call_path}."
                )
            else:
                status = schema.MigrationStatus.PORTED
                issues = _merge_issue_tags(extra_issues, deferred_tags)
                notes = (
                    "Library entry point (not called by MESA 26.4.1 engine; "
                    "unwired standalone port)."
                )
        else:
            status = schema.MigrationStatus.PORTED
            issues = _merge_issue_tags(extra_issues, deferred_tags)
            notes = ""
    elif rec.level == "partial":
        status = schema.MigrationStatus.PARTIAL
        rust_target = _normalize_rust_target(rec.rust_target)
        transform = _derive_transform(rec.routine, rust_target)
        evidence = derived_evidence
        base_issues = rec.unported_issues if rec.unported_issues else ()
        if not derived_evidence:
            base_issues = (*base_issues, UNEVIDENCED_TRACKING_ISSUE)
        issues = _merge_issue_tags(base_issues, deferred_tags)
        reasons = tuple(getattr(rec, "unported_reasons", ()))
        if reasons:
            notes = "; ".join(reasons)
        else:
            notes = "Partial port in port_manifest (routine_map_partial)."
    elif rec.level == "deferred_scope":
        status = schema.MigrationStatus.DEFERRED
        rust_target = ""
        transform = ""
        evidence = ""
        scope_issue = rec.deferred_scope_issue or "#172"
        issues = _merge_issue_tags((scope_issue,), deferred_tags)
        notes = f"Deferred post-v0.1.0 module scope ({rec.module})."
    elif rec.level == "na":
        status = schema.MigrationStatus.NOT_APPLICABLE
        rust_target = ""
        transform = ""
        evidence = NONRUNTIME_NOT_APPLICABLE_TEST
        issues = _merge_issue_tags((), deferred_tags)
        notes = f"N/A category: {rec.na_category}"
    else:
        status = schema.MigrationStatus.UNIMPLEMENTED
        rust_target = ""
        transform = ""
        evidence = ""
        base_unmapped = () if deferred_tags else ("#140",)
        issues = _merge_issue_tags(base_unmapped, deferred_tags)
        notes = "Unmapped routine in routine_table."

    return schema.MigrationEntry(
        kind=schema.EntryKind.ROUTINE,
        mesa_name=mesa_name,
        mesa_source=mesa_source,
        rust_target=rust_target,
        python_name="",
        status=status,
        transform=transform,
        evidence=evidence,
        issues=issues,
        namelist="",
        read_when="",
        notes=notes,
    )


def _validate_synthesized_entry(
    entry: schema.MigrationEntry, *, origin: str, errors: list[str]
) -> bool:
    row_dict: dict[str, Any] = {
        "kind": entry.kind.value,
        "mesa_name": entry.mesa_name,
        "mesa_source": entry.mesa_source,
        "rust_target": entry.rust_target,
        "python_name": entry.python_name,
        "status": entry.status.value,
        "transform": entry.transform,
        "evidence": entry.evidence,
        "issues": list(entry.issues),
    }
    if entry.notes:
        row_dict["notes"] = entry.notes
    parsed, row_errs = schema.parse_row_mapping(
        row_dict, origin=origin, expected_kind=schema.EntryKind.ROUTINE
    )
    errors.extend(row_errs)
    return parsed is not None and not row_errs


def load_routine_entries(
    repo_root: pathlib.Path,
    *,
    github_snapshot: pathlib.Path | None = None,
    override_keys: frozenset[tuple[str, ...]] = frozenset(),
) -> RoutineLoadResult:
    """Build validated ``MigrationEntry`` rows from ``routine_table`` inputs.

    Reads ``benchmarks/dashboard/port_manifest/``,
    ``benchmarks/dashboard/routine_inventory.json``,
    ``benchmarks/dashboard/port_status_na/``,
    ``benchmarks/dashboard/unported_branches.toml``, and an offline GitHub
    snapshot (defaulting to ``benchmarks/dashboard/github_snapshot.json`` when
    present).

    Args:
        repo_root: Repository root containing ``benchmarks/dashboard/``.
        github_snapshot: Optional explicit path to an offline GitHub snapshot
            JSON file. When provided, missing or invalid files produce an error.
        override_keys: Identity keys supplied by explicit ``routines.toml``
            overrides. Superseded synthesized entries are still returned so
            override counts stay exact, but their schema validation is skipped
            because the override entry itself is validated directly.

    Returns:
        :class:`RoutineLoadResult` holding synthesized routine rows, origin
        labels, attached deferred-issue count, snapshot path, and any errors.
    """
    errors: list[str] = []
    snap_str = ""
    open_issues: tuple[DeferredIssue, ...] = ()
    if github_snapshot is not None:
        snap_str = str(github_snapshot)
        if not github_snapshot.is_file():
            return RoutineLoadResult(
                entries=(),
                origins={},
                deferred_tags_by_key={},
                deferred_issues_attached=0,
                snapshot_path=snap_str,
                errors=(
                    "offline GitHub snapshot does not exist: "
                    f"{github_snapshot}",
                ),
            )
        try:
            open_issues = load_open_deferred_issues(github_snapshot)
        except ValueError as exc:
            errors.append(str(exc))
        snap_path: pathlib.Path | None = github_snapshot
    else:
        candidate = default_github_snapshot(repo_root)
        if not candidate.is_file():
            errors.append(
                f"missing default offline GitHub snapshot: {candidate}"
            )
            return RoutineLoadResult(
                entries=(),
                origins={},
                deferred_tags_by_key={},
                deferred_issues_attached=0,
                snapshot_path=str(candidate),
                errors=tuple(errors),
            )
        snap_path = candidate
        snap_str = str(snap_path)

    inv_exists = (repo_root / _INVENTORY_REL).is_file()
    man_exists = _has_port_manifest_files(repo_root)
    if not inv_exists and not man_exists:
        errors.append(
            "missing routine_table sources under "
            f"{repo_root / 'benchmarks/dashboard'} "
            "(routine_inventory.json and port_manifest)"
        )
        return RoutineLoadResult(
            entries=(),
            origins={},
            deferred_tags_by_key={},
            deferred_issues_attached=0,
            snapshot_path=snap_str,
            errors=tuple(errors),
        )
    if not inv_exists:
        errors.append(
            f"missing routine inventory file: {repo_root / _INVENTORY_REL}"
        )
        return RoutineLoadResult(
            entries=(),
            origins={},
            deferred_tags_by_key={},
            deferred_issues_attached=0,
            snapshot_path=snap_str,
            errors=tuple(errors),
        )
    if not man_exists:
        errors.append(
            f"missing port manifest under {repo_root / 'benchmarks/dashboard'}"
        )
        return RoutineLoadResult(
            entries=(),
            origins={},
            deferred_tags_by_key={},
            deferred_issues_attached=0,
            snapshot_path=snap_str,
            errors=tuple(errors),
        )

    try:
        from spyres.testing.inventory import (
            port_manifest,
            routine_inventory,
            routine_table,
        )
    except ImportError as exc:
        errors.append(
            "routine_table integration requires the [dev] extra and a "
            f"SPYRES checkout: {exc}"
        )
        return RoutineLoadResult(
            entries=(),
            origins={},
            deferred_tags_by_key={},
            deferred_issues_attached=0,
            snapshot_path=snap_str,
            errors=tuple(errors),
        )

    if github_snapshot is None and snap_path is not None:
        try:
            open_issues = load_open_deferred_issues(snap_path)
        except ValueError as exc:
            errors.append(str(exc))

    try:
        manifest = port_manifest.load_port_manifest_from_repo(repo_root)
        inventory = routine_inventory.load_inventory(repo_root / _INVENTORY_REL)
        records = routine_table.collect_routine_records(
            repo_root, manifest=manifest, inventory=inventory
        )
    except (OSError, ValueError) as exc:
        errors.append(f"failed to load routine_table inputs: {exc}")
        return RoutineLoadResult(
            entries=(),
            origins={},
            deferred_tags_by_key={},
            deferred_issues_attached=0,
            snapshot_path=snap_str,
            errors=tuple(errors),
        )

    has_unwired_full = any(
        rec.level == "full" and "unwired" in rec.rust_target.lower()
        for rec in records
    )
    unwired_audit: dict[str, tuple[str, str, str]] = {}
    if has_unwired_full:
        unwired_audit, audit_errors = _load_unwired_audit(repo_root)
        errors.extend(audit_errors)

    inv_files = inventory.get("files", {})
    matched_by_routine = match_deferred_issues_to_routines(
        open_issues, inv_files
    )
    oracles_by_routine, cr_cases, cr_masks = _collect_routine_evidence_sources(
        repo_root,
        manifest,
        routine_table_mod=routine_table,
    )

    entries: list[schema.MigrationEntry] = []
    origins: dict[tuple[str, ...], str] = {}
    deferred_tags_by_key: dict[tuple[str, ...], tuple[str, ...]] = {}
    attached_issue_tags: set[str] = set()

    for rec in records:
        rkey = (rec.upstream_path, rec.canonical_id)
        deferred_tags = matched_by_routine.get(rkey, ())
        attached_issue_tags.update(deferred_tags)
        mesa_name = f"{rec.upstream_path}::{rec.canonical_id}"
        unwired_info: tuple[str, str, str] | None = None
        if rec.level == "full" and "unwired" in rec.rust_target.lower():
            unwired_info = unwired_audit.get(mesa_name)
            if unwired_info is None:
                errors.append(
                    f"routines.toml#routine_table:{mesa_name}: missing "
                    f"classification in {DEFAULT_UNWIRED_AUDIT_REL}"
                )
                continue
        derived_evidence = ""
        if rec.level in {"full", "partial"}:
            o_toks = oracles_by_routine.get(mesa_name, ())
            k1 = f"{rec.upstream_path}:{rec.canonical_id}"
            k2 = f"{rec.upstream_path}:{rec.routine}"
            mask = cr_masks.get(k1) or cr_masks.get(k2) or 0
            c_toks = _mask_to_case_tokens(cr_cases, mask)
            derived_evidence = _format_routine_evidence(o_toks, c_toks)
        entry = _record_to_entry(
            rec,
            deferred_tags=deferred_tags,
            unwired_info=unwired_info,
            derived_evidence=derived_evidence,
        )
        origin = (
            f"routines.toml#routine_table:{rec.upstream_path}::"
            f"{rec.canonical_id}"
        )
        ident = entry.identity_key
        if ident in origins:
            errors.append(
                f"{origin}: duplicate routine_table identity key {ident!r} "
                f"(already generated at {origins[ident]})"
            )
            continue
        origins[ident] = origin
        if deferred_tags:
            deferred_tags_by_key[ident] = deferred_tags
        if ident in override_keys or _validate_synthesized_entry(
            entry, origin=origin, errors=errors
        ):
            entries.append(entry)

    return RoutineLoadResult(
        entries=tuple(entries),
        origins=origins,
        deferred_tags_by_key=deferred_tags_by_key,
        deferred_issues_attached=len(attached_issue_tags),
        snapshot_path=snap_str,
        errors=tuple(errors),
    )
