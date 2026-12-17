# SPDX-License-Identifier: GPL-3.0-or-later
"""Validation suite for the V2-S2 settings and conflict corpus (#1812).

Verifies structural completeness, exact rule coverage, source-line fidelity,
Fortran ``&namelist ... /`` grammar, MESA 26.4.1 control key membership,
``.mod`` snapshot header integrity, auxiliary TOML specs, and leak hygiene
across ``tests/fixtures/settings_conflict_corpus/``.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import tomllib
from typing import Any

import pytest

pytestmark = pytest.mark.invariant

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
CORPUS_DIR: pathlib.Path = (
    REPO_ROOT / "tests" / "fixtures" / "settings_conflict_corpus"
)
MANIFEST_PATH: pathlib.Path = CORPUS_DIR / "manifest.toml"
NAMELIST_KEYS_PATH: pathlib.Path = (
    REPO_ROOT
    / "crates"
    / "spyres-schema"
    / "data"
    / "mesa_26_4_1_namelist_keys.txt"
)

EXPECTED_WARNING_IDS: frozenset[str] = frozenset(
    {
        "CFG-OVR-001",
        "CFG-OVR-002",
        "CFG-OVR-003",
        "CFG-OVR-004",
        "CFG-INERT-001",
        "CFG-INERT-002",
        "CFG-INERT-003",
        "CFG-INERT-004",
        "CFG-INCON-001",
        "CFG-INCON-002",
        "CFG-INCON-003",
        "CFG-INCON-004",
        "CFG-INCON-005",
        "CFG-STAGE-001",
        "CFG-STAGE-002",
        "CFG-RTW-001",
        "CFG-RTW-002",
        "CFG-RTW-003",
    }
)

VALID_WARNING_CLASSES: frozenset[str] = frozenset(
    {
        "overwrite",
        "inert",
        "inconsistent",
        "stage",
        "runtime_write",
        "clean",
        "policy",
    }
)
VALID_RUNNER_KINDS: frozenset[str] = frozenset(
    {"star", "binary", "multi_stage"}
)
VALID_SEVERITIES: frozenset[str] = frozenset({"error", "warn", "note"})
VALID_WRITE_KINDS: frozenset[str] = frozenset(
    {
        "MesaDefault",
        "InlistAssignment",
        "StageDefault",
        "StarJobAction",
        "ExplicitOverride",
        "ExtrasHook",
        "MesaInternalWrite",
    }
)
PROVENANCE_REQUIRED_CLASSES: frozenset[str] = frozenset(
    {"overwrite", "runtime_write"}
)

RULE_ID_RE: re.Pattern[str] = re.compile(
    r"^CFG-(OVR|INERT|INCON|STAGE|RTW|POLICY)-\d{3}$"
)
UPSTREAM_REF_RE: re.Pattern[str] = re.compile(r"^[A-Za-z0-9_./-]+:\d+")
LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tmp-path", re.compile("/" + "tmp/")),
    ("mnt-path", re.compile("/" + "mnt/")),
    ("home-path", re.compile("/" + "home/")),
    ("coord-dir", re.compile(r"\." + "coordination")),
    ("agent-label", re.compile("claude" + "-a")),
    ("model-name", re.compile("gem" + "ini", re.IGNORECASE)),
    ("ledger-id", re.compile(r"\bL" + r"-\d+\b")),
    ("em-dash", re.compile(chr(0x2014))),
)

_IDENT_RE: re.Pattern[str] = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^()]*)\))?\s*="
)
_MOD_PROP_KEYS: frozenset[str] = frozenset(
    {
        "version_number",
        "M/Msun",
        "model_number",
        "star_age",
        "initial_z",
        "initial_y",
        "n_shells",
        "net_name",
        "species",
    }
)


@dataclasses.dataclass(frozen=True, slots=True)
class NamelistAssign:
    """Single parsed Fortran namelist assignment."""

    section: str
    key: str
    subscript: str | None
    raw_value: str
    line: int


def _load_toml(path: pathlib.Path) -> dict[str, Any]:
    """Load and parse a UTF-8 TOML file into a top-level dictionary."""
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _load_manifest() -> dict[str, Any]:
    """Load the corpus ``manifest.toml``."""
    assert MANIFEST_PATH.is_file(), f"Missing manifest: {MANIFEST_PATH}"
    return _load_toml(MANIFEST_PATH)


def _load_mesa_namelist_keys() -> dict[str, frozenset[str]]:
    """Load MESA 26.4.1 bare control keys indexed by lowercase section name."""
    sections: dict[str, set[str]] = {}
    current: str | None = None
    for raw_line in NAMELIST_KEYS_PATH.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            current = stripped[1:-1].strip().lower()
            sections.setdefault(current, set())
        elif current is not None:
            sections[current].add(stripped.lower())
    return {sec: frozenset(keys) for sec, keys in sections.items()}


def _strip_fortran_comment(line: str) -> str:
    """Strip trailing Fortran ``!`` comments outside quoted string literals."""
    in_quote: str | None = None
    idx = 0
    while idx < len(line):
        ch = line[idx]
        if in_quote is not None:
            if ch == in_quote:
                if idx + 1 < len(line) and line[idx + 1] == in_quote:
                    idx += 2
                    continue
                in_quote = None
        elif ch in ("'", '"'):
            in_quote = ch
        elif ch == "!":
            return line[:idx]
        idx += 1
    return line


def _has_open_quote(text: str) -> bool:
    """Return whether ``text`` leaves a Fortran quote literal unclosed."""
    in_quote: str | None = None
    idx = 0
    while idx < len(text):
        ch = text[idx]
        if in_quote is not None:
            if ch == in_quote:
                if idx + 1 < len(text) and text[idx + 1] == in_quote:
                    idx += 2
                    continue
                in_quote = None
        elif ch in ("'", '"'):
            in_quote = ch
        idx += 1
    return in_quote is not None


def _parse_assignment_line(
    path: pathlib.Path,
    line_no: int,
    section: str,
    body: str,
) -> NamelistAssign:
    """Parse one ``key[(sub)] = value`` line inside a namelist block."""
    match = _IDENT_RE.match(body)
    if match is None:
        raise ValueError(
            f"{path}:{line_no}: malformed namelist assignment {body!r}"
        )
    key = match.group(1)
    subscript = match.group(2)
    raw_value = body[match.end() :].strip()
    if not raw_value:
        raise ValueError(
            f"{path}:{line_no}: empty value for assignment {key!r}"
        )
    if _has_open_quote(raw_value):
        raise ValueError(
            f"{path}:{line_no}: unterminated string literal in {body!r}"
        )
    return NamelistAssign(
        section=section,
        key=key,
        subscript=subscript.strip() if subscript is not None else None,
        raw_value=raw_value,
        line=line_no,
    )


def _process_namelist_line(
    path: pathlib.Path,
    line_no: int,
    cleaned: str,
    active_section: str | None,
    assignments: list[NamelistAssign],
) -> str | None:
    """Process one non-empty comment-stripped line and return next section."""
    if active_section is None:
        if not cleaned.startswith("&"):
            raise ValueError(
                f"{path}:{line_no}: statement outside &section block: "
                f"{cleaned!r}"
            )
        header = cleaned[1:].strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", header):
            raise ValueError(
                f"{path}:{line_no}: invalid namelist header {cleaned!r}"
            )
        return header.lower()

    if cleaned == "/" or cleaned.lower() == "&end":
        return None

    if cleaned.endswith("/") and not _has_open_quote(cleaned[:-1]):
        body = cleaned[:-1].strip()
        if body:
            assignments.append(
                _parse_assignment_line(path, line_no, active_section, body)
            )
        return None

    assignments.append(
        _parse_assignment_line(path, line_no, active_section, cleaned)
    )
    return active_section


def _parse_fortran_namelist_file(path: pathlib.Path) -> list[NamelistAssign]:
    """Validate Fortran ``&section ... /`` syntax and extract assignments.

    Args:
        path: Path to a MESA ``inlist`` file.

    Returns:
        Ordered list of parsed ``NamelistAssign`` records.

    Raises:
        ValueError: If namelist headers, terminators, or assignments are
            malformed or unclosed.
    """
    assignments: list[NamelistAssign] = []
    active_section: str | None = None
    for line_no, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        cleaned = _strip_fortran_comment(raw_line).strip()
        if cleaned:
            active_section = _process_namelist_line(
                path, line_no, cleaned, active_section, assignments
            )

    if active_section is not None:
        raise ValueError(f"{path}: unclosed namelist block '&{active_section}'")
    return assignments


def _check_source_entry(
    case_dir: pathlib.Path,
    source: dict[str, Any],
    *,
    require_key_text: bool,
) -> None:
    """Verify a ``sources`` or ``writes`` item cites a real matching line."""
    rel_file = source.get("file")
    line_no = source.get("line")
    loc = source.get("loc")
    assert isinstance(rel_file, str) and rel_file, f"Missing file in {source}"
    assert not pathlib.PurePosixPath(rel_file).is_absolute(), rel_file
    assert ".." not in pathlib.PurePosixPath(rel_file).parts, rel_file
    assert isinstance(line_no, int) and line_no >= 1, f"Bad line in {source}"
    assert loc == f"{rel_file}:{line_no}", (
        f"Expected loc={rel_file}:{line_no}, got {loc!r}"
    )

    target = case_dir / rel_file
    assert target.is_file(), f"Missing cited source file: {target}"
    lines = target.read_text(encoding="utf-8").splitlines()
    assert line_no <= len(lines), (
        f"{target}:{line_no} out of range (file has {len(lines)} lines)"
    )
    actual_line = lines[line_no - 1]
    if require_key_text:
        key = source.get("key")
        text = source.get("text")
        assert isinstance(key, str) and key, f"Missing key in {source}"
        assert isinstance(text, str) and text, f"Missing text in {source}"
        assert key in actual_line, (
            f"{target}:{line_no}: expected key {key!r} on line {actual_line!r}"
        )
        assert text in actual_line, (
            f"{target}:{line_no}: expected {text!r} on line {actual_line!r}"
        )


def _parse_mod_header_props(
    lines: list[str],
) -> tuple[dict[str, str], int | None]:
    """Extract scalar properties and zone header index from ``.mod`` lines."""
    props: dict[str, str] = {}
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("lnd "):
            return (props, idx)
        parts = stripped.split(None, 1)
        if len(parts) == 2 and parts[0] in _MOD_PROP_KEYS:
            props[parts[0]] = parts[1].strip()
    return (props, None)


def _verify_mod_file(mod_path: pathlib.Path) -> None:
    """Verify minimal MESA ASCII ``.mod`` header fields and zone row count."""
    lines = mod_path.read_text(encoding="utf-8").splitlines()
    props, col_header_idx = _parse_mod_header_props(lines)
    required_keys = (
        "version_number",
        "M/Msun",
        "initial_z",
        "n_shells",
        "net_name",
        "species",
    )
    for required in required_keys:
        assert required in props, f"{mod_path}: missing property {required}"
    n_shells = int(props["n_shells"])
    species = int(props["species"])
    assert col_header_idx is not None, f"{mod_path}: missing shell header row"
    cols = lines[col_header_idx].split()
    assert len(cols) == 5 + species, (
        f"{mod_path}: expected 5 + {species} columns, got {len(cols)}"
    )
    data_rows = [ln for ln in lines[col_header_idx + 1 :] if ln.strip()]
    assert len(data_rows) == n_shells, (
        f"{mod_path}: expected {n_shells} shell rows, got {len(data_rows)}"
    )


def _validate_warning_entry(warning: dict[str, Any]) -> None:
    """Validate required fields and formatting on one expected warning."""
    rule_id = warning.get("id")
    subject = warning.get("subject")
    warning_code = warning.get("warning_code")
    severity = warning.get("severity")
    upstream_ref = warning.get("upstream_ref")
    sources = warning.get("sources")
    assert isinstance(rule_id, str) and RULE_ID_RE.fullmatch(rule_id)
    assert isinstance(subject, str) and subject
    assert warning_code == f"{rule_id}:{subject}", (
        f"Malformed warning_code {warning_code!r} for {rule_id}:{subject}"
    )
    assert severity in VALID_SEVERITIES, severity
    assert "effective_value" in warning
    assert isinstance(sources, list) and bool(sources)
    assert isinstance(upstream_ref, str)
    assert UPSTREAM_REF_RE.match(upstream_ref), upstream_ref
    _validate_rule_specific_fields(rule_id, warning)


def _validate_rule_specific_fields(
    rule_id: str, warning: dict[str, Any]
) -> None:
    """Verify contract diagnostic metadata fields per warning rule."""
    if rule_id == "CFG-OVR-002":
        assert isinstance(warning.get("include_chain"), list)
        assert bool(warning["include_chain"])
    elif rule_id == "CFG-INERT-001":
        assert isinstance(warning.get("gate_control"), str)
        assert "gate_value" in warning
    elif rule_id == "CFG-INERT-002":
        assert isinstance(warning.get("active_selector"), str)
        assert "active_selector_value" in warning
    elif rule_id == "CFG-INERT-003":
        assert isinstance(warning.get("used_quantity"), str)
    elif rule_id == "CFG-INERT-004":
        assert isinstance(warning.get("inventory_status"), str)
    elif rule_id == "CFG-STAGE-001":
        for field in ("stage_from", "stage_to", "old_value", "new_value"):
            assert field in warning
    elif rule_id == "CFG-STAGE-002":
        for field in ("model_handoff_kind", "expected_path", "actual_path"):
            assert isinstance(warning.get(field), str)
    elif rule_id == "CFG-RTW-001":
        assert isinstance(warning.get("model_number"), int)
        assert isinstance(warning.get("actor"), str)
    elif rule_id == "CFG-RTW-002":
        assert isinstance(warning.get("model_number"), int)
        assert isinstance(warning.get("actor"), str)
        assert isinstance(warning.get("reason"), str) and warning["reason"]
    elif rule_id == "CFG-RTW-003":
        assert isinstance(warning.get("site_id"), str)


def _validate_policy_case(
    entry: dict[str, Any],
    exp: dict[str, Any],
    warnings: list[dict[str, Any]],
) -> None:
    """Verify clean-strict, stale-ack, and note-nonblocking policy rules."""
    if entry["id"] == "clean_strict_pass":
        assert exp["strict_config"] is True
        assert not exp["acknowledge"]
        assert exp["expected_exit_code"] == 0
        assert not warnings
    elif entry["id"] == "stale_ack":
        assert exp["strict_config"] is True
        assert bool(exp["acknowledge"])
        assert exp["expected_exit_code"] != 0
        assert any(w["id"] == "CFG-POLICY-001" for w in warnings)
    elif (
        entry["warning_class"] == "runtime_write"
        and entry["target_rule"] == "CFG-RTW-003"
    ):
        assert exp["strict_config"] is True
        assert exp["expected_exit_code"] == 0
        assert all(w["severity"] == "note" for w in warnings)
    else:
        assert bool(warnings)


def _validate_provenance_entries(
    entry: dict[str, Any], exp: dict[str, Any]
) -> None:
    """Verify ordered write histories in ``[[expected_provenance]]``."""
    provenance_entries = exp.get("expected_provenance", [])
    needs_prov = (
        entry["warning_class"] in PROVENANCE_REQUIRED_CLASSES
        or entry["target_rule"] == "CFG-STAGE-001"
    )
    if needs_prov:
        assert isinstance(provenance_entries, list)
        assert bool(provenance_entries), entry["id"]

    for prov in provenance_entries:
        assert isinstance(prov.get("key"), str) and prov["key"]
        assert isinstance(prov.get("namelist"), str) and prov["namelist"]
        assert "effective_value" in prov
        writes = prov.get("writes")
        assert isinstance(writes, list) and bool(writes)
        expected_seq = 1
        for write in writes:
            assert write.get("seq") == expected_seq
            expected_seq += 1
            assert isinstance(write.get("stage_id"), str)
            assert write.get("kind") in VALID_WRITE_KINDS
            assert "value" in write
        assert writes[-1]["value"] == prov["effective_value"]


def _validate_auxiliary_toml_files(
    case_dir: pathlib.Path, exp: dict[str, Any]
) -> None:
    """Validate optional ``spyres.toml`` and runtime/CLI override specs."""
    spyres_toml = case_dir / "spyres.toml"
    if spyres_toml.is_file():
        cfg = _load_toml(spyres_toml)
        assert cfg.get("schema") == "spyres-config/1"
        assert cfg.get("mesa_release") == "26.4.1"
        policy = cfg.get("policy")
        assert isinstance(policy, dict)
        assert policy.get("acknowledge") == exp["acknowledge"]
        expected_mode = "strict" if exp["strict_config"] else "warn"
        assert policy.get("mode") == expected_mode

    cli_toml = case_dir / "cli_overrides.toml"
    if cli_toml.is_file():
        cli_cfg = _load_toml(cli_toml)
        assert cli_cfg.get("schema") == "spyres-cli-overrides/1"
        assert isinstance(cli_cfg.get("caller_site"), str)
        assert isinstance(cli_cfg.get("controls"), dict)

    extras_toml = case_dir / "extras_override.toml"
    if extras_toml.is_file():
        extras_cfg = _load_toml(extras_toml)
        assert extras_cfg.get("schema") == "spyres-extras-runtime-spec/1"
        calls = extras_cfg.get("calls")
        assert isinstance(calls, list) and bool(calls)
        for call in calls:
            assert isinstance(call.get("reason"), str) and call["reason"]
            assert isinstance(call.get("actor"), str) and call["actor"]


def _validate_case_inputs(
    case_dir: pathlib.Path, mesa_keys: dict[str, frozenset[str]]
) -> None:
    """Validate inlists, ``rn`` script targets, and ``.mod`` files in a case."""
    inlist_files = sorted(
        path
        for path in case_dir.iterdir()
        if path.is_file() and path.name.startswith("inlist")
    )
    assert inlist_files, f"{case_dir}: expected at least one inlist file"

    stage_generated: set[str] = set()
    rn_path = case_dir / "rn"
    if rn_path.is_file():
        for raw in rn_path.read_text(encoding="utf-8").splitlines():
            tokens = raw.strip().split()
            if len(tokens) >= 3 and tokens[0] == "do_one":
                assert (case_dir / tokens[1]).is_file(), tokens[1]
                stage_generated.add(tokens[2])

    for inlist_path in inlist_files:
        for assign in _parse_fortran_namelist_file(inlist_path):
            allowed = mesa_keys.get(assign.section)
            assert allowed is not None, (
                f"{inlist_path}:{assign.line}: unknown &{assign.section}"
            )
            assert assign.key.lower() in allowed, (
                f"{inlist_path}:{assign.line}: key {assign.key!r} is not "
                f"in MESA 26.4.1 &{assign.section}"
            )
            raw_stripped = assign.raw_value.strip("'\"")
            if assign.key.lower() in {
                "extra_controls_inlist_name",
                "inlist_names",
            }:
                assert (case_dir / raw_stripped).is_file(), raw_stripped
            if assign.key.lower() == "load_model_filename":
                if raw_stripped not in stage_generated:
                    assert (case_dir / raw_stripped).is_file(), raw_stripped

    for mod_path in sorted(case_dir.glob("*.mod")):
        _verify_mod_file(mod_path)


def test_manifest_and_case_directories_are_bijective() -> None:
    """Verify ``manifest.toml`` indexes every corpus directory cleanly."""
    manifest = _load_manifest()
    assert manifest.get("schema") == "spyres-settings-conflict-corpus/1"
    assert manifest.get("mesa_release") == "26.4.1"
    assert manifest.get("contract_doc") == "docs/design/settings-contract.md"
    assert manifest.get("issue") == "#1812"

    raw_cases = manifest.get("cases")
    assert isinstance(raw_cases, list) and len(raw_cases) == 20

    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    seen_expected: set[str] = set()
    for entry in raw_cases:
        assert isinstance(entry, dict)
        case_id = entry["id"]
        rel_path = entry["path"]
        expected_file = entry["expected_file"]
        assert isinstance(case_id, str) and case_id
        assert case_id == rel_path
        assert expected_file == f"{rel_path}/expected.toml"
        assert case_id not in seen_ids, f"Duplicate case id {case_id!r}"
        assert rel_path not in seen_paths, f"Duplicate path {rel_path!r}"
        assert expected_file not in seen_expected, expected_file
        seen_ids.add(case_id)
        seen_paths.add(rel_path)
        seen_expected.add(expected_file)
        assert (CORPUS_DIR / rel_path).is_dir(), rel_path
        assert (CORPUS_DIR / expected_file).is_file(), expected_file

    disk_dirs = {path.name for path in CORPUS_DIR.iterdir() if path.is_dir()}
    assert disk_dirs == seen_paths


def test_corpus_covers_all_rule_ids_and_policy_cases() -> None:
    """Verify 100% coverage of all 18 rule IDs plus clean and stale cases."""
    manifest = _load_manifest()
    observed_rules: set[str] = set()
    observed_ids: set[str] = set()
    for entry in manifest["cases"]:
        case_id = entry["id"]
        observed_ids.add(case_id)
        expected = _load_toml(CORPUS_DIR / entry["expected_file"])
        for warning in expected.get("expected_warnings", []):
            observed_rules.add(warning["id"])

    assert EXPECTED_WARNING_IDS <= observed_rules, (
        f"Missing warning IDs: {sorted(EXPECTED_WARNING_IDS - observed_rules)}"
    )
    assert "CFG-POLICY-001" in observed_rules
    assert "clean_strict_pass" in observed_ids
    assert "stale_ack" in observed_ids


def test_expected_toml_schema_and_policy_invariants() -> None:
    """Verify fail-closed schema invariants in every case ``expected.toml``."""
    manifest = _load_manifest()
    for entry in manifest["cases"]:
        case_dir = CORPUS_DIR / entry["path"]
        exp = _load_toml(CORPUS_DIR / entry["expected_file"])

        assert exp.get("id") == entry["id"]
        assert exp.get("warning_class") == entry["warning_class"]
        assert exp["warning_class"] in VALID_WARNING_CLASSES
        assert isinstance(exp.get("description"), str) and exp["description"]
        assert exp.get("runner_kind") in VALID_RUNNER_KINDS
        entry_path = exp.get("entry_path")
        assert isinstance(entry_path, str) and (case_dir / entry_path).is_file()
        assert isinstance(exp.get("strict_config"), bool)
        acknowledgements = exp.get("acknowledge")
        assert isinstance(acknowledgements, list)
        for ack in acknowledgements:
            assert isinstance(ack, str) and "*" not in ack and ":" in ack
        assert isinstance(exp.get("expected_exit_code"), int)

        warnings = exp.get("expected_warnings")
        assert isinstance(warnings, list)
        for warning in warnings:
            assert isinstance(warning, dict)
            _validate_warning_entry(warning)

        _validate_policy_case(entry, exp, warnings)
        _validate_provenance_entries(entry, exp)
        _validate_auxiliary_toml_files(case_dir, exp)


def test_all_cited_sources_and_references_resolve_to_exact_lines() -> None:
    """Verify every cited ``(file, line)`` and fixture path resolves cleanly."""
    manifest = _load_manifest()
    for entry in manifest["cases"]:
        case_dir = CORPUS_DIR / entry["path"]
        exp = _load_toml(CORPUS_DIR / entry["expected_file"])

        for warning in exp.get("expected_warnings", []):
            for src in warning["sources"]:
                _check_source_entry(case_dir, src, require_key_text=True)

        for prov in exp.get("expected_provenance", []):
            for write in prov["writes"]:
                _check_source_entry(case_dir, write, require_key_text=False)


def test_fixture_inlists_have_valid_namelist_structure_and_mesa_keys() -> None:
    """Verify Fortran namelist grammar, MESA 26.4.1 keys, and ``.mod`` files."""
    manifest = _load_manifest()
    mesa_keys = _load_mesa_namelist_keys()
    for entry in manifest["cases"]:
        _validate_case_inputs(CORPUS_DIR / entry["path"], mesa_keys)


def test_corpus_and_test_suite_have_zero_leaks() -> None:
    """Verify zero local paths, internal labels, or prose em-dashes exist."""
    files_to_scan = [pathlib.Path(__file__)]
    for path in sorted(CORPUS_DIR.rglob("*")):
        if path.is_file():
            files_to_scan.append(path)

    for file_path in files_to_scan:
        text = file_path.read_text(encoding="utf-8")
        for label, pattern in LEAK_PATTERNS:
            match = pattern.search(text)
            assert match is None, (
                f"Forbidden {label} token found in {file_path}: "
                f"{match.group(0)!r}"
            )
